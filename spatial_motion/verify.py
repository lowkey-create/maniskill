"""Verify LeRobot decoding and native LIBERO action replay, and plot coverage."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .env import CAMERAS, FPS, SIZE, SpatialMotion


def plot_coverage(root, groups):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, panels = plt.subplots(2, 4, figsize=(15, 8), subplot_kw={"projection": "3d"}, layout="constrained")
    for ax, (kind, paths) in zip(panels.flat, sorted(groups.items())):
        selected = np.linspace(0, len(paths) - 1, min(160, len(paths)), dtype=int)
        for index in selected:
            target, actual = paths[index]
            if len(paths) <= 12:
                ax.plot(*(100 * target).T, color="gray", ls="--", lw=0.9)
            ax.plot(*(100 * actual).T, lw=0.9, alpha=0.85 if len(paths) <= 12 else 0.3)
        scale = np.ptp(100 * np.concatenate([paths[i][1] for i in selected]), axis=0)
        ax.set(title=f"{kind} ({len(selected)}/{len(paths)})",
               xlabel="X (cm)", ylabel="Y (cm)", zlabel="Z (cm)")
        ax.set_box_aspect(np.maximum(scale, 2))
    for ax in list(panels.flat)[len(groups):]:
        ax.set_axis_off()
    fig.savefig(root / "trajectory_overview.png", dpi=150)
    plt.close(fig)


def verify(root, replay_limit, seed):
    import pyarrow.parquet as pq
    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata

    meta = LeRobotDatasetMetadata(f"spatialmotion/libero-{root.name}", root=root)
    base = root / "evaluation"
    records = [json.loads(line) for line in (base / "episodes.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(records) == meta.total_episodes
    selected = records if replay_limit < 0 else [records[i] for i in
        np.linspace(0, len(records) - 1, min(len(records), replay_limit), dtype=int)]
    selected_indices = {record["episode_index"] for record in selected}
    reader = LeRobotDataset(
        meta.repo_id, root=root, episodes=sorted(selected_indices), video_backend="pyav",
        delta_timestamps={"actions": [offset / FPS for offset in range(10)]},
    )
    sim = SpatialMotion(seed=seed, render=False)
    errors = []
    groups = defaultdict(list)
    sample_offset = 0
    try:
        for item in records:
            episode = item["episode_index"]
            with np.load(base / f"episode_{episode:06d}.npz") as trace:
                target, measured = trace["target_tcp_base_m"], trace["measured_tcp_base_m"]
            groups[item["kind"]].append((target, measured))
            if episode not in selected_indices:
                continue
            actions = np.asarray(pq.read_table(root / meta.get_data_file_path(episode))["actions"].to_pylist(),
                                 dtype=np.float32)
            first = reader[sample_offset]
            assert first["task"] == item["language"]
            assert all(tuple(first[key].shape) == (3, SIZE, SIZE) for key in CAMERAS)
            assert tuple(first["state"].shape) == (8,)
            assert tuple(first["actions"].shape) == (10, 7)
            np.testing.assert_array_equal(first["actions"][0].numpy(), actions[0])
            _, _, _, actual, collision = sim.rollout(replay=actions)
            error = float(np.linalg.norm(actual - measured, axis=1).max())
            if collision or error > 0.001:
                raise RuntimeError(f"Episode {episode} replay diverged: {error:.6g} m")
            errors.append(error)
            sample_offset += len(actions)
    finally:
        sim.close()
    plot_coverage(root, groups)
    result = dict(episodes=meta.total_episodes, frames=meta.total_frames, checked_replays=len(errors),
                  max_replay_error_m=max(errors), fps=meta.fps)
    (root / "verification.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(dict(root=str(root), **result)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="+")
    parser.add_argument("--replays", type=int, default=12)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    for root in args.root:
        verify(root.resolve(), args.replays, args.seed)


if __name__ == "__main__":
    main()
