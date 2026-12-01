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
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    fig, panels = plt.subplots(2, 4, figsize=(18, 10), subplot_kw={"projection": "3d"})
    fig.subplots_adjust(left=0.04, right=0.93, bottom=0.10, top=0.90, wspace=0.23, hspace=0.22)
    fig.suptitle(f"Panda TCP trajectories in base coordinates ({root.name})", fontsize=15)
    for ax, (kind, paths) in zip(panels.flat, sorted(groups.items())):
        selected = np.linspace(0, len(paths) - 1, min(160, len(paths)), dtype=int)
        for index in selected:
            target, actual = paths[index]
            if len(paths) <= 12:
                ax.plot(*(100 * target).T, color="gray", ls="--", lw=0.9)
            ax.plot(*(100 * actual).T, lw=0.9, alpha=0.85 if len(paths) <= 12 else 0.3)
        points = 100 * np.concatenate([curve for i in selected for curve in paths[i]])
        low, high = points.min(axis=0), points.max(axis=0)
        center = (low + high) / 2
        extent = np.maximum((high - low) * 1.15, 3)
        for axis, setter, mid, width in zip(
            (ax.xaxis, ax.yaxis, ax.zaxis), (ax.set_xlim, ax.set_ylim, ax.set_zlim), center, extent,
        ):
            setter(mid - width / 2, mid + width / 2)
            axis.set_major_locator(MaxNLocator(nbins=4))
        ax.tick_params(labelsize=8, pad=1)
        ax.set(title=f"{kind} ({len(selected)}/{len(paths)})",
               xlabel="X (cm)", ylabel="Y (cm)", zlabel="Z (cm)")
        ax.set_box_aspect(extent)
    for ax in list(panels.flat)[len(groups):]:
        ax.set_axis_off()
    handles = [Line2D([0], [0], color="#1f77b4", label="Measured")]
    if any(len(paths) <= 12 for paths in groups.values()):
        handles.append(Line2D([0], [0], color="gray", ls="--", label="Target"))
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False)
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
        meta.repo_id, root=root, video_backend="pyav",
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
            first_frame = sample_offset
            sample_offset += item["frames"]
            if episode not in selected_indices:
                continue
            actions = np.asarray(pq.read_table(root / meta.get_data_file_path(episode))["actions"].to_pylist(),
                                 dtype=np.float32)
            first = reader[first_frame]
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
