"""Simulate the fixed-start square-RGB corpus and export it in bounded shards."""
import argparse
import json
import shutil
import subprocess
import time
from collections import Counter, defaultdict
from pathlib import Path

import gymnasium as gym
import h5py
import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt

from .collect import run_episode
from .fixed_plan import DEVELOPMENT_COUNTS, FIXED_START, QUOTAS, TEST_COUNTS, make_pools
from .generate_corpus import check_candidates, targets_for, write_json
from .metrics import measure
from .plan import HOLD, START_TOLERANCE_M, TRACK_TOLERANCE_M


def screen(env, motions, start, seed, limit):
    batch = env.unwrapped.num_envs
    starts = np.tile(start, (batch, 1))
    accepted = []
    failed = Counter()
    checked = 0
    for offset in range(0, len(motions), batch):
        group = motions[offset:offset + batch]
        paths = [motion.path[1:] for motion in group]
        paths.extend([paths[-1]] * (batch - len(paths)))
        passed = check_candidates(env, paths, starts, seed)
        for motion, ok in zip(group, passed):
            if ok:
                accepted.append(motion)
            else:
                failed[motion.kind] += 1
        checked += len(group)
        if checked % (batch * 10) == 0 or checked == len(motions) or len(accepted) >= limit:
            print(f"Reachability {start}: {checked}/{len(motions)} checked, {len(accepted)} pass", flush=True)
        if len(accepted) >= limit:
            break
    return accepted[:limit], dict(checked=checked, accepted=len(accepted), failures=dict(failed))


def pick_pilot(pools):
    picked = {}
    for name, kinds in (
        ("train", ("line", "circle", "arc", "line_line", "line_circle", "zigzag_circle", "helix")),
        ("validation", ("line", "circle", "arc", "helix")),
        ("test", ("line", "circle", "arc", "circle_line")),
    ):
        motions = pools["test"] if name == "test" else pools["development"]
        groups = [[motion for motion in motions if motion.kind == kind] for kind in kinds]
        picked[name] = [min(group, key=lambda motion: len(motion.path)) if name == "validation"
                        else max(group, key=lambda motion: len(motion.path)) for group in groups]
    picked["test"].append(min((m for m in pools["test"] if m.kind == "circle_line"), key=lambda m: len(m.path)))
    return picked


def split_development(motions):
    groups = defaultdict(list)
    for motion in motions:
        groups[motion.kind].append(motion)
    target = QUOTAS["validation"]
    exact = {kind: len(group) * target / len(motions) for kind, group in groups.items()}
    quota = {kind: int(value) for kind, value in exact.items()}
    remainders = sorted(quota, key=lambda kind: exact[kind] - quota[kind], reverse=True)
    for kind in remainders[:target - sum(quota.values())]:
        quota[kind] += 1
    result = {"train": [], "validation": []}
    for kind, group in groups.items():
        indices = set(np.floor((np.arange(quota[kind]) + 0.5) * len(group) /
                              max(quota[kind], 1)).astype(int))
        for index, motion in enumerate(group):
            result["validation" if index in indices else "train"].append(motion)
    return result


def select(pools, args):
    if args.pilot:
        return pick_pilot(pools), []
    audit = []
    env = gym.make("SpatialMotion-v1", num_envs=args.num_envs, sim_backend="gpu",
                   render_backend="none", obs_mode="state_dict")
    try:
        selected = {}
        for name, quotas in (("test", TEST_COUNTS), ("development", DEVELOPMENT_COUNTS)):
            selected[name] = []
            for kind, limit in quotas.items():
                retained = []
                for pool in (name, name + "_reserve"):
                    needed = limit - len(retained)
                    if needed <= 0:
                        break
                    motions = sorted((m for m in pools[pool] if m.kind == kind), key=lambda m: len(m.path))
                    passed, details = screen(env, motions, FIXED_START, args.seed, needed)
                    retained.extend(passed)
                    audit.append(dict(pool=pool, kind=kind, retained=len(passed), **details))
                if len(retained) != limit:
                    raise RuntimeError(f"Only {len(retained)}/{limit} reachable {name} {kind} episodes")
                selected[name].extend(retained)
        return dict(split_development(selected["development"]), test=selected["test"]), audit
    finally:
        env.close()


def visualise(root, measured):
    for split, groups in measured.items():
        fig, axes = plt.subplots(2, 4, figsize=(15, 8), subplot_kw={"projection": "3d"})
        for ax, (kind, paths) in zip(axes.flat, sorted(groups.items())):
            cells = np.linspace(0, len(paths) - 1, min(len(paths), 150), dtype=int)
            for index in cells:
                points = paths[index] * 100
                ax.plot(*points.T, lw=0.75, alpha=0.32 if len(cells) > 5 else 0.85)
            ax.set(title=f"{kind} ({len(cells)}/{len(paths)})", xlabel="X (cm)", ylabel="Y (cm)", zlabel="Z (cm)")
            ax.set_box_aspect(np.maximum(np.ptp(np.concatenate(paths), axis=0), 0.02))
        for ax in list(axes.flat)[len(groups):]:
            fig.delaxes(ax)
        fig.subplots_adjust(left=0.04, right=0.97, bottom=0.07, top=0.95, wspace=0.20, hspace=0.20)
        fig.savefig(root / split / "trajectories.png", dpi=135)
        plt.close(fig)


def receive(process, pending, manifest, path):
    if pending is None:
        return
    marker = pending / "exported.json"
    while not marker.exists():
        if process.poll() is not None:
            raise RuntimeError("LeRobot exporter stopped; see export.log")
        time.sleep(0.3)
    rows = json.loads(marker.read_text(encoding="utf-8"))
    manifest.extend(rows)
    write_json(path, manifest)
    shutil.rmtree(pending)


def record(selected, args):
    output = args.output
    spool = output / "spool"
    spool.mkdir()
    manifest = []
    measured = defaultdict(lambda: defaultdict(list))
    pending = None
    env = None
    batch = 0
    with (output / "export.log").open("w") as log:
        process = subprocess.Popen([args.export_python, "-u", str(Path(__file__).with_name("export_fixed_lerobot.py")),
                                    "--output", str(output)], stdin=subprocess.PIPE, stdout=log,
                                   stderr=subprocess.STDOUT, text=True, encoding="utf-8")
        try:
            for split, motions in selected.items():
                ordered = sorted(motions, key=lambda motion: len(motion.path))
                for offset in range(0, len(ordered), args.num_envs):
                    group = ordered[offset:offset + args.num_envs]
                    if len(group) != batch:
                        if env is not None:
                            env.close()
                        batch = len(group)
                        env = gym.make("SpatialMotion-v1", num_envs=batch, sim_backend="gpu",
                                       render_backend="gpu", obs_mode="rgb")
                    shard = spool / f"{split}-{offset:05d}"
                    starts = np.tile(FIXED_START, (batch, 1)).astype(np.float32)
                    entries = [dict(motion.metadata(), split=split, id=f"{split}-{offset+slot:05d}",
                                    slot=slot, start_xyz_m=list(FIXED_START))
                               for slot, motion in enumerate(group)]
                    targets = targets_for([motion.path[1:] for motion in group], starts)
                    result = run_episode(env, targets, shard, args.seed, video_envs=0,
                                         episodes=entries, starts=starts)
                    with h5py.File(shard / "expert.h5") as data:
                        for slot, (entry, motion) in enumerate(zip(entries, group)):
                            start, maximum, final = (result[key][slot] for key in ("start_mm", "max_mm", "final_mm"))
                            if start > 1000 * START_TOLERANCE_M or max(maximum, final) > 1000 * TRACK_TOLERANCE_M:
                                raise RuntimeError(f"{entry['id']} failed recorded tracking: {start}, {maximum}, {final}")
                            entry.update(start_error_mm=start, max_error_mm=maximum, final_error_mm=final)
                            n = entry["motion_samples"]
                            path = data["state/tcp_pose_base"][:n + 1, slot, :3]
                            measured[split][motion.kind].append(path)
                            if motion.kind in ("line", "circle"):
                                entry["geometry_metrics"] = measure(entry, motion.path + starts[slot], path)
                    receive(process, pending, manifest, output / "manifest.json")
                    process.stdin.write(json.dumps(dict(split=split, shard=str(shard), episodes=entries),
                                                   ensure_ascii=False) + "\n")
                    process.stdin.flush()
                    pending = shard
            receive(process, pending, manifest, output / "manifest.json")
            process.stdin.close()
            if process.wait():
                raise RuntimeError("LeRobot exporter failed; see export.log")
        finally:
            if env is not None:
                env.close()
            if process.poll() is None:
                process.terminate()
                process.wait()
    spool.rmdir()
    visualise(output, measured)
    counts = Counter(entry["split"] for entry in manifest)
    if counts != {split: len(motions) for split, motions in selected.items()}:
        raise RuntimeError(f"Expected all selected episodes, got {counts}")
    return dict(episodes=dict(counts), frames=sum(e["frames"] for e in manifest), start_xyz_m=FIXED_START,
                resolution=[256, 256], control_hz=20, hold_steps=HOLD)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--export-python", required=True)
    parser.add_argument("--num-envs", type=int, default=32)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True)
    pools, summary = make_pools()
    write_json(args.output / "parameter_audit.json", summary)
    print(json.dumps(summary), flush=True)
    selected, reachability = select(pools, args)
    write_json(args.output / "selection.json", dict(reachability=reachability, start_xyz_m=FIXED_START,
               episodes={key: dict(Counter(m.kind for m in value)) for key, value in selected.items()}))
    summary = record(selected, args)
    write_json(args.output / "summary.json", summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
