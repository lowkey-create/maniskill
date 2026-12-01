"""Collect expert LIBERO rollouts, validate, and write LeRobot episodes."""
import argparse
import hashlib
import json
import multiprocessing
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .env import FPS, JUNCTION_HOLD, SpatialMotion
from .fixed_plan import DEVELOPMENT_COUNTS, QUOTAS, TEST_COUNTS, make_pools, path_key
from .lerobot_data import Writer, process_frames
from .metrics import measure
from .plan import build_motion

ENV = None


def initialize(seed):
    global ENV
    ENV = SpatialMotion(seed=seed)


def run_case(job):
    motion, staging = job
    case = hashlib.sha256(path_key(motion)).hexdigest()[:16]
    frames, actions, target, measured, collision = ENV.rollout(motion)
    report = measure(motion, target, measured, collision)
    report["executed_segment_ends"] = [
        end + (index + 1) * JUNCTION_HOLD for index, end in enumerate(motion.segment_ends[:-1])
    ] + [len(target) - 1]
    folder = staging / case
    if report["passed"]:
        folder.mkdir()
        state, video_stats = process_frames(frames, folder)
        np.savez(folder / "state_action.npz", state=state, actions=actions)
        np.savez_compressed(folder / "trajectory.npz", target_tcp_base_m=target,
                            measured_tcp_base_m=measured,
                            tracking_error_m=np.linalg.norm(target - measured, axis=1),
                            timestamp_s=np.arange(len(target)) / FPS)
        with (folder / "rgb_stats.json").open("w") as handle:
            json.dump({key: {name: value.tolist() for name, value in data.items()}
                       for key, data in video_stats.items()}, handle)
    return case, report


def validation_counts():
    ratio = QUOTAS["validation"] / (QUOTAS["train"] + QUOTAS["validation"])
    exact = {kind: count * ratio for kind, count in DEVELOPMENT_COUNTS.items()}
    counts = {kind: int(value) for kind, value in exact.items()}
    ranking = sorted(counts, key=lambda kind: exact[kind] - counts[kind], reverse=True)
    for kind in ranking[:QUOTAS["validation"] - sum(counts.values())]:
        counts[kind] += 1
    return counts


def groups(pools, pilot):
    if pilot:
        axes = [build_motion("line", plane, dict(length_cm=10, heading_deg=heading))
                for plane, heading in (("XY", 0), ("XY", 180), ("XZ", 90), ("XZ", 270))]
        return [("pilot", "line", 4, axes), *[
            ("pilot", kind, len(items), items) for kind, items in pilot_cases(pools).items()
        ]]
    result = []
    for pool, quotas in (("test", TEST_COUNTS), ("development", DEVELOPMENT_COUNTS)):
        for kind, quota in quotas.items():
            candidates = [motion for name in (pool, pool + "_reserve") for motion in pools[name]
                          if motion.kind == kind]
            result.append((pool, kind, quota, candidates))
    return result


def pilot_cases(pools):
    development, test = pools["development"], pools["test"]
    settings = {
        "circle": [(development, {"rotation": 1}), (development, {"rotation": -1})],
        "arc": [(development, {})],
        "helix": [(development, {"turns": 2})],
        "line_line": [(development, {"face": "cross"})],
        "line_circle": [(development, {"face": "cross"})],
        "zigzag_circle": [(development, {"face": "cross"})],
        "circle_line": [(test, {})],
    }
    output = {}
    for kind, cases in settings.items():
        output[kind] = []
        for source, fields in cases:
            matching = (m for m in source if m.kind == kind and m.plane == "XY tilted +30° about base +X"
                        and all(m.parameters.get(key) == val for key, val in fields.items()))
            output[kind].append(max(matching, key=lambda m: len(m.path)))
    return output


def collect(root, workers, seed, pilot):
    root.mkdir(parents=True)
    pools, inventory = make_pools()
    jobs = groups(pools, pilot)
    summary = dict(seed=seed, fps=FPS, junction_hold_steps=JUNCTION_HOLD,
                   candidate_pools=inventory, splits={}, groups=[], passed=False)
    writers, totals, frames_by_split = {}, Counter(), Counter()
    validation = validation_counts()
    log = root / "candidates.jsonl"
    with TemporaryDirectory(dir=root) as temporary, ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
        initializer=initialize, initargs=(seed,),
    ) as executor, log.open("w", encoding="utf-8", buffering=1) as audit:
        staging = Path(temporary)
        for pool, kind, quota, candidates in jobs:
            accepted = attempted = 0
            count_valid = validation.get(kind, 0)
            valid_slots = set(((np.arange(count_valid) + 0.5) * quota / max(1, count_valid)).astype(int))
            while accepted < quota and attempted < len(candidates):
                batch_size = min(workers, quota - accepted)
                batch = candidates[attempted:attempted + batch_size]
                results = executor.map(run_case, [(motion, staging) for motion in batch])
                for motion, (case, report) in zip(batch, results):
                    attempted += 1
                    result = dict(case=case, pool=pool, **motion.metadata(), **report)
                    if report["passed"]:
                        split = pool
                        if pool == "development":
                            split = "validation" if accepted in valid_slots else "train"
                        if split not in writers:
                            writers[split] = Writer(root / split)
                        result.update(split=split, episode_index=writers[split].save(
                            staging / case, motion, report, case))
                        totals[split] += 1
                        frames_by_split[split] = writers[split].meta.total_frames
                        accepted += 1
                    audit.write(json.dumps(result, ensure_ascii=False) + "\n")
                if attempted % 100 < workers:
                    print(f"{pool}/{kind} {accepted}/{quota} accepted ({attempted} attempted)", flush=True)
            summary["groups"].append(dict(pool=pool, kind=kind, quota=quota, accepted=accepted, attempted=attempted))
            print(summary["groups"][-1], flush=True)
    summary.update(splits=dict(totals), frames=dict(frames_by_split),
                   passed=all(g["accepted"] == g["quota"] for g in summary["groups"]))
    (root / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary["passed"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    if not collect(args.output.resolve(), args.workers, args.seed, args.pilot):
        raise SystemExit("One or more groups fell short of their quota")


if __name__ == "__main__":
    main()
