"""Write verified SpatialMotion shards to LeRobot v2.1 from the openpi environment."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import datasets
import h5py
import numpy as np
from lerobot.common.datasets.lerobot_dataset import CODEBASE_VERSION, LeRobotDataset, LeRobotDatasetMetadata
from lerobot.common.datasets.utils import get_hf_features_from_features


CAMERAS = {"third_view": "observation.image", "wrist": "observation.wrist_image"}
VECTORS = {
    "observation.state": ("state/tcp_pose_base", ["x_m", "y_m", "z_m", "qw", "qx", "qy", "qz"]),
    "observation.qpos": ("state/qpos", [f"joint_{i}" for i in range(9)]),
    "observation.qvel": ("state/qvel", [f"joint_{i}" for i in range(9)]),
    "action": ("action", ["target_x_m", "target_y_m", "target_z_m",
                          "target_rx_rad", "target_ry_rad", "target_rz_rad", "gripper"]),
    "tracking.error_m": ("error_norm_m", ["error_m"]),
}
CALIBRATION = {
    name: f"camera_param/{camera}/{parameter}"
    for camera in CAMERAS
    for parameter in ("extrinsic_cv", "cam2world_gl", "intrinsic_cv")
    for name in [f"observation.calibration.{camera}.{parameter}"]
}


def features(data):
    result = {key: {"dtype": "video", "shape": (256, 256, 3),
                    "names": ["height", "width", "channel"]} for key in CAMERAS.values()}
    result.update({key: {"dtype": "float32", "shape": (len(names),), "names": names}
                   for key, (_, names) in VECTORS.items()})
    result.update({key: {"dtype": "float32", "shape": (int(np.prod(data[path].shape[2:])),), "names": None}
                   for key, path in CALIBRATION.items()})
    return result


def encode(frames, path, fps):
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s:v", "256x256", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "ultrafast",
        "-threads", "2", "-crf", "18", "-g", str(fps), "-pix_fmt", "yuv420p", str(path),
    ], input=frames.tobytes(), check=True)


def stats(values, video=False):
    if video:
        idx = np.linspace(0, len(values) - 1, min(16, len(values)), dtype=int)
        values = np.moveaxis(values[idx].astype(np.float32) / 255, -1, 1)
        axes = (0, 2, 3)
    else:
        values = values.reshape(len(values), -1)
        axes = (0,)
    result = {key: fn(values, axis=axes) for key, fn in
              (("min", np.min), ("max", np.max), ("mean", np.mean), ("std", np.std))}
    if video:
        result = {key: value[:, None, None] for key, value in result.items()}
    return dict(result, count=np.array([len(values)]))


def export_episode(meta, data, entry):
    slot = entry["slot"]
    frames = entry["motion_samples"] + int(data.attrs["hold_steps"])
    episode = meta.total_episodes
    task = entry["language"]
    if meta.get_task_index(task) is None:
        meta.add_task(task)
    table = {
        key: np.asarray(data[path][:frames, slot], dtype=np.float32).reshape(frames, -1)
        for key, (path, _) in VECTORS.items()
    }
    table.update({key: np.asarray(data[path][:frames, slot], dtype=np.float32).reshape(frames, -1)
                  for key, path in CALIBRATION.items()})
    indices = np.arange(frames)
    table.update(index=indices + meta.total_frames, frame_index=indices,
                 episode_index=np.full(frames, episode), task_index=np.full(frames, meta.get_task_index(task)),
                 timestamp=(indices / meta.fps).astype(np.float32))
    episode_stats = {key: stats(values) for key, values in table.items()}
    for camera, key in CAMERAS.items():
        rgb = data[f"rgb/{camera}"][:frames, slot]
        if rgb.shape != (frames, 256, 256, 3):
            raise ValueError(f"{entry['id']} {camera}: unexpected RGB shape {rgb.shape}")
        encode(rgb, meta.root / meta.get_video_file_path(episode, key), meta.fps)
        episode_stats[key] = stats(rgb, video=True)
    table_path = meta.root / meta.get_data_file_path(episode)
    table_path.parent.mkdir(parents=True, exist_ok=True)
    datasets.Dataset.from_dict(table, features=get_hf_features_from_features(meta.features)).to_parquet(table_path)
    meta.save_episode(episode, frames, [task], episode_stats)
    return dict(entry, episode_index=episode, frames=frames)


def verify_readback(root, meta, raw, first):
    key = first["split"]
    reader = LeRobotDataset(f"spatialmotion/fixed-{key}", root=root / key,
                            episodes=[first["episode_index"]], video_backend="pyav",
                            delta_timestamps={"action": [0, 1 / meta.fps]})
    frame = reader[0]
    slot = first["slot"]
    np.testing.assert_array_equal(frame["action"].numpy(), raw["action"][:2, slot])
    np.testing.assert_array_equal(frame["observation.state"].numpy(), raw["state/tcp_pose_base"][0, slot])
    if frame["task"] != first["language"] or any(frame[k].shape != (3, 256, 256) for k in CAMERAS.values()):
        raise ValueError(f"Invalid LeRobot image/task readback for {first['id']}")
    print(f"Readback verified for {key}/{first['episode_index']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if CODEBASE_VERSION != "v2.1":
        raise RuntimeError(f"Expected LeRobot v2.1, got {CODEBASE_VERSION}")
    metas = {}
    for line in sys.stdin:
        job = json.loads(line)
        split = job["split"]
        raw_path = Path(job["shard"]) / "expert.h5"
        with h5py.File(raw_path) as raw:
            first_batch = split not in metas
            if first_batch:
                metas[split] = LeRobotDatasetMetadata.create(
                    f"spatialmotion/fixed-{split}", fps=int(raw.attrs["control_hz"]),
                    root=args.output / split, robot_type="panda", features=features(raw), use_videos=True,
                )
            meta = metas[split]
            entries = [export_episode(meta, raw, entry) for entry in job["episodes"]]
            if first_batch:
                verify_readback(args.output, meta, raw, entries[0])
        ack = raw_path.parent / "exported.json"
        temporary = ack.with_suffix(".tmp")
        temporary.write_text(json.dumps(entries, ensure_ascii=False), encoding="utf-8")
        temporary.replace(ack)
        print(f"Exported {split}: {meta.total_episodes} episodes, {meta.total_frames} frames", flush=True)


if __name__ == "__main__":
    main()
