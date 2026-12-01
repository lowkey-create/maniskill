"""Write one LIBERO demonstration per LeRobot v2.1 episode."""
import json
import subprocess

import numpy as np

from .env import CAMERAS, FPS, SIZE

CHANNELS = ("height", "width", "channel")
STATE = ("x_m", "y_m", "z_m", "rx_rad", "ry_rad", "rz_rad", "left_finger", "right_finger")
ACTION = ("delta_x_command", "delta_y_command", "delta_z_command",
          "delta_rx_command", "delta_ry_command", "delta_rz_command", "gripper")
FEATURES = {key: dict(dtype="video", shape=(SIZE, SIZE, 3), names=CHANNELS) for key in CAMERAS}
FEATURES.update(state=dict(dtype="float32", shape=(8,), names=STATE),
                actions=dict(dtype="float32", shape=(7,), names=ACTION))


def encode(frames, path):
    shape = f"{SIZE}x{SIZE}"
    subprocess.run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s:v", shape, "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "ultrafast",
        "-threads", "1", "-crf", "18", "-g", str(FPS), "-pix_fmt", "yuv420p", str(path),
    ], input=frames.tobytes(), check=True)


def stats(values, axis=0):
    return {**{key: np.atleast_1d(function(values, axis=axis)) for key, function in
               (("min", np.min), ("max", np.max), ("mean", np.mean), ("std", np.std))},
            "count": np.array([len(values)])}


def process_frames(frames, folder):
    camera_stats = {}
    for key in CAMERAS:
        rgb = np.stack([frame[key] for frame in frames])
        sample = np.linspace(0, len(rgb) - 1, min(16, len(rgb)), dtype=int)
        pixels = np.moveaxis(rgb[sample].astype(np.float32) / 255, -1, 1)
        camera_stats[key] = {k: v if k == "count" else v[:, None, None]
                             for k, v in stats(pixels, axis=(0, 2, 3)).items()}
        encode(rgb, folder / f"{key}.mp4")
    return np.stack([frame["state"] for frame in frames]), camera_stats


class Writer:
    def __init__(self, root):
        import datasets
        from lerobot.common.datasets.lerobot_dataset import CODEBASE_VERSION, LeRobotDatasetMetadata
        from lerobot.common.datasets.utils import get_hf_features_from_features

        if CODEBASE_VERSION != "v2.1":
            raise RuntimeError(f"Expected LeRobot v2.1, got {CODEBASE_VERSION}")
        datasets.disable_progress_bars()
        self.root = root
        self.meta = LeRobotDatasetMetadata.create(
            f"spatialmotion/libero-{root.name}", fps=FPS, root=root, robot_type="panda",
            features=FEATURES, use_videos=True,
        )
        self.dataset_type = datasets.Dataset
        self.features = get_hf_features_from_features(self.meta.features)

    def save(self, folder, motion, report, case):
        meta = self.meta
        episode = meta.total_episodes
        lang = motion.language
        if meta.get_task_index(lang) is None:
            meta.add_task(lang)
        with np.load(folder / "state_action.npz") as arrays:
            state, actions = arrays["state"], arrays["actions"]
        frames = len(actions)
        indices = np.arange(frames)
        table = dict(state=state, actions=actions, index=indices + meta.total_frames,
                     frame_index=indices, episode_index=np.full(frames, episode),
                     task_index=np.full(frames, meta.get_task_index(lang)),
                     timestamp=(indices / FPS).astype(np.float32))
        with (folder / "rgb_stats.json").open() as handle:
            video_stats = {key: {name: np.asarray(value) for name, value in values.items()}
                           for key, values in json.load(handle).items()}
        table_path = self.root / meta.get_data_file_path(episode)
        table_path.parent.mkdir(parents=True, exist_ok=True)
        self.dataset_type.from_dict(table, features=self.features).to_parquet(table_path)
        for key in CAMERAS:
            video = self.root / meta.get_video_file_path(episode, key)
            video.parent.mkdir(parents=True, exist_ok=True)
            (folder / f"{key}.mp4").replace(video)
        meta.save_episode(episode, frames, [lang], {**{k: stats(v) for k, v in table.items()}, **video_stats})
        evaluation = self.root / "evaluation"
        evaluation.mkdir(exist_ok=True)
        (folder / "trajectory.npz").replace(evaluation / f"episode_{episode:06d}.npz")
        record = dict(case=case, episode_index=episode, frames=frames, **motion.metadata(), **report)
        with (evaluation / "episodes.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        for path in folder.iterdir():
            path.unlink()
        folder.rmdir()
        return episode
