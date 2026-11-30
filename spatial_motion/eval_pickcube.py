"""Evaluate unassisted pi05_libero on ManiSkill PickCube with a wrist camera."""
import csv
import json
import sys
from collections import deque
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from mani_skill.envs.tasks.tabletop.pick_cube import PickCubeEnv
from mani_skill.sensors.camera import CameraConfig
from mani_skill.utils import sapien_utils
from openpi_client import image_tools, websocket_client_policy
from spatial_motion.collect import as_numpy
from spatial_motion.eval_rollout import absolute_action, libero_state

PROMPTS = {
    "lift": "Pick up the red cube.",
    "place": "Pick up the red cube and place it at the green target.",
}
SEEDS = (7, 18, 31)
STEPS = 160


class DualViewPickCube(PickCubeEnv):
    def _load_scene(self, options):
        super()._load_scene(options)
        self._hidden_objects.remove(self.goal_site)

    @property
    def _default_sensor_configs(self):
        return [
            CameraConfig("third_view", sapien_utils.look_at(
                self.sensor_cam_eye_pos, self.sensor_cam_target_pos), 224, 224, np.pi / 2, 0.01, 100),
            CameraConfig("wrist", sapien_utils.look_at([-0.055, 0, 0.015], [0, 0, 0.23]),
                         224, 224, np.pi / 2, 0.01, 10, mount=self.agent.robot.links_map["panda_hand"]),
        ]


def pose(raw):
    tcp = raw.agent.robot.pose.inv() * raw.agent.tcp.pose
    a = as_numpy(tcp.raw_pose)[0]
    return a[:3].copy(), Rotation.from_quat(a[3:], scalar_first=True)


def frames(obs):
    return [as_numpy(obs["sensor_data"][name]["rgb"][0]) for name in ("third_view", "wrist")]


def model_input(raw, rgb, prompt):
    xyz, rotation = pose(raw)
    images = [image_tools.convert_to_uint8(image_tools.resize_with_pad(frame, 224, 224)) for frame in rgb]
    return {
        "observation/image": images[0],
        "observation/wrist_image": images[1],
        "observation/state": libero_state(xyz, rotation, raw),
        "prompt": prompt,
    }


def run(env, client, output, mode, seed):
    raw = env.unwrapped
    obs, _ = env.reset(seed=seed)
    initial = as_numpy(raw.cube.pose.p[0]).copy()
    goal = as_numpy(raw.goal_site.pose.p[0]).copy()
    initial_rpy = pose(raw)[1].as_euler("XYZ")
    rgb = frames(obs)
    plan = deque()
    inferred = 0
    consecutive = 0
    grasped_ever = lifted = placed = False
    maximum_rise = 0.0
    closest = float("inf")
    grip_max = -1.0
    out = output / f"{mode}_{seed}"
    out.mkdir()
    with (out / "steps.csv").open("w", newline="") as handle, imageio.get_writer(
        out / "rollout.mp4", fps=raw.control_freq, codec="libx264", ffmpeg_log_level="error",
        ffmpeg_params=["-threads", "1"],
    ) as video:
        log = csv.writer(handle)
        log.writerow(("step","tcp_x","tcp_y","tcp_z","cube_x","cube_y","cube_z","grasped","native_success",
                      *(f"raw_{i}" for i in range(7)), *(f"applied_{i}" for i in range(7))))
        video.append_data(np.concatenate(rgb, axis=1))
        for step in range(1, STEPS + 1):
            xyz, rotation = pose(raw)
            if not plan:
                chunk = np.asarray(client.infer(model_input(raw, rgb, PROMPTS[mode]))["actions"])
                if chunk.ndim != 2 or chunk.shape[0] < 5 or chunk.shape[1] != 7 or not np.isfinite(chunk).all():
                    raise ValueError(f"Invalid action chunk: {chunk.shape}")
                plan.extend(chunk[:5])
                inferred += 1
            command = plan.popleft()
            action = absolute_action(command, xyz, rotation)
            action[-1] = -np.clip(command[-1], -1, 1)
            grip_max = max(grip_max, float(command[-1]))
            obs, _, _, _, info = env.step(torch.as_tensor(action[None], device=raw.device))
            rgb = frames(obs)
            video.append_data(np.concatenate(rgb, axis=1))
            xyz_world = as_numpy(raw.agent.tcp.pose.p[0])
            cube = as_numpy(raw.cube.pose.p[0])
            grasped = bool(info["is_grasped"].item())
            success = bool(info["success"].item())
            rise = float(cube[2] - initial[2])
            maximum_rise = max(maximum_rise, rise)
            closest = min(closest, float(np.linalg.norm(xyz_world - cube)))
            consecutive = consecutive + 1 if grasped and rise >= 0.05 else 0
            grasped_ever |= grasped
            lifted |= consecutive >= 5
            placed |= success
            log.writerow((step, *xyz_world, *cube, grasped, success, *command, *action))
            if (mode == "lift" and lifted) or (mode == "place" and lifted and placed):
                break
    report = dict(mode=mode, seed=seed, steps=step, inference_calls=inferred,
                  grasped=grasped_ever, lifted=lifted, native_success=placed,
                  passed=(lifted if mode == "lift" else lifted and placed),
                  max_cube_rise_cm=round(100 * maximum_rise, 3),
                  min_tcp_cube_distance_cm=round(100 * closest, 3),
                  max_raw_gripper=grip_max,
                  initial_cube_world_m=initial.tolist(), goal_world_m=goal.tolist(),
                  initial_rpy_rad=initial_rpy.tolist(),
                  prompt=PROMPTS[mode], grasp_lift_definition="grasped with cube rise >=5 cm for 5 consecutive steps")
    (out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)
    return report


def main():
    output = Path(sys.argv[1])
    output.mkdir(exist_ok=True)
    env = DualViewPickCube(robot_uids="panda", num_envs=1, obs_mode="rgb",
                          sim_backend="gpu", render_backend="gpu", control_mode="pd_ee_pose")
    try:
        client = websocket_client_policy.WebsocketClientPolicy("127.0.0.1", 18000)
        reports = [run(env, client, output, mode, seed) for mode in PROMPTS for seed in SEEDS]
    finally:
        env.close()
    (output / "summary.json").write_text(json.dumps(reports, indent=2) + "\n")


if __name__ == "__main__":
    main()
