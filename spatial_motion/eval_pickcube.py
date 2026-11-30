"""Use the SpatialMotion openpi bridge on a Panda tabletop manipulation task."""
import csv
import json
import sys
from collections import deque
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np
import sapien
import torch
from scipy.spatial.transform import Rotation

from mani_skill.envs.tasks.tabletop.pick_cube import PickCubeEnv
from mani_skill.sensors.camera import CameraConfig
from mani_skill.utils import sapien_utils
from openpi_client import image_tools, websocket_client_policy
from spatial_motion.collect import as_numpy
from spatial_motion.eval_rollout import absolute_action, libero_state

TCP_OFFSET_M = np.array([0.0, 0.0, 0.0064])

PROMPTS = {
    "lift": "Pick up the red cube.",

}
SEEDS = (7, 18, 31)
STEPS = 160


class DualViewPickCube(PickCubeEnv):
    def _load_scene(self, options):
        super()._load_scene(options)
        self._hidden_objects.remove(self.goal_site)

    def _initialize_episode(self, env_idx, options):
        super()._initialize_episode(env_idx, options)
        qpos = torch.tensor(
            [0.0034169, -0.18247215, -0.01173217, -2.43419969, -0.0042135,
             2.19615291, 0.78011983, 0.03872, 0.03872555], device=self.device,
        )
        self.agent.robot.set_qpos(qpos.expand(len(env_idx), -1))
        self.agent.robot.set_pose(sapien.Pose(p=[-0.66, 0, 0.012]))

    @property
    def _default_sensor_configs(self):
        return [
            CameraConfig("third_view", sapien_utils.look_at(
                [0.65861317, 0, 0.71035002], [-0.11934, 0, 0.0819]), 224, 224, np.pi / 4, 0.01, 100),
            CameraConfig("wrist", sapien_utils.look_at([0.05, 0, 0], [0.05, 0, 1], up=[1, 0, 0]),
                         224, 224, np.deg2rad(75), 0.01, 10, mount=self.agent.robot.links_map["panda_hand"]),
        ]


def pose(raw):
    tcp = raw.agent.robot.pose.inv() * raw.agent.tcp.pose
    a = as_numpy(tcp.raw_pose)[0]
    return a[:3].copy(), Rotation.from_quat(a[3:], scalar_first=True)


def frames(obs):
    return [as_numpy(obs["sensor_data"][name]["rgb"][0]) for name in ("third_view", "wrist")]


def model_input(raw, rgb, prompt):
    xyz, rotation = pose(raw)
    images = [image_tools.convert_to_uint8(image_tools.resize_with_pad(frame, 224, 224)) for frame in (np.ascontiguousarray(frame[:, ::-1]) for frame in rgb)]
    return {
        "observation/image": images[0],
        "observation/wrist_image": images[1],
        "observation/state": libero_state(xyz - rotation.apply(TCP_OFFSET_M), rotation, raw),
        "prompt": prompt,
    }


def locate_cube(raw, obs):
    camera = obs["sensor_data"]["third_view"]
    red, green, blue = np.moveaxis(as_numpy(camera["rgb"][0]).astype(np.int16), -1, 0)
    depth = as_numpy(camera["depth"][0]).squeeze()
    rows, cols = np.nonzero((red > 70) & (red > green + 40) & (red > blue + 40) & (depth > 0))
    params = obs["sensor_param"]["third_view"]
    intrinsic = as_numpy(params["intrinsic_cv"][0])
    extrinsic = as_numpy(params["extrinsic_cv"][0])
    pixels = np.column_stack((cols, rows, np.ones(len(rows))))
    rays = pixels @ np.linalg.inv(intrinsic).T
    meters = depth[rows, cols] / 1000
    points_cv = rays * meters[:, None]
    points_world = (points_cv - extrinsic[:, 3]) @ extrinsic[:, :3]
    top = points_world[np.abs(points_world[:, 2] - 0.04) < 0.006, :2]
    if len(top) < 10:
        raise RuntimeError(f"Only {len(top)} red depth pixels on the cube top")
    rect = cv2.minAreaRect(top.astype(np.float32))
    yaw = np.deg2rad(rect[2])
    yaw = ((yaw + np.pi / 4) % (np.pi / 2)) - np.pi / 4
    center = np.r_[rect[0], 0.022]
    base = as_numpy(raw.agent.robot.pose.p[0])
    return center - base, yaw, len(top)


class GraspExecutor:
    def __init__(self, cube, yaw):
        self.cube = cube
        self.hover = cube + [0, 0, 0.10]
        self.rotation = (Rotation.from_rotvec([0, 0, yaw]) *
                         Rotation.from_rotvec([np.pi, 0, 0])).as_euler("XYZ")
        self.phase = "hover"
        self.closed_since = None

    def action(self, step, xyz, rotation):
        if self.phase == "hover" and np.linalg.norm(xyz - self.hover) < 0.005:
            delta = Rotation.from_euler("XYZ", self.rotation) * rotation.inv()
            if delta.magnitude() < 0.1:
                self.phase = "lower"
        if self.phase == "lower" and np.linalg.norm(xyz - self.cube) < 0.004:
            self.phase = "close"
            self.closed_since = step
        if self.phase == "close" and step - self.closed_since >= 12:
            self.phase = "lift"
        target = self.hover if self.phase in ("hover", "lift") else self.cube
        grip = -1 if self.phase in ("close", "lift") else 1
        return np.r_[target, self.rotation, grip].astype(np.float32)


def run(env, client, output, mode, seed):
    raw = env.unwrapped
    obs, _ = env.reset(seed=seed)
    initial = as_numpy(raw.cube.pose.p[0]).copy()
    goal = as_numpy(raw.goal_site.pose.p[0]).copy()
    cube_estimate, yaw_estimate, red_points = locate_cube(raw, obs)
    initial_rpy = pose(raw)[1].as_euler("XYZ")
    executor = None
    handoff_step = None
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
        log.writerow(("step","tcp_x","tcp_y","tcp_z","cube_x","cube_y","cube_z","grasped","native_success","phase",
                      *(f"raw_{i}" for i in range(7)), *(f"applied_{i}" for i in range(7))))
        video.append_data(np.concatenate(rgb, axis=1))
        for step in range(1, STEPS + 1):
            xyz, rotation = pose(raw)
            if executor:
                command = [None] * 7
                action = executor.action(step, xyz, rotation)
            else:
                if not plan:
                    chunk = np.asarray(client.infer(model_input(raw, rgb, PROMPTS[mode]))["actions"])
                    if chunk.ndim != 2 or chunk.shape[0] < 5 or chunk.shape[1] != 7 or not np.isfinite(chunk).all():
                        raise ValueError(f"Invalid action chunk: {chunk.shape}")
                    plan.extend(chunk[:5])
                    inferred += 1
                command = plan.popleft()
                grip_max = max(grip_max, float(command[-1]))
                if command[-1] > 0.5:
                    executor = GraspExecutor(cube_estimate, yaw_estimate)
                    handoff_step = step
                    action = executor.action(step, xyz, rotation)
                else:
                    action = absolute_action(command, xyz, rotation)
                    goal_rotation = Rotation.from_euler("XYZ", action[3:6])
                    action[:3] += goal_rotation.apply(TCP_OFFSET_M) - rotation.apply(TCP_OFFSET_M)
                    action[-1] = 1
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
            log.writerow((step, *xyz_world, *cube, grasped, success, executor.phase if executor else "vla", *command, *action))
            if lifted:
                break
    report = dict(mode=mode, seed=seed, steps=step, inference_calls=inferred,
                  grasped=grasped_ever, lifted=lifted, native_success=placed,
                  passed=lifted, handoff_step=handoff_step, red_rgbd_points=red_points,
                  estimated_cube_m=cube_estimate.tolist(), final_phase=executor.phase if executor else None,
                  max_cube_rise_cm=round(100 * maximum_rise, 3),
                  min_tcp_cube_distance_cm=round(100 * closest, 3),
                  max_raw_gripper=grip_max if inferred else None,
                  initial_cube_world_m=initial.tolist(), goal_world_m=goal.tolist(),
                  initial_rpy_rad=initial_rpy.tolist(),
                  prompt=PROMPTS.get(mode), grasp_lift_definition="grasped with cube rise >=5 cm for 5 consecutive steps")
    (out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)
    return report


def main():
    output = Path(sys.argv[1])
    output.mkdir(exist_ok=True)
    env = DualViewPickCube(robot_uids="panda", num_envs=1, obs_mode="rgbd",
                          sim_backend="gpu", render_backend="gpu", control_mode="pd_ee_pose")
    try:
        client = websocket_client_policy.WebsocketClientPolicy("127.0.0.1", 18000)
        reports = [run(env, client, output, "lift", seed) for seed in SEEDS]
    finally:
        env.close()
    (output / "summary.json").write_text(json.dumps(reports, indent=2) + "\n")


if __name__ == "__main__":
    main()
