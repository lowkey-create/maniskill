"""Run four SpatialMotion line instructions with the native LIBERO controller."""
import argparse
import csv
import json
from collections import deque
from pathlib import Path

import imageio.v2 as imageio
import matplotlib
import numpy as np
from scipy.spatial.transform import Rotation

from libero.libero import benchmark
from main import LIBERO_DUMMY_ACTION, _get_libero_env, _quat2axisangle
from openpi_client import image_tools, websocket_client_policy

matplotlib.use("Agg")
from matplotlib import pyplot as plt


START = np.array([0.505, 0, 0.260])
DIRECTIONS = {"plus_x": (0, 1), "minus_x": (0, -1), "plus_z": (2, 1), "minus_z": (2, -1)}
DISTANCE_M = 0.10
STEPS = 120
REPLAN = 5


def frames(obs):
    return [
        image_tools.convert_to_uint8(image_tools.resize_with_pad(
            np.ascontiguousarray(obs[key][::-1, ::-1]), 224, 224
        ))
        for key in ("agentview_image", "robot0_eye_in_hand_image")
    ]


def base_frame(env):
    data = env.env.sim.data
    origin = data.get_body_xpos("robot0_base").copy()
    rotation = Rotation.from_matrix(data.get_body_xmat("robot0_base").copy())
    return origin, rotation


def tcp_base(obs, origin, rotation):
    return rotation.inv().apply(obs["robot0_eef_pos"] - origin)


def xyz_command(error_base, rotation):
    # This approach and expert controller operates independently of the policy.
    return np.r_[np.clip(rotation.apply(error_base) * (2.0 / 0.05), -1, 1), np.zeros(3), -1]


def prepare(env, initial, seed):
    env.seed(seed)
    env.reset()
    obs = env.set_init_state(initial)
    for _ in range(10):
        obs, *_ = env.step(LIBERO_DUMMY_ACTION)
    origin, rotation = base_frame(env)
    for _ in range(100):
        action = xyz_command(START - tcp_base(obs, origin, rotation), rotation)
        obs, *_ = env.step(action.tolist())
    error = np.linalg.norm(tcp_base(obs, origin, rotation) - START)
    if error > 0.002:
        raise RuntimeError(f"LIBERO start error {error * 1000:.2f} mm exceeds 2 mm")
    return obs, origin, rotation


def measure(path, start, direction):
    disp = path - start
    endpoint = disp[-1]
    length = np.linalg.norm(endpoint)
    heading = float(np.rad2deg(np.arccos(np.clip(endpoint @ direction / length, -1, 1)))) if length > 1e-9 else 180.0
    along = np.clip(disp @ direction, 0, DISTANCE_M)
    error = np.linalg.norm(disp - along[:, None] * direction, axis=1)
    length_error = abs(length - DISTANCE_M)
    return dict(
        endpoint_delta_cm=(100 * endpoint).tolist(),
        net_displacement_cm=float(100 * length),
        length_error_cm=float(100 * length_error),
        heading_error_deg=heading,
        max_segment_deviation_cm=float(100 * error.max()),
        endpoint_error_cm=float(100 * np.linalg.norm(endpoint - DISTANCE_M * direction)),
        passed=bool(length_error <= 0.01 and heading <= 10 and error.max() <= 0.01),
    )


def plot(path, start, direction, case, output):
    measured = (path - start) * 100
    target = np.stack((np.zeros(3), direction * DISTANCE_M * 100))
    fig, axs = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
    for ax, indices in zip(axs, ((0, 1), (0, 2))):
        i, j = indices
        ax.plot(target[:, i], target[:, j], "--", color="#52687b", label="Target")
        ax.plot(measured[:, i], measured[:, j], color="#146c9c", label="Measured")
        ax.scatter(measured[[0,-1], i], measured[[0,-1], j], c=["#008376", "#bc4933"], zorder=4)
        ax.set(xlabel=f"{'XYZ'[i]} from start (cm)", ylabel=f"{'XYZ'[j]} from start (cm)", aspect="equal")
        ax.grid(alpha=0.25)
    axs[-1].legend()
    fig.suptitle(case)
    fig.savefig(output / "trajectory.png", dpi=130)
    plt.close(fig)


def run_trial(env, initial, seed, client, output, case, axis, sign):
    direction = np.eye(3)[axis] * sign
    instruction = (
        f"Move your end effector in a straight line 10 cm along the "
        f"{'positive' if sign > 0 else 'negative'} {'XYZ'[axis]} axis of the robot base. Then stop."
    )
    output.mkdir(parents=True)
    obs, origin, rotation = prepare(env, initial, seed)
    start = tcp_base(obs, origin, rotation)
    path = [start]
    queue = deque()
    observation_images = frames(obs)
    first_raw = None
    with (output / "rollout.csv").open("w", newline="") as handle, imageio.get_writer(
        output / "rollout.mp4", fps=env.env.control_freq, codec="libx264",
        ffmpeg_params=["-threads", "1"], ffmpeg_log_level="error",
    ) as video:
        writer = csv.writer(handle)
        writer.writerow(("step", "tcp_x_m", "tcp_y_m", "tcp_z_m",
                         "action_x", "action_y", "action_z", "action_rx", "action_ry", "action_rz", "grip"))
        writer.writerow((0, *start, *([""] * 7)))
        video.append_data(np.concatenate(observation_images, axis=1))
        for step in range(1, STEPS + 1):
            if client is None:
                goal = start + min(step / 80, 1) * DISTANCE_M * direction
                action = xyz_command(goal - path[-1], rotation)
            else:
                if not queue:
                    image, wrist = observation_images
                    state = np.r_[obs["robot0_eef_pos"], _quat2axisangle(obs["robot0_eef_quat"].copy()),
                                  obs["robot0_gripper_qpos"]]
                    chunk = np.asarray(client.infer({
                        "observation/image": image, "observation/wrist_image": wrist,
                        "observation/state": state, "prompt": instruction,
                    })["actions"])
                    if chunk.shape != (10, 7) or not np.isfinite(chunk).all():
                        raise ValueError(f"Unexpected policy action chunk {chunk.shape}")
                    queue.extend(chunk[:REPLAN])
                action = queue.popleft()
                if first_raw is None:
                    first_raw = action.tolist()
            obs, *_ = env.step(action.tolist())
            observation_images = frames(obs)
            path.append(tcp_base(obs, origin, rotation))
            writer.writerow((step, *path[-1], *action))
            video.append_data(np.concatenate(observation_images, axis=1))
    path = np.asarray(path)
    result = dict(case=case, prompt=instruction, seed=seed, steps=STEPS,
                  control_hz=env.env.control_freq, replan_steps=REPLAN if client else None,
                  actual_start_m=start.tolist(), start_error_mm=float(1000 * np.linalg.norm(start - START)),
                  first_policy_action=first_raw, **measure(path, start, direction))
    (output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    plot(path, start, direction, case, output)
    print(json.dumps(result), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expert", action="store_true")
    parser.add_argument("--port", type=int, default=18000)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    suite = benchmark.get_benchmark_dict()["libero_spatial"]()
    task_id = 2  # Standard tabletop scene with the black bowl and plate.
    env, _ = _get_libero_env(suite.get_task(task_id), 256, args.seed)
    initial = suite.get_task_init_states(task_id)[0]
    client = None if args.expert else websocket_client_policy.WebsocketClientPolicy("127.0.0.1", args.port)
    try:
        reports = [run_trial(env, initial, args.seed, client, args.output / case, case, *spec)
                   for case, spec in DIRECTIONS.items()]
    finally:
        env.close()
    (args.output / "summary.json").write_text(json.dumps(reports, indent=2) + "\n")


if __name__ == "__main__":
    main()
