"""Run paired public openpi LIBERO policy trials in SpatialMotion."""
import argparse
import csv
import json
from pathlib import Path

import gymnasium as gym
import imageio.v2 as imageio
import matplotlib
import numpy as np
import torch
from scipy.spatial.transform import Rotation

matplotlib.use("Agg")
from matplotlib import pyplot as plt

from .collect import as_numpy, prepare
from .env import CAMERAS
from .metrics import measure
from .plan import build_motion


START = (0.505, 0.0, 0.260)
OSC_SCALE = np.array([0.05, 0.05, 0.05, 0.5, 0.5, 0.5])
# World position of the mounted Panda base in the LIBERO 1 m tabletop setting.
LIBERO_TABLETOP_BASE_M = np.array([-0.66, 0.0, 0.912])
LINE = "Move your end effector in a straight line {length} cm along the positive {axis} axis of the robot base. Then stop."
CIRCLE = (
    "Trace one 10 cm diameter circle in the robot base XY plane. Start at the circle's "
    "positive X edge and move {direction} as viewed from above. Then stop."
)
CASES = {
    "D1": ("line", {"length_cm": 10, "heading_deg": 0}, LINE.format(length=10, axis="X")),
    "D2": ("line", {"length_cm": 10, "heading_deg": 90}, LINE.format(length=10, axis="Y")),
    "L1": ("line", {"length_cm": 10, "heading_deg": 0}, LINE.format(length=10, axis="X")),
    "L2": ("line", {"length_cm": 20, "heading_deg": 0}, LINE.format(length=20, axis="X")),
    "C1": ("circle", {"diameter_cm": 10, "radial_deg": 0, "rotation": -1}, CIRCLE.format(direction="clockwise")),
    "C2": ("circle", {"diameter_cm": 10, "radial_deg": 0, "rotation": 1}, CIRCLE.format(direction="counterclockwise")),
}

EXTENDED_CASES = {
    "D3": ("line", {"length_cm": 10, "heading_deg": 180}, "XY",
           "Move your end effector in a straight line 10 cm along the negative X axis of the robot base. Then stop."),
    "D4": ("line", {"length_cm": 10, "heading_deg": 270}, "XY",
           "Move your end effector in a straight line 10 cm along the negative Y axis of the robot base. Then stop."),
    "D5": ("line", {"length_cm": 10, "heading_deg": 90}, "XZ",
           LINE.format(length=10, axis="Z")),
    "D6": ("line", {"length_cm": 10, "heading_deg": 45}, "XY",
           "Move your end effector in a straight line for 10 cm, halfway between the positive X and positive Y axes of the robot base. Then stop."),
    "C3": ("circle", {"diameter_cm": 12, "radial_deg": 0, "rotation": 1}, "XY",
           "Trace one 12 cm diameter circle in the robot base XY plane. Start at the circle's positive X edge and move counterclockwise as viewed from above. Then stop."),
    "C4": ("circle", {"diameter_cm": 12, "radial_deg": 0, "rotation": -1}, "XY",
           "Trace one 12 cm diameter circle in the robot base XY plane. Start at the circle's positive X edge and move clockwise as viewed from above. Then stop."),
    "C5": ("circle", {"diameter_cm": 10, "radial_deg": 0, "rotation": 1}, "XZ",
           "Trace one 10 cm diameter circle in the robot base XZ plane. Start at the circle's positive X edge and initially move toward positive Z. Then stop."),
    "C6": ("circle", {"diameter_cm": 10, "radial_deg": 0, "rotation": 1}, "YZ",
           "Trace one 10 cm diameter circle in the robot base YZ plane. Start at the circle's positive Y edge and initially move toward positive Z. Then stop."),
}
CASES = {case_id: (kind, params, "XY", prompt) for case_id, (kind, params, prompt) in CASES.items()}


def absolute_action(command, xyz, rotation):
    delta_xyz, delta_rotation = np.split(np.clip(command[:6], -1, 1) * OSC_SCALE, 2)
    orientation = Rotation.from_rotvec(delta_rotation) * rotation
    return np.r_[xyz + delta_xyz, orientation.as_euler("XYZ"), 1.0].astype(np.float32)


def expert_command(target_xyz, target_rotation, xyz, rotation):
    delta_rotation = (target_rotation * rotation.inv()).as_rotvec()
    delta_pose = np.r_[target_xyz - xyz, delta_rotation] / OSC_SCALE
    return np.r_[delta_pose, -1.0]


def tcp_pose(raw):
    pose = as_numpy(raw.tcp_in_base.raw_pose)[0]
    return pose[:3].copy(), Rotation.from_quat(pose[3:], scalar_first=True)


def frames(obs):
    return [as_numpy(obs["sensor_data"][camera]["rgb"][0]) for camera in CAMERAS]


def libero_state(xyz, rotation, raw):
    quaternion = rotation.as_quat()
    # Keep the down-facing Panda pose on the same side of the axis-angle branch cut.
    if quaternion[0] < 0:
        quaternion = -quaternion
    vector, scalar = quaternion[:3], quaternion[3]
    norm = np.linalg.norm(vector)
    rotation_vector = vector * (2 * np.arctan2(norm, scalar) / norm) if norm else vector
    left, right = as_numpy(raw.agent.robot.get_qpos())[0, -2:]
    return np.r_[xyz + LIBERO_TABLETOP_BASE_M, rotation_vector, left, -right].astype(np.float32)


def policy_command(client, image_tools, held_frames, xyz, rotation, raw, prompt):
    third_view, wrist = [
        image_tools.convert_to_uint8(image_tools.resize_with_pad(frame, 224, 224))
        for frame in held_frames
    ]
    chunk = np.asarray(client.infer({
        "observation/image": third_view,
        "observation/wrist_image": wrist,
        "observation/state": libero_state(xyz, rotation, raw),
        "prompt": prompt,
    })["actions"])
    if chunk.ndim != 2 or not chunk.shape[0] or chunk.shape[1] != 7 or not np.isfinite(chunk[0]).all():
        raise ValueError(f"Invalid action chunk from policy: {chunk.shape}")
    return chunk[0]


def score(motion, reference, actual):
    displacement = actual - actual[0]
    max_displacement = float(np.linalg.norm(displacement, axis=1).max())
    endpoint_distance = float(np.linalg.norm(displacement[-1]))
    report = {
        "max_displacement_cm": 100 * max_displacement,
        "endpoint_distance_cm": 100 * endpoint_distance,
        "delta_x_cm": 100 * float(displacement[-1, 0]),
        "delta_y_cm": 100 * float(displacement[-1, 1]),
        "delta_z_cm": 100 * float(displacement[-1, 2]),
        "path_length_cm": 100 * float(np.linalg.norm(np.diff(actual, axis=0), axis=1).sum()),
        "end_error_cm": 100 * float(np.linalg.norm(actual[-1] - reference[-1])),
        "passed": False,
    }
    if max_displacement < 0.005:
        return dict(report, status="almost_stationary")
    if motion.kind == "line":
        if endpoint_distance < 1e-8:
            return dict(report, status="returned_to_start")
        vector = reference[-1] - reference[0]
        progress = np.clip((actual - reference[0]) @ vector / (vector @ vector), 0, 1)
        nearest = reference[0] + progress[:, None] * vector
        deviation = float(np.linalg.norm(actual - nearest, axis=1).max()) * 100
        report["max_segment_deviation_cm"] = deviation
    elif len(actual) < 3 or np.linalg.svd(displacement, compute_uv=False)[1] < 0.005:
        return dict(report, status="degenerate_circle")
    report.update(measure(motion.metadata(), reference, actual))
    if motion.kind == "line":
        report["passed"] &= report["max_segment_deviation_cm"] <= 1
    return dict(report, status="pass" if report["passed"] else "geometry_failed")


def draw_projection(ax, reference, actual, axes):
    first, second = axes
    ax.plot(reference[:, first], reference[:, second], "--", color="#51657e", label="Target")
    ax.plot(actual[:, first], actual[:, second], color="#146c9c", label="Measured")
    for path, color in ((reference, "#51657e"), (actual, "#146c9c")):
        points = path[:, list(axes)]
        length = np.r_[0, np.linalg.norm(np.diff(points, axis=0), axis=1).cumsum()]
        if length[-1] > 1:
            for fraction in (0.3, 0.65):
                before, after = np.searchsorted(length, length[-1] * np.array([fraction - 0.06, fraction]))
                if before < after:
                    ax.annotate("", xy=points[after], xytext=points[before],
                                arrowprops={"arrowstyle": "->", "color": color})
    ax.scatter(*actual[0, list(axes)], color="#1f7b75", marker="o", label="Start", s=25)
    ax.scatter(*actual[-1, list(axes)], color="#bc4933", marker="x", label="End", s=45)
    ax.set(xlabel=f"TCP {'XYZ'[first]} from start (cm)", ylabel=f"TCP {'XYZ'[second]} from start (cm)", aspect="equal")
    ax.grid(alpha=0.25)


def square_limits(ax, points, axes):
    plane = points[:, list(axes)]
    low = plane.min(axis=0)
    high = plane.max(axis=0)
    center = (low + high) / 2
    radius = max(1.0, 0.55 * float((high - low).max()))
    ax.set(xlim=(center[0] - radius, center[0] + radius), ylim=(center[1] - radius, center[1] + radius))


def plot_trial(output, case_id, reference, actual, score_report):
    figure, axes = plt.subplots(1, 3, figsize=(14, 4.7), layout="constrained")
    offset = reference[0]
    reference = (reference - offset) * 100
    actual = (actual - offset) * 100
    for ax, projection in zip(axes, ((0, 1), (0, 2), (1, 2))):
        draw_projection(ax, reference, actual, projection)
        square_limits(ax, np.concatenate((reference, actual)), projection)
    axes[-1].legend(loc="best")
    figure.suptitle(f"SpatialMotion {case_id} · {score_report['status']}")
    figure.savefig(output / "trajectory.png", dpi=140)
    plt.close(figure)


def plot_overview(output, trials):
    rows = len(trials) // 2
    figure, axes = plt.subplots(rows, 2, figsize=(10, 4 * rows), layout="constrained")
    for index, row in enumerate(axes):
        row_paths = []
        projections = []
        for ax, (report, reference, actual) in zip(row, trials[index * 2 : index * 2 + 2]):
            offset = reference[0]
            reference = (reference - offset) * 100
            actual = (actual - offset) * 100
            projection = tuple("XYZ".index(axis) for axis in report["plane"])
            draw_projection(ax, reference, actual, projection)
            ax.set_title(f"{report['case_id']} · {report['status']}")
            row_paths.append(np.concatenate((reference, actual)))
            projections.append(projection)
        for ax, points, projection in zip(row, row_paths, projections):
            comparison = np.concatenate(row_paths) if projections[0] == projections[1] else points
            square_limits(ax, comparison, projection)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside upper center", ncols=4)
    figure.savefig(output / "overview.png", dpi=130)
    plt.close(figure)


def run_trial(env, args, case_id, case, client, image_tools):
    kind, parameters, plane, prompt = case
    output = args.output / case_id
    output.mkdir(exist_ok=False, parents=True)
    motion = build_motion(kind, plane, parameters)
    obs, tail = prepare(env, args.seed, np.asarray([args.start], dtype=np.float32))
    raw = env.unwrapped
    xyz, rotation = tcp_pose(raw)
    initial_policy_state = libero_state(xyz, rotation, raw).tolist() if client else None
    start_error = float(np.linalg.norm(xyz - np.asarray(args.start)))
    if start_error > 0.002:
        raise RuntimeError(f"Start tracking error: {start_error * 100:.2f} mm")
    reference = motion.path.astype(np.float64) + xyz
    actual = [xyz]
    target_rotation = Rotation.from_euler("XYZ", as_numpy(tail)[0, :3])
    captured = frames(obs)
    stop_reason = "step_limit"
    columns = ["step", "time_s", "tcp_x_m", "tcp_y_m", "tcp_z_m"]
    columns += [f"{group}_{name}" for group in ("model", "sim") for name in ("x", "y", "z", "rx", "ry", "rz", "grip")]
    with (output / "rollout.csv").open("w", newline="") as handle, imageio.get_writer(
        output / "rollout.mp4", fps=raw.control_freq, codec="libx264", ffmpeg_log_level="error",
    ) as video:
        writer = csv.writer(handle)
        writer.writerow(columns)
        writer.writerow([0, 0.0, *xyz, *([""] * 14)])
        video.append_data(np.concatenate(captured, axis=1))
        for step in range(1, args.steps + 1):
            if args.expert:
                desired = reference[min(step, len(reference) - 1)]
                command = expert_command(desired, target_rotation, xyz, rotation)
            elif args.stationary:
                command = np.zeros(7)
            else:
                command = policy_command(client, image_tools, captured, xyz, rotation, raw, prompt)
            action = absolute_action(command, xyz, rotation)
            if args.expert:
                np.testing.assert_allclose(action[:3], desired, atol=1e-6)
            obs, _, terminated, truncated, _ = env.step(torch.as_tensor(action[None], device=raw.device))
            xyz, rotation = tcp_pose(raw)
            captured = frames(obs)
            actual.append(xyz)
            video.append_data(np.concatenate(captured, axis=1))
            writer.writerow([step, step / raw.control_freq, *xyz, *command, *action])
            if bool(terminated.item()) or bool(truncated.item()):
                stop_reason = "environment_terminated" if bool(terminated.item()) else "environment_truncated"
                break
    actual = np.stack(actual)
    report = dict(score(motion, reference, actual), case_id=case_id, prompt=prompt, kind=kind, plane=plane,
                  parameters=parameters, start_xyz_m=actual[0].tolist(), seed=args.seed,
                  start_error_mm=1000 * start_error, steps=len(actual) - 1,
                  control_hz=raw.control_freq, stop_reason=stop_reason, policy=args.policy_label,
                  relative_action_frame="model Cartesian axes mapped to Panda base", hold_gripper_open=True,
                  initial_policy_state=initial_policy_state,
                  policy_position_offset_m=LIBERO_TABLETOP_BASE_M.tolist() if client else None)
    (output / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    np.save(output / "reference_xyz_m.npy", reference)
    plot_trial(output, case_id, reference, actual, report)
    print(json.dumps(report, allow_nan=False), flush=True)
    return report, reference, actual


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--case", choices=CASES | EXTENDED_CASES, nargs="+")
    selection.add_argument("--extended", action="store_true", help="Run eight additional direction and circle trials.")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--start", type=float, nargs=3, default=START)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--expert", action="store_true", help="Replay reference through the same action bridge.")
    mode.add_argument("--stationary", action="store_true", help="Check zero incremental pose commands.")
    args = parser.parse_args()
    cases = CASES | EXTENDED_CASES
    case_ids = args.case or (EXTENDED_CASES if args.extended else CASES)
    client = image_tools = None
    args.policy_label = "scripted_expert" if args.expert else "zero_command" if args.stationary else "pi05_libero"
    if not (args.expert or args.stationary):
        from openpi_client import image_tools, websocket_client_policy

        client = websocket_client_policy.WebsocketClientPolicy(host=args.host, port=args.port)

    env = gym.make("SpatialMotion-v1", num_envs=1, obs_mode="rgb", sim_backend="gpu",
                   render_backend="gpu", control_mode="pd_ee_pose")
    try:
        trials = [run_trial(env, args, case_id, cases[case_id], client, image_tools) for case_id in case_ids]
    finally:
        env.close()
    rows = [trial[0] for trial in trials]
    fields = dict.fromkeys(key for row in rows for key in row)
    with (args.output / "summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields))
        writer.writeheader()
        writer.writerows(rows)
    if not args.case:
        plot_overview(args.output, trials)


if __name__ == "__main__":
    main()
