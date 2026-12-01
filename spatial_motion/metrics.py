"""Geometry checks in Panda base coordinates."""
import numpy as np
from scipy.spatial import cKDTree

from .env import JUNCTION_HOLD

from .plan import PLANES, TRACK_TOLERANCE_M


def angle(a, b):
    norms = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.degrees(np.arccos(np.clip(a @ b / norms, -1, 1)))) if norms else 180.0


def line_metrics(target, actual):
    desired = target[-1] - target[0]
    displacement = actual[-1] - actual[0]
    length = abs(np.linalg.norm(displacement) - np.linalg.norm(desired))
    heading = angle(desired, displacement)
    direction = desired / np.linalg.norm(desired)
    points = actual - target[0]
    deviation = np.linalg.norm(points - (points @ direction)[:, None] * direction, axis=1).max()
    return dict(length_error_m=float(length), heading_error_deg=heading, lateral_error_m=float(deviation),
                passed=bool(length <= 0.01 and heading <= 10 and deviation <= 0.01))


def curve_metrics(motion, target, actual):
    p = motion.parameters
    u, v = PLANES[motion.plane]
    n = np.cross(u, v)
    if p.get("face") == "cross":
        heading = np.radians(p["heading_deg"])
        forward = np.cos(heading) * u + np.sin(heading) * v
        u, v = np.cross(n, forward), n
        n = np.cross(u, v)
    rise = p.get("rise_cm", 0) / 100
    planar = actual - (target - target[0]) @ n[:, None] * n
    centered = planar - planar.mean(axis=0)
    _, _, basis = np.linalg.svd(centered, full_matrices=False)
    fit_u, fit_n = basis[[0, 2]]
    if fit_n @ n < 0:
        fit_n = -fit_n
    x, y = centered @ fit_u, centered @ np.cross(fit_n, fit_u)
    cx, cy, intercept = np.linalg.lstsq(
        np.column_stack((2 * x, 2 * y, np.ones_like(x))), x * x + y * y, rcond=None
    )[0]
    diameter = 2 * np.sqrt(max(0, intercept + cx**2 + cy**2))
    azimuth = np.unwrap(np.arctan2(y - cy, x - cx))
    sweep = float(np.degrees(azimuth[-1] - azimuth[0]))
    sweep_error = abs(p.get("sweep_deg", 360 * p.get("turns", 1)) - p["rotation"] * sweep)
    diameter_error = abs(diameter - p["diameter_cm"] / 100)
    plane_error = angle(n, fit_n)
    axial_error = abs((actual[-1] - actual[0]) @ n - rise)
    closing_error = float(np.linalg.norm(actual[-1] - actual[0] - rise * n))
    full_turn = motion.kind != "arc"
    return dict(diameter_error_m=float(diameter_error), normal_error_deg=plane_error,
                sweep_deg=sweep, sweep_error_deg=sweep_error, axial_error_m=float(axial_error),
                closure_error_m=closing_error if full_turn else None,
                passed=bool(diameter_error <= 0.01 and plane_error <= 10 and sweep_error <= 10
                            and axial_error <= 0.01 and (not full_turn or closing_error <= 0.01)))


def measure(motion, target, actual, collision):
    error = np.linalg.norm(target - actual, axis=1)
    path_error = max(cKDTree(target).query(actual)[0].max(), cKDTree(actual).query(target)[0].max())
    segments = {
        "line": ("line",), "circle": ("curve",), "arc": ("curve",), "helix": ("curve",),
        "line_line": ("line", "line"), "line_circle": ("line", "curve"),
        "zigzag_circle": ("line", "line", "curve"), "circle_line": ("curve", "line"),
    }[motion.kind]
    details = []
    start = 0
    for index, (kind, end) in enumerate(zip(segments, motion.segment_ends)):
        end = len(target) - 1 if index == len(segments) - 1 else end + (index + 1) * JUNCTION_HOLD
        desired, measured = target[start:end + 1], actual[start:end + 1]
        metrics = line_metrics(desired, measured) if kind == "line" else curve_metrics(motion, desired, measured)
        details.append(metrics)
        start = end
    return dict(max_tracking_error_m=float(error.max()), max_geometric_error_m=float(path_error), endpoint_error_m=float(error[-1]),
                collision=collision, segments=details,
                passed=bool(not collision and path_error <= TRACK_TOLERANCE_M
                            and all(detail["passed"] for detail in details)))
