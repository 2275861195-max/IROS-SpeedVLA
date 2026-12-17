"""Strictly time-matched speed schedules and chunk compression operators.

Key invariant for E2:
    Given total source span U and exact physical execution budget K steps,
    `step`, `trapezoid`, and `scurve` all satisfy `sum(v_k) == U` in K steps,
    so any reduction in physical interaction failure cannot be confounded by
    secretly slowing down the segment.
"""

from __future__ import annotations

import math
from typing import Literal

import numpy as np

from .geometry import compose_axis_angle_deltas

ScheduleKind = Literal["step", "trapezoid", "scurve"]
CompressionMode = Literal["cumulative", "se3_exact"]


def build_time_matched_schedule(
    source_span: float,
    num_steps: int,
    kind: ScheduleKind = "step",
    ramp_steps: int = 2,
    min_edge_ratio: float = 0.35,
) -> np.ndarray:
    """Return length-K source-advance vector v_k summing exactly to `source_span`.

    Args:
        source_span: Total source rows U to consume across the segment.
        num_steps: Exact physical control steps K (held strictly fixed across kinds).
        kind:
            - "step": constant advance U / K per step (abrupt jump at boundaries).
            - "trapezoid": linear ramp up/down over `ramp_steps`, higher cruise so sum==U.
            - "scurve": raised-cosine (C^1 smooth acceleration) ramp, higher cruise so sum==U.
        ramp_steps: Number of edge steps on each side for ramping.
        min_edge_ratio: Minimum edge velocity relative to uniform speed (0 < r < 1).
    """
    if num_steps <= 0:
        raise ValueError(f"num_steps must be positive, got {num_steps}")
    if source_span <= 0.0:
        raise ValueError(f"source_span must be positive, got {source_span}")

    if kind == "step" or num_steps <= 2 or ramp_steps <= 0:
        return np.full(num_steps, float(source_span) / float(num_steps), dtype=np.float64)

    r = min(ramp_steps, num_steps // 2)
    weights = np.ones(num_steps, dtype=np.float64)
    for i in range(r):
        # Normalized edge coordinate in (0, 1]
        frac = (i + 0.5) / float(r)
        if kind == "trapezoid":
            scale = min_edge_ratio + (1.0 - min_edge_ratio) * frac
        elif kind == "scurve":
            smooth = 0.5 * (1.0 - math.cos(math.pi * frac))
            scale = min_edge_ratio + (1.0 - min_edge_ratio) * smooth
        else:
            raise ValueError(f"Unknown schedule kind: {kind}")
        weights[i] = scale
        weights[num_steps - 1 - i] = scale

    # Exact normalization guarantees sum(v_k) == source_span in exact num_steps
    v = weights * (float(source_span) / float(np.sum(weights)))
    return v


def compress_chunk_by_schedule(
    action_chunk: np.ndarray,
    v_schedule: np.ndarray,
    u_start: float = 0.0,
    compression_mode: CompressionMode = "cumulative",
    arm_pos_slice: slice = slice(0, 3),
    arm_rot_slice: slice = slice(3, 6),
    gripper_index: int = 6,
    rot_scale: float = 0.5,
) -> np.ndarray:
    """Compress a frozen-policy action chunk along a source-advance schedule v_k.

    Supports both LIBERO (H, 7) and RoboCasa (H, 12) action chunks:
    - Arm translation dims are linearly interpolated on the cumulative integral.
    - Arm rotation dims use either componentwise summation (`cumulative`, matching
      existing LIBERO/FreeSpeed/PTS baselines) or exact SO(3) composition
      (`se3_exact`, isolating compression distortion in E1a).
    - Gripper dim uses right-endpoint zero-order hold (matching `runtime_retime.py`).
    - Any extra trailing dimensions (e.g., RoboCasa 5-DoF base/torso/mode) are
      accumulated for continuous dims (7:11) and ZOH for discrete mode gate (11).
    """
    actions = np.asarray(action_chunk, dtype=np.float64)
    H, D = actions.shape
    v = np.asarray(v_schedule, dtype=np.float64)
    K = len(v)
    knots = np.zeros(K + 1, dtype=np.float64)
    knots[0] = float(u_start)
    knots[1:] = float(u_start) + np.cumsum(v)
    if knots[-1] > H + 1e-6:
        raise ValueError(f"Schedule reaches u={knots[-1]:.4f} > chunk horizon H={H}")
    knots = np.clip(knots, 0.0, float(H))

    src_grid = np.arange(H + 1, dtype=np.float64)
    cumulative = np.zeros((H + 1, D), dtype=np.float64)
    cumulative[1:] = np.cumsum(actions, axis=0)

    out = np.zeros((K, D), dtype=np.float64)
    # Continuous interpolation for all dims first
    for dim in range(D):
        if dim == gripper_index or (D == 12 and dim == 11):
            continue
        sampled = np.interp(knots, src_grid, cumulative[:, dim])
        out[:, dim] = np.diff(sampled)

    # Optional exact SO(3) composition for arm rotation
    if compression_mode == "se3_exact":
        for k in range(K):
            u0, u1 = knots[k], knots[k + 1]
            sub_rotvecs = _extract_fractional_rotvecs(actions[:, arm_rot_slice], u0, u1)
            out[k, arm_rot_slice] = compose_axis_angle_deltas(
                sub_rotvecs, rot_scale=rot_scale
            )

    # Right-endpoint ZOH for discrete/gripper channels
    for k in range(K):
        right_inside = np.nextafter(knots[k + 1], -math.inf)
        src_idx = min(max(int(math.floor(right_inside)), 0), H - 1)
        out[k, gripper_index] = actions[src_idx, gripper_index]
        if D == 12:
            out[k, 11] = actions[src_idx, 11]

    return out.astype(np.float32)


def _extract_fractional_rotvecs(
    rot_actions: np.ndarray, u0: float, u1: float
) -> np.ndarray:
    """Slice fractional source interval [u0, u1] into ordered rotation deltas."""
    H = rot_actions.shape[0]
    i0 = min(max(int(math.floor(u0)), 0), H - 1)
    i1 = min(max(int(math.ceil(u1)) - 1, i0), H - 1)
    pieces = []
    for i in range(i0, i1 + 1):
        lo = max(u0, float(i))
        hi = min(u1, float(i + 1))
        frac = hi - lo
        if frac > 1e-12:
            pieces.append(rot_actions[i] * frac)
    if not pieces:
        return np.zeros((1, 3), dtype=np.float64)
    return np.stack(pieces, axis=0)


def compute_kinematic_smoothness(positions: np.ndarray, dt: float = 0.05) -> dict:
    """Compute peak velocity, peak acceleration, and peak jerk from a 3D trajectory."""
    pos = np.asarray(positions, dtype=np.float64)
    if len(pos) < 2:
        return {"peak_vel": 0.0, "peak_acc": 0.0, "peak_jerk": 0.0}
    vel = np.diff(pos, axis=0) / dt
    peak_vel = float(np.max(np.linalg.norm(vel, axis=1)))
    if len(vel) < 2:
        return {"peak_vel": peak_vel, "peak_acc": 0.0, "peak_jerk": 0.0}
    acc = np.diff(vel, axis=0) / dt
    peak_acc = float(np.max(np.linalg.norm(acc, axis=1)))
    if len(acc) < 2:
        return {"peak_vel": peak_vel, "peak_acc": peak_acc, "peak_jerk": 0.0}
    jerk = np.diff(acc, axis=0) / dt
    peak_jerk = float(np.max(np.linalg.norm(jerk, axis=1)))
    return {"peak_vel": peak_vel, "peak_acc": peak_acc, "peak_jerk": peak_jerk}
