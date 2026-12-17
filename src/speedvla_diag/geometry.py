"""SO(3)/SE(3) geometry, error decomposition, and local responsiveness metrics."""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np


def axis_angle_to_rotmat(rotvec: np.ndarray) -> np.ndarray:
    """Convert a 3D axis-angle vector to a 3x3 SO(3) rotation matrix (Rodrigues)."""
    v = np.asarray(rotvec, dtype=np.float64)
    theta = float(np.linalg.norm(v))
    if theta < 1e-10:
        # First-order skew approximation is exact to O(theta^2)
        vx, vy, vz = v
        return np.array(
            [
                [1.0, -vz, vy],
                [vz, 1.0, -vx],
                [-vy, vx, 1.0],
            ],
            dtype=np.float64,
        )
    axis = v / theta
    kx, ky, kz = axis
    K = np.array(
        [
            [0.0, -kz, ky],
            [kz, 0.0, -kx],
            [-ky, kx, 0.0],
        ],
        dtype=np.float64,
    )
    return np.eye(3) + math.sin(theta) * K + (1.0 - math.cos(theta)) * (K @ K)


def rotmat_to_axis_angle(R: np.ndarray) -> np.ndarray:
    """Convert a 3x3 rotation matrix back to a 3D axis-angle vector."""
    R = np.asarray(R, dtype=np.float64)
    cos_theta = float(np.clip((np.trace(R) - 1.0) * 0.5, -1.0, 1.0))
    theta = math.acos(cos_theta)
    if theta < 1e-8:
        return 0.5 * np.array(
            [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]],
            dtype=np.float64,
        )
    if abs(math.pi - theta) < 1e-5:
        # Near pi: extract axis from diagonal of (R + I) / 2
        diag = np.clip((np.diag(R) + 1.0) * 0.5, 0.0, 1.0)
        axis = np.sqrt(diag)
        if R[2, 1] - R[1, 2] < 0:
            axis[0] = -axis[0]
        if R[0, 2] - R[2, 0] < 0:
            axis[1] = -axis[1]
        if R[1, 0] - R[0, 1] < 0:
            axis[2] = -axis[2]
        n = float(np.linalg.norm(axis))
        return (axis / max(n, 1e-12)) * theta
    denom = 2.0 * math.sin(theta)
    axis = np.array(
        [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]],
        dtype=np.float64,
    ) / denom
    return axis * theta


def quat_xyzw_to_rotmat(quat: np.ndarray) -> np.ndarray:
    """Convert xyzw quaternion to 3x3 rotation matrix."""
    q = np.asarray(quat, dtype=np.float64)
    norm = float(np.linalg.norm(q))
    if norm < 1e-12:
        return np.eye(3)
    x, y, z, w = q / norm
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def orientation_error_rad(quat_a_xyzw: np.ndarray, quat_b_xyzw: np.ndarray) -> float:
    """Geodesic SO(3) angle error in radians between two xyzw quaternions."""
    Ra = quat_xyzw_to_rotmat(quat_a_xyzw)
    Rb = quat_xyzw_to_rotmat(quat_b_xyzw)
    R_rel = Ra.T @ Rb
    cos_val = float(np.clip((np.trace(R_rel) - 1.0) * 0.5, -1.0, 1.0))
    return math.acos(cos_val)


def orientation_delta_axis_angle(
    quat_target_xyzw: np.ndarray, quat_current_xyzw: np.ndarray
) -> np.ndarray:
    """Axis-angle rotation required to rotate current orientation to target."""
    Rt = quat_xyzw_to_rotmat(quat_target_xyzw)
    Rc = quat_xyzw_to_rotmat(quat_current_xyzw)
    return rotmat_to_axis_angle(Rt @ Rc.T)


def compose_axis_angle_deltas(
    deltas_rotvec: np.ndarray, rot_scale: float = 0.5
) -> np.ndarray:
    """Exact SO(3) composition of sequential normalized axis-angle deltas.

    In LIBERO/RoboCasa OSC, a normalized rotation action component `a_r` maps to
    `rot_scale * a_r` radians (default 0.5 rad per unit). Componentwise summation
    ignores SO(3) non-commutativity; this function composes the exact rotations
    and converts back to the normalized action unit.
    """
    arr = np.asarray(deltas_rotvec, dtype=np.float64)
    if arr.ndim == 1:
        return arr.copy()
    R_total = np.eye(3, dtype=np.float64)
    for row in arr:
        R_step = axis_angle_to_rotmat(row * rot_scale)
        R_total = R_step @ R_total
    return rotmat_to_axis_angle(R_total) / rot_scale


def decompose_path_error(
    pos_ref: np.ndarray, pos_actual: np.ndarray, path_tangent: np.ndarray
) -> Tuple[float, float, float]:
    """Decompose 3D tracking error into total, tangential lag, and cross-track norm.

    Returns:
        (e_total, e_parallel_signed, e_perp)
        Positive e_parallel_signed means actual position lags behind pos_ref
        along path_tangent.
    """
    err = np.asarray(pos_ref, dtype=np.float64) - np.asarray(pos_actual, dtype=np.float64)
    e_total = float(np.linalg.norm(err))
    t = np.asarray(path_tangent, dtype=np.float64)
    t_norm = float(np.linalg.norm(t))
    if t_norm < 1e-9:
        return e_total, 0.0, e_total
    t_hat = t / t_norm
    e_par = float(np.dot(err, t_hat))
    e_perp_vec = err - e_par * t_hat
    e_perp = float(np.linalg.norm(e_perp_vec))
    return e_total, e_par, e_perp


def empirical_response_gain(
    delta_pos_actual: np.ndarray,
    cmd_pos_delta: np.ndarray,
    pos_unit_m: float = 0.05,
    min_cmd_norm: float = 1e-4,
) -> float:
    """Estimate realized displacement ratio eta_k along the commanded direction.

    Used in E1c to distinguish compensable lag (eta near nominal free-space gain)
    from actuator saturation or contact blocking (eta drops abruptly).
    """
    cmd_m = np.asarray(cmd_pos_delta, dtype=np.float64) * pos_unit_m
    denom = float(np.dot(cmd_m, cmd_m))
    if denom < min_cmd_norm * min_cmd_norm:
        return 1.0
    actual = np.asarray(delta_pos_actual, dtype=np.float64)
    return float(np.dot(actual, cmd_m) / denom)
