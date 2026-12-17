"""Module 1 Prototype: Intent Reference Extraction (Task-Relevant Physical Fidelity).

Implements the Dual-Trajectory, Single-Anchor principle:
- The Native Reference trajectory X^native is anchored ONCE at the physical state
  when the chunk is generated (x_{k0}) and NEVER re-anchored to drifted states.
- Different source indices u in [1..U] carry distinct physical fidelity tiers:
    1. Event milestones (e.g. gripper transitions / mode switches): tight pose + sync window.
    2. Critical interaction states (high curvature / low-speed alignment valleys): tight tube.
    3. Terminal handover state (u == U): tight landing tube to keep next VLA query in-distribution.
    4. Non-critical interior states: bounded loose corridor to give Option C freedom.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np


@dataclass
class ChunkIntent:
    """Fixed-anchor native physical reference and per-step fidelity tolerances."""

    raw_chunk: np.ndarray                   # (H, D) frozen VLA output
    coverage: int                           # U <= H source rows covered
    anchor_pos: np.ndarray                  # (3,) initial EEF pos at chunk start
    anchor_quat: np.ndarray                 # (4,) initial EEF quat (xyzw) at chunk start
    native_positions: np.ndarray            # (U+1, 3) fixed-anchor X^native[0..U]
    native_quats: np.ndarray                # (U+1, 4) fixed-anchor R^native[0..U]
    native_grippers: np.ndarray             # (U+1,) realized gripper opening at 1x
    event_steps: List[int] = field(default_factory=list)
    critical_steps: List[int] = field(default_factory=list)
    pos_tolerances_m: np.ndarray = field(default_factory=lambda: np.zeros(0))
    step_weights: np.ndarray = field(default_factory=lambda: np.zeros(0))
    tangents: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))

    def interpolate_reference(self, u: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Interpolate fixed-anchor native reference (pos, quat, tangent) at source u."""
        U = self.coverage
        u_c = float(np.clip(u, 0.0, float(U)))
        i0 = min(int(np.floor(u_c)), U)
        i1 = min(i0 + 1, U)
        alpha = u_c - float(i0)
        pos = (1.0 - alpha) * self.native_positions[i0] + alpha * self.native_positions[i1]
        # Normalized linear interpolation (NLERP) is smooth for small inter-step deltas
        q0, q1 = self.native_quats[i0], self.native_quats[i1]
        if float(np.dot(q0, q1)) < 0.0:
            q1 = -q1
        quat = (1.0 - alpha) * q0 + alpha * q1
        qnorm = float(np.linalg.norm(quat))
        quat = quat / max(qnorm, 1e-12)
        tangent = self.tangents[min(i1, len(self.tangents) - 1)]
        return pos, quat, tangent


def detect_chunk_events_and_criticality(
    raw_chunk: np.ndarray,
    coverage: int,
    prev_gripper_sign: float,
    gripper_index: int = 6,
    curvature_cos_thresh: float = 0.85,
) -> tuple[List[int], List[int]]:
    """Identify event milestone indices (1..U) and high-curvature/valley critical indices."""
    actions = np.asarray(raw_chunk, dtype=np.float64)[:coverage]
    events: List[int] = []
    critical: List[int] = []

    last_sign = 1.0 if prev_gripper_sign >= 0 else -1.0
    for i in range(coverage):
        g_sign = 1.0 if actions[i, gripper_index] >= 0 else -1.0
        if g_sign != last_sign:
            events.append(i + 1)
            last_sign = g_sign
        # RoboCasa mode gate switch (dim 11) if present
        if actions.shape[1] == 12 and i > 0:
            if np.sign(actions[i, 11]) != np.sign(actions[i - 1, 11]):
                if (i + 1) not in events:
                    events.append(i + 1)

    # Geometric curvature / directional inconsistency and speed valleys
    speeds = np.linalg.norm(actions[:, :3], axis=1)
    median_speed = float(np.median(speeds)) if len(speeds) > 0 else 0.0
    for i in range(1, coverage):
        v_prev = actions[i - 1, :3]
        v_curr = actions[i, :3]
        n_prev = float(np.linalg.norm(v_prev))
        n_curr = float(np.linalg.norm(v_curr))
        is_turn = False
        if n_prev > 1e-4 and n_curr > 1e-4:
            cos_sim = float(np.dot(v_prev, v_curr) / (n_prev * n_curr))
            if cos_sim < curvature_cos_thresh:
                is_turn = True
        is_valley = median_speed > 1e-4 and speeds[i] < 0.35 * median_speed
        if (is_turn or is_valley) and (i + 1) not in events:
            critical.append(i + 1)

    return events, critical


def extract_chunk_intent(
    raw_chunk: np.ndarray,
    coverage: int,
    native_positions: np.ndarray,
    native_quats: np.ndarray,
    native_grippers: np.ndarray,
    prev_gripper_sign: float,
    corridor_loose_m: float = 0.030,
    milestone_tight_m: float = 0.008,
    terminal_tight_m: float = 0.010,
    gripper_index: int = 6,
) -> ChunkIntent:
    """Build fixed-anchor ChunkIntent with tiered Task-Relevant Physical Fidelity."""
    pos_arr = np.asarray(native_positions, dtype=np.float64)
    quat_arr = np.asarray(native_quats, dtype=np.float64)
    grip_arr = np.asarray(native_grippers, dtype=np.float64)
    assert len(pos_arr) == coverage + 1, f"Expected {coverage + 1} native poses, got {len(pos_arr)}"

    events, critical = detect_chunk_events_and_criticality(
        raw_chunk, coverage, prev_gripper_sign, gripper_index=gripper_index
    )

    tolerances = np.full(coverage + 1, corridor_loose_m, dtype=np.float64)
    weights = np.full(coverage + 1, 1.0, dtype=np.float64)
    tolerances[0] = milestone_tight_m
    weights[0] = 0.0  # initial state is fixed

    for idx in critical:
        tolerances[idx] = min(tolerances[idx], milestone_tight_m * 1.5)
        weights[idx] = max(weights[idx], 4.0)

    for idx in events:
        tolerances[idx] = min(tolerances[idx], milestone_tight_m)
        weights[idx] = max(weights[idx], 8.0)

    # Terminal handover state keeps next VLA query inside training distribution
    tolerances[coverage] = min(tolerances[coverage], terminal_tight_m)
    weights[coverage] = max(weights[coverage], 6.0)

    tangents = np.zeros_like(pos_arr)
    if coverage >= 1:
        diffs = np.diff(pos_arr, axis=0)
        tangents[1:] = diffs
        tangents[0] = diffs[0]

    return ChunkIntent(
        raw_chunk=np.asarray(raw_chunk, dtype=np.float32),
        coverage=coverage,
        anchor_pos=pos_arr[0].copy(),
        anchor_quat=quat_arr[0].copy(),
        native_positions=pos_arr,
        native_quats=quat_arr,
        native_grippers=grip_arr,
        event_steps=events,
        critical_steps=critical,
        pos_tolerances_m=tolerances,
        step_weights=weights,
        tangents=tangents,
    )
