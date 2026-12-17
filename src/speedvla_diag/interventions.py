"""Stage-1 zero-training diagnostic probes (E0, E1-Oracle B/C, E2, E3 fork, E4 coverage).

Design invariants:
1. Dual-Trajectory, Single-Anchor: `NativeReference` (ChunkIntent) is computed ONCE
   at the physical state x_{k0} where the chunk is generated and is NEVER re-anchored
   to drifted intermediate states within the chunk.
2. Strictly Time-Matched Comparisons: E1 arms and E2 transition curves consume the
   exact same source span U in the exact same physical step count K.
3. Zero Neural Training: All Stage-1 probes run without training any neural network
   so empirical gains decide Stage-2 modeling and downstream optimization.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np

from .adapters.base import EnvAdapter, PolicyAdapter, RobotProprioState
from .geometry import (
    decompose_path_error,
    empirical_response_gain,
    orientation_delta_axis_angle,
    orientation_error_rad,
)
from .intent import ChunkIntent, extract_chunk_intent
from .schedules import (
    CompressionMode,
    ScheduleKind,
    build_time_matched_schedule,
    compress_chunk_by_schedule,
    compute_kinematic_smoothness,
)
from .telemetry import EpisodeSummary, StepRecord, summarize_step_records


E1Mode = Literal[
    "b0_cumulative",
    "e1a_se3",
    "e1_oracle_b_raw",
    "e1_oracle_b_gated",
    "e1_oracle_c_joint",
]


@dataclass
class GripperWindowState:
    """Optional FW-11 / PCR gripper transition protection (acts as controlled baseline)."""

    close_window: int = 7
    open_window: int = 11
    remaining_rows: float = 0.0
    last_sign: float = -1.0

    def is_protected(self) -> bool:
        return self.remaining_rows > 1e-9

    def on_step(self, executed_gripper_cmd: float, consumed_u: float) -> None:
        self.remaining_rows = max(0.0, self.remaining_rows - consumed_u)
        sign = 1.0 if executed_gripper_cmd >= 0.0 else -1.0
        if sign != self.last_sign:
            self.remaining_rows = float(
                self.close_window if sign > 0.0 else self.open_window
            )
            self.last_sign = sign


def rollout_fixed_anchor_native_reference(
    env: EnvAdapter,
    raw_chunk: np.ndarray,
    coverage: int,
    prev_gripper_sign: float,
    corridor_loose_m: float = 0.030,
    milestone_tight_m: float = 0.008,
    terminal_tight_m: float = 0.010,
) -> ChunkIntent:
    """Capture ground-truth fixed-anchor X^native[0..U] via deterministic sim rollback."""
    saved = env.save_state()
    p0 = env.get_proprio()
    positions = [p0.eef_pos.copy()]
    quats = [p0.eef_quat_xyzw.copy()]
    grippers = [float(p0.gripper_opening)]

    for i in range(coverage):
        obs, _, _, _ = env.step(raw_chunk[i])
        pi = env.get_proprio(obs)
        positions.append(pi.eef_pos.copy())
        quats.append(pi.eef_quat_xyzw.copy())
        grippers.append(float(pi.gripper_opening))

    env.restore_state(saved)
    return extract_chunk_intent(
        raw_chunk=raw_chunk,
        coverage=coverage,
        native_positions=np.stack(positions, axis=0),
        native_quats=np.stack(quats, axis=0),
        native_grippers=np.array(grippers, dtype=np.float64),
        prev_gripper_sign=prev_gripper_sign,
        corridor_loose_m=corridor_loose_m,
        milestone_tight_m=milestone_tight_m,
        terminal_tight_m=terminal_tight_m,
        gripper_index=env.gripper_index,
    )


def _compute_segment_schedule(
    coverage: int,
    speed: float,
    schedule_kind: ScheduleKind,
    ramp_steps: int,
    use_gripper_window: bool,
    gw: GripperWindowState,
    raw_chunk: np.ndarray,
    gripper_index: int,
) -> np.ndarray:
    """Compute source-advance vector v_k for one chunk of `coverage` source rows."""
    if speed <= 1.0 + 1e-9:
        return np.ones(coverage, dtype=np.float64)

    if not use_gripper_window:
        K = max(1, int(round(coverage / speed)))
        return build_time_matched_schedule(
            source_span=float(coverage),
            num_steps=K,
            kind=schedule_kind,
            ramp_steps=ramp_steps,
        )

    # Simulate step-by-step cursor under gripper protection so E1 arms share exact K & u_k
    u = 0.0
    rem = gw.remaining_rows
    last_s = gw.last_sign
    vs: List[float] = []
    while u < coverage - 1e-9:
        rate = 1.0 if rem > 1e-9 else float(speed)
        du = min(rate, float(coverage) - u)
        vs.append(du)
        u_next = u + du
        rem = max(0.0, rem - du)
        idx = min(max(int(math.floor(np.nextafter(u_next, -math.inf))), 0), coverage - 1)
        g_sign = 1.0 if raw_chunk[idx, gripper_index] >= 0.0 else -1.0
        if g_sign != last_s:
            rem = float(gw.close_window if g_sign > 0.0 else gw.open_window)
            last_s = g_sign
        u = u_next

    v_arr = np.array(vs, dtype=np.float64)
    # If schedule_kind is smooth and no protected 1x steps are inside, apply time-matched ramp
    if schedule_kind != "step" and np.all(v_arr > 1.0 + 1e-6):
        v_arr = build_time_matched_schedule(
            source_span=float(coverage),
            num_steps=len(v_arr),
            kind=schedule_kind,
            ramp_steps=ramp_steps,
        )
    return v_arr


def _evaluate_candidate_chunk_on_sim(
    env: EnvAdapter,
    saved_state: Any,
    candidate_actions: np.ndarray,
    u_knots: np.ndarray,
    intent: ChunkIntent,
    acc_weight: float = 0.05,
    reg_weight: float = 0.01,
    base_actions: Optional[np.ndarray] = None,
) -> float:
    """Evaluate a K-step candidate chunk against Task-Relevant Physical Fidelity."""
    env.restore_state(saved_state)
    K = len(candidate_actions)
    p0 = env.get_proprio()
    positions = [p0.eef_pos.copy()]

    total_cost = 0.0
    for k in range(K):
        obs, _, _, _ = env.step(candidate_actions[k])
        pk = env.get_proprio(obs)
        positions.append(pk.eef_pos.copy())

        u_target = float(u_knots[k + 1])
        ref_pos, ref_quat, _ = intent.interpolate_reference(u_target)
        pos_err = float(np.linalg.norm(ref_pos - pk.eef_pos))
        ori_err = orientation_error_rad(ref_quat, pk.eef_quat_xyzw)

        idx = min(max(int(round(u_target)), 0), intent.coverage)
        tol = float(intent.pos_tolerances_m[idx])
        w = float(intent.step_weights[idx])

        # Task-relevant fidelity: light tracking inside corridor, sharp penalty outside
        excess = max(0.0, pos_err - tol)
        total_cost += w * (0.25 * pos_err * pos_err + 10.0 * excess * excess)
        total_cost += (0.05 * w) * (ori_err * ori_err)

    # Kinematic smoothness regularization (penalizes excessive acceleration/jerk)
    smooth = compute_kinematic_smoothness(np.stack(positions, axis=0), dt=1.0 / env.control_hz)
    total_cost += acc_weight * (smooth["peak_acc"] * 0.01) ** 2

    if base_actions is not None:
        diff = candidate_actions[:, :6] - base_actions[:, :6]
        total_cost += reg_weight * float(np.mean(diff * diff))

    env.restore_state(saved_state)
    return float(total_cost)


def _solve_oracle_c_joint_chunk(
    env: EnvAdapter,
    base_actions: np.ndarray,
    u_knots: np.ndarray,
    intent: ChunkIntent,
    rng: np.random.Generator,
    num_candidates: int = 32,
    cem_iters: int = 2,
    elite_frac: float = 0.25,
) -> np.ndarray:
    """Zero-training Option-C Oracle: jointly optimize K-step chunk via CEM on sim rollback."""
    saved = env.save_state()
    K, D = base_actions.shape
    mean = base_actions[:, :6].copy().astype(np.float64)
    std = np.full((K, 6), 0.35, dtype=np.float64)
    # Tighter search std on rotation dims
    std[:, 3:6] = 0.20

    best_actions = base_actions.copy()
    best_cost = _evaluate_candidate_chunk_on_sim(
        env, saved, best_actions, u_knots, intent, base_actions=base_actions
    )

    n_elite = max(2, int(round(num_candidates * elite_frac)))
    for _ in range(cem_iters):
        cands = []
        costs = []
        for c in range(num_candidates):
            cand = base_actions.copy()
            if c == 0:
                delta_6 = mean
            else:
                noise = rng.normal(0.0, 1.0, size=(K, 6))
                delta_6 = np.clip(mean + std * noise, -env.action_limit, env.action_limit)
            cand[:, :6] = delta_6.astype(np.float32)
            cost = _evaluate_candidate_chunk_on_sim(
                env, saved, cand, u_knots, intent, base_actions=base_actions
            )
            cands.append(cand)
            costs.append(cost)
            if cost < best_cost:
                best_cost = cost
                best_actions = cand.copy()

        order = np.argsort(costs)[:n_elite]
        elites = np.stack([cands[i][:, :6] for i in order], axis=0)
        mean = np.mean(elites, axis=0)
        std = np.maximum(np.std(elites, axis=0), 0.05)

    env.restore_state(saved)
    return best_actions


def run_diagnostic_episode(
    env: EnvAdapter,
    policy: PolicyAdapter,
    *,
    instruction: str,
    experiment: str,
    condition: str,
    benchmark: str,
    policy_name: str,
    task_name: str,
    init_id: int = 0,
    seed: int = 0,
    max_steps: int = 300,
    speed: float = 3.0,
    coverage: Optional[int] = None,
    e1_mode: E1Mode = "b0_cumulative",
    schedule_kind: ScheduleKind = "step",
    ramp_steps: int = 4,
    use_gripper_window: bool = True,
    close_window: int = 7,
    open_window: int = 11,
    oracle_b_gain: float = 0.5,
    eta_gate_thresh: float = 0.20,
    oracle_c_candidates: int = 24,
    drift_truncate_thresh_m: Optional[float] = None,
    record_native_reference: bool = True,
    capture_frames: bool = False,
) -> Tuple[EpisodeSummary, List[StepRecord], List[np.ndarray]]:
    """Run one complete diagnostic episode for E0, E1-Oracle, E2, or E3-dynamic."""
    obs = env.reset(init_id=init_id)
    policy.reset(seed=seed)
    rng = np.random.default_rng(seed + 1000 * init_id)

    H = policy.chunk_horizon
    cov = int(coverage) if coverage is not None else min(H, max(1, int(speed) * (H // max(1, int(speed)))))
    if speed <= 1.0 + 1e-9 and coverage is None:
        cov = policy.native_exec_len

    gw = GripperWindowState(close_window=close_window, open_window=open_window)
    records: List[StepRecord] = []
    frames: List[np.ndarray] = []
    num_queries = 0
    chunk_idx = 0
    step_count = 0
    done = False

    prev_pos = env.get_proprio(obs).eef_pos.copy()
    last_eta = 1.0

    while step_count < max_steps and not done:
        raw_chunk = policy.predict_chunk(obs, instruction)
        num_queries += 1

        # Fixed-anchor native physical reference captured ONCE at chunk start x_{k0}
        intent: Optional[ChunkIntent] = None
        if record_native_reference or e1_mode in (
            "e1_oracle_b_raw",
            "e1_oracle_b_gated",
            "e1_oracle_c_joint",
        ) or drift_truncate_thresh_m is not None:
            intent = rollout_fixed_anchor_native_reference(
                env, raw_chunk, cov, prev_gripper_sign=gw.last_sign
            )

        v_sched = _compute_segment_schedule(
            coverage=cov,
            speed=speed,
            schedule_kind=schedule_kind,
            ramp_steps=ramp_steps,
            use_gripper_window=use_gripper_window,
            gw=gw,
            raw_chunk=raw_chunk,
            gripper_index=env.gripper_index,
        )
        u_knots = np.zeros(len(v_sched) + 1, dtype=np.float64)
        u_knots[1:] = np.cumsum(v_sched)

        comp_mode: CompressionMode = "se3_exact" if e1_mode == "e1a_se3" else "cumulative"
        base_exec = compress_chunk_by_schedule(
            raw_chunk,
            v_sched,
            compression_mode=comp_mode,
            gripper_index=env.gripper_index,
            rot_scale=env.rot_unit_rad,
        )

        # Option C Oracle: jointly reconstruct entire K-step chunk before stepping
        if e1_mode == "e1_oracle_c_joint" and intent is not None:
            planned_exec = _solve_oracle_c_joint_chunk(
                env,
                base_exec,
                u_knots,
                intent,
                rng=rng,
                num_candidates=oracle_c_candidates,
            )
        else:
            planned_exec = base_exec

        for k in range(len(planned_exec)):
            if step_count >= max_steps or done:
                break

            cmd = planned_exec[k].copy()
            proprio_before = env.get_proprio(obs)

            # Option B Oracle: pointwise closed-loop compensation against FIXED-ANCHOR X^native
            if e1_mode in ("e1_oracle_b_raw", "e1_oracle_b_gated") and intent is not None:
                u_prev = float(u_knots[k])
                ref_pos_prev, ref_quat_prev, _ = intent.interpolate_reference(u_prev)
                gain = float(oracle_b_gain)
                if e1_mode == "e1_oracle_b_gated" and last_eta < eta_gate_thresh:
                    gain = 0.0
                if gain > 0.0:
                    pos_corr = (ref_pos_prev - proprio_before.eef_pos) / env.pos_unit_m
                    ori_corr = (
                        orientation_delta_axis_angle(ref_quat_prev, proprio_before.eef_quat_xyzw)
                        / env.rot_unit_rad
                    )
                    cmd[:3] = cmd[:3] + gain * pos_corr
                    cmd[3:6] = cmd[3:6] + (0.5 * gain) * ori_corr

            # Check clipping/saturation before stepping
            sat = bool(np.any(np.abs(cmd[:6]) >= env.action_limit - 1e-4))
            cmd[:6] = np.clip(cmd[:6], -env.action_limit, env.action_limit)

            obs, _, env_done, _ = env.step(cmd)
            proprio_after = env.get_proprio(obs)
            step_count += 1

            # Empirical local responsiveness eta_k
            delta_actual = proprio_after.eef_pos - prev_pos
            eta_k = empirical_response_gain(
                delta_actual, cmd[:3], pos_unit_m=env.pos_unit_m
            )
            last_eta = eta_k
            prev_pos = proprio_after.eef_pos.copy()

            # Measure tracking error relative to fixed-anchor native reference
            e_tot = e_par = e_perp = e_ori = 0.0
            if intent is not None:
                ref_p, ref_q, ref_t = intent.interpolate_reference(float(u_knots[k + 1]))
                e_tot, e_par, e_perp = decompose_path_error(ref_p, proprio_after.eef_pos, ref_t)
                e_ori = orientation_error_rad(ref_q, proprio_after.eef_quat_xyzw)

            gw.on_step(float(cmd[env.gripper_index]), float(v_sched[k]))

            records.append(
                StepRecord(
                    step=step_count,
                    chunk_idx=chunk_idx,
                    source_u=float(u_knots[k + 1]),
                    speed_v=float(v_sched[k]),
                    action_cmd=cmd.astype(float).tolist(),
                    eef_pos=proprio_after.eef_pos.tolist(),
                    eef_quat=proprio_after.eef_quat_xyzw.tolist(),
                    gripper_opening=float(proprio_after.gripper_opening),
                    e_total_m=e_tot,
                    e_parallel_m=e_par,
                    e_perp_m=e_perp,
                    e_ori_rad=e_ori,
                    eta_gain=eta_k,
                    saturated=sat,
                    base_pos=(
                        proprio_after.base_pos.tolist()
                        if proprio_after.base_pos is not None
                        else None
                    ),
                )
            )
            if capture_frames:
                frame = env.get_render_frame(obs)
                if frame is not None:
                    frames.append(frame)

            if env.is_success() or env_done:
                done = True
                break

            # E3 dynamic truncation check: if drifted past threshold, break chunk early
            if (
                drift_truncate_thresh_m is not None
                and k < len(planned_exec) - 1
                and e_tot > drift_truncate_thresh_m
            ):
                break

        chunk_idx += 1

    success = env.is_success()
    summary = summarize_step_records(
        records,
        experiment=experiment,
        condition=condition,
        benchmark=benchmark,
        policy=policy_name,
        task_name=task_name,
        init_id=init_id,
        seed=seed,
        success=success,
        num_queries=num_queries,
        dt=1.0 / env.control_hz,
        extra={
            "speed": speed,
            "coverage": cov,
            "e1_mode": e1_mode,
            "schedule_kind": schedule_kind,
            "use_gripper_window": use_gripper_window,
            "drift_truncate_thresh_m": drift_truncate_thresh_m,
        },
    )
    return summary, records, frames


def run_e3_counterfactual_fork(
    env: EnvAdapter,
    policy: PolicyAdapter,
    *,
    instruction: str,
    init_id: int = 0,
    seed: int = 0,
    max_steps: int = 300,
    speed: float = 3.0,
    coverage: int = 9,
    drift_thresh_m: float = 0.020,
    max_forks: int = 3,
    use_gripper_window: bool = True,
    close_window: int = 7,
    open_window: int = 11,
) -> List[Dict[str, Any]]:
    """E3: Same-state counterfactual fork (Continue Remaining Chunk vs. Truncate & Requery)."""
    obs = env.reset(init_id=init_id)
    policy.reset(seed=seed)
    gw = GripperWindowState(close_window=close_window, open_window=open_window)
    fork_results: List[Dict[str, Any]] = []

    step_count = 0
    done = False
    while step_count < max_steps and not done and len(fork_results) < max_forks:
        raw_chunk = policy.predict_chunk(obs, instruction)
        intent = rollout_fixed_anchor_native_reference(
            env, raw_chunk, coverage, prev_gripper_sign=gw.last_sign
        )
        v_sched = _compute_segment_schedule(
            coverage=coverage,
            speed=speed,
            schedule_kind="step",
            ramp_steps=0,
            use_gripper_window=use_gripper_window,
            gw=gw,
            raw_chunk=raw_chunk,
            gripper_index=env.gripper_index,
        )
        u_knots = np.zeros(len(v_sched) + 1, dtype=np.float64)
        u_knots[1:] = np.cumsum(v_sched)
        exec_actions = compress_chunk_by_schedule(
            raw_chunk, v_sched, gripper_index=env.gripper_index
        )

        for k in range(len(exec_actions)):
            if step_count >= max_steps or done:
                break
            obs, _, env_done, _ = env.step(exec_actions[k])
            step_count += 1
            gw.on_step(float(exec_actions[k, env.gripper_index]), float(v_sched[k]))
            if env.is_success() or env_done:
                done = True
                break

            # Fork trigger inside a chunk when high-speed drift exceeds threshold
            if k < len(exec_actions) - 1 and len(fork_results) < max_forks:
                pk = env.get_proprio(obs)
                ref_p, _, ref_t = intent.interpolate_reference(float(u_knots[k + 1]))
                e_tot, e_par, e_perp = decompose_path_error(ref_p, pk.eef_pos, ref_t)
                if e_tot > drift_thresh_m:
                    fork_state = env.save_state()
                    # Branch A: finish remaining chunk then continue normal high-speed loop
                    succ_a, steps_a, q_a = _rollout_from_fork(
                        env,
                        policy,
                        obs,
                        instruction,
                        remaining_actions=exec_actions[k + 1 :],
                        max_remaining_steps=max_steps - step_count,
                        speed=speed,
                        coverage=coverage,
                        seed=seed + 101,
                    )
                    # Branch B: truncate immediately and re-query frozen policy
                    obs_b = env.restore_state(fork_state)
                    succ_b, steps_b, q_b = _rollout_from_fork(
                        env,
                        policy,
                        obs_b,
                        instruction,
                        remaining_actions=np.zeros((0, raw_chunk.shape[1]), dtype=np.float32),
                        max_remaining_steps=max_steps - step_count,
                        speed=speed,
                        coverage=coverage,
                        seed=seed + 101,
                    )
                    obs = env.restore_state(fork_state)
                    fork_results.append(
                        {
                            "init_id": init_id,
                            "seed": seed,
                            "fork_step": step_count,
                            "remaining_chunk_steps": int(len(exec_actions) - 1 - k),
                            "e_total_m": e_tot,
                            "e_parallel_m": e_par,
                            "e_perp_m": e_perp,
                            "continue_success": bool(succ_a),
                            "requery_success": bool(succ_b),
                            "delta_success": int(succ_b) - int(succ_a),
                            "continue_steps": int(steps_a),
                            "requery_steps": int(steps_b),
                            "continue_queries": int(q_a),
                            "requery_queries": int(q_b),
                        }
                    )
    return fork_results


def _rollout_from_fork(
    env: EnvAdapter,
    policy: PolicyAdapter,
    obs: Dict[str, Any],
    instruction: str,
    remaining_actions: np.ndarray,
    max_remaining_steps: int,
    speed: float,
    coverage: int,
    seed: int,
) -> Tuple[bool, int, int]:
    policy.reset(seed=seed)
    steps = 0
    queries = 0
    for act in remaining_actions:
        if steps >= max_remaining_steps:
            return env.is_success(), steps, queries
        obs, _, done, _ = env.step(act)
        steps += 1
        if env.is_success() or done:
            return env.is_success(), steps, queries

    while steps < max_remaining_steps:
        chunk = policy.predict_chunk(obs, instruction)
        queries += 1
        K = max(1, int(round(coverage / speed)))
        v = build_time_matched_schedule(float(coverage), K, kind="step")
        acts = compress_chunk_by_schedule(chunk, v, gripper_index=env.gripper_index)
        for act in acts:
            if steps >= max_remaining_steps:
                break
            obs, _, done, _ = env.step(act)
            steps += 1
            if env.is_success() or done:
                return env.is_success(), steps, queries
    return env.is_success(), steps, queries


def compute_action_coverage_audit(
    normal_records: Sequence[StepRecord],
    intervention_records: Sequence[StepRecord],
    knn_k: int = 5,
) -> Dict[str, float]:
    """E4: Measure whether normal rollout logs cover reconstructed intervention actions.

    Returns:
        - p99_out_of_box_rate: fraction of intervention steps where any arm action dim
          exceeds the [P01, P99] range of normal rollout actions.
        - knn_ood_rate: fraction of intervention (eef_pos, action_arm) points whose
          normalized k-NN distance to normal logs exceeds the normal internal P95 distance.
        - median_knn_ratio: median intervention k-NN distance / median normal k-NN distance.
    """
    if len(normal_records) < knn_k + 2 or len(intervention_records) == 0:
        return {"p99_out_of_box_rate": 0.0, "knn_ood_rate": 0.0, "median_knn_ratio": 1.0}

    norm_a = np.array([r.action_cmd[:6] for r in normal_records], dtype=np.float64)
    intv_a = np.array([r.action_cmd[:6] for r in intervention_records], dtype=np.float64)

    lo = np.percentile(norm_a, 1.0, axis=0)
    hi = np.percentile(norm_a, 99.0, axis=0)
    out_of_box = np.any((intv_a < lo) | (intv_a > hi), axis=1)
    p99_rate = float(np.mean(out_of_box))

    # Normalized joint (eef_pos, action_arm) feature space
    norm_x = np.hstack([np.array([r.eef_pos for r in normal_records]), norm_a])
    intv_x = np.hstack([np.array([r.eef_pos for r in intervention_records]), intv_a])
    mu = np.mean(norm_x, axis=0)
    sd = np.maximum(np.std(norm_x, axis=0), 1e-6)
    Z_norm = (norm_x - mu) / sd
    Z_intv = (intv_x - mu) / sd

    # Subsample reference pool if very large to keep CPU O(N^2) fast
    if len(Z_norm) > 2000:
        idx = np.linspace(0, len(Z_norm) - 1, 2000, dtype=int)
        Z_ref = Z_norm[idx]
    else:
        Z_ref = Z_norm

    d_norm = _knn_mean_distances(Z_ref, Z_ref, k=knn_k, exclude_self=True)
    d_intv = _knn_mean_distances(Z_intv, Z_ref, k=knn_k, exclude_self=False)
    thresh_p95 = float(np.percentile(d_norm, 95.0))
    med_norm = max(float(np.median(d_norm)), 1e-9)

    return {
        "p99_out_of_box_rate": p99_rate,
        "knn_ood_rate": float(np.mean(d_intv > thresh_p95)),
        "median_knn_ratio": float(np.median(d_intv) / med_norm),
    }


def _knn_mean_distances(
    queries: np.ndarray, ref: np.ndarray, k: int, exclude_self: bool
) -> np.ndarray:
    diff = queries[:, None, :] - ref[None, :, :]
    dists = np.linalg.norm(diff, axis=-1)
    if exclude_self:
        np.fill_diagonal(dists, np.inf)
    part = np.partition(dists, kth=min(k, ref.shape[0] - 1), axis=1)[:, :k]
    return np.mean(part, axis=1)
