"""CPU unit tests for Stage-1 zero-training diagnostics (E0, E1-Oracle B/C, E2, E3, E4)."""

from __future__ import annotations

import copy
import json
import pathlib
import tempfile
import unittest

import numpy as np

from speedvla_diag.adapters.base import EnvAdapter, PolicyAdapter, RobotProprioState
from speedvla_diag.geometry import (
    axis_angle_to_rotmat,
    compose_axis_angle_deltas,
    decompose_path_error,
    rotmat_to_axis_angle,
)
from speedvla_diag.interventions import (
    compute_action_coverage_audit,
    run_diagnostic_episode,
    run_e3_counterfactual_fork,
)
from speedvla_diag.schedules import (
    build_time_matched_schedule,
    compress_chunk_by_schedule,
    compute_kinematic_smoothness,
)


class DampedLagToyEnv(EnvAdapter):
    """Realistic damped-lag + velocity-saturation toy env with exact save/restore."""

    control_hz = 20.0
    action_dim = 7
    gripper_index = 6
    pos_unit_m = 0.05
    rot_unit_rad = 0.5
    action_limit = 4.0

    def __init__(self, target_pos: np.ndarray, lag_alpha: float = 0.35, max_step_m: float = 0.045) -> None:
        self.target_pos = np.asarray(target_pos, dtype=np.float64)
        self.lag_alpha = float(lag_alpha)
        self.max_step_m = float(max_step_m)
        self.pos = np.zeros(3, dtype=np.float64)
        self.vel = np.zeros(3, dtype=np.float64)
        self.quat = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
        self.gripper = 0.08
        self.step_idx = 0

    def reset(self, init_id: int = 0):
        self.pos = np.array([0.0, 0.01 * (init_id % 3), 0.0], dtype=np.float64)
        self.vel = np.zeros(3, dtype=np.float64)
        self.quat = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
        self.gripper = 0.08
        self.step_idx = 0
        return {"eef_pos": self.pos.copy()}

    def step(self, action: np.ndarray):
        act = np.asarray(action, dtype=np.float64)
        cmd_m = np.clip(act[:3], -self.action_limit, self.action_limit) * self.pos_unit_m
        # Damped low-pass response with physical step saturation
        desired_step = self.lag_alpha * cmd_m + 0.25 * self.vel
        norm = float(np.linalg.norm(desired_step))
        if norm > self.max_step_m:
            desired_step = desired_step * (self.max_step_m / norm)
        self.vel = desired_step
        self.pos = self.pos + desired_step
        # Gripper responds at fixed slow rate (10 steps to close/open)
        target_g = 0.0 if act[6] >= 0.0 else 0.08
        self.gripper += np.clip(target_g - self.gripper, -0.008, 0.008)
        self.step_idx += 1
        done = self.is_success()
        return {"eef_pos": self.pos.copy()}, float(done), done, {}

    def get_proprio(self, obs=None) -> RobotProprioState:
        return RobotProprioState(
            eef_pos=self.pos.copy(),
            eef_quat_xyzw=self.quat.copy(),
            gripper_opening=float(self.gripper),
        )

    def is_success(self) -> bool:
        return bool(np.linalg.norm(self.pos - self.target_pos) < 0.025 and self.gripper < 0.02)

    def save_state(self):
        return copy.deepcopy((self.pos, self.vel, self.quat, self.gripper, self.step_idx))

    def restore_state(self, state):
        self.pos, self.vel, self.quat, self.gripper, self.step_idx = copy.deepcopy(state)
        return {"eef_pos": self.pos.copy()}


class LinearGoalToyPolicy(PolicyAdapter):
    """Deterministic frozen policy guiding arm toward target then closing gripper."""

    chunk_horizon = 10
    native_exec_len = 5
    action_dim = 7

    def __init__(self, target_pos: np.ndarray) -> None:
        self.target_pos = np.asarray(target_pos, dtype=np.float64)

    def reset(self, seed: int = 0) -> None:
        self._seed = seed

    def predict_chunk(self, obs, instruction: str) -> np.ndarray:
        pos = np.asarray(obs["eef_pos"], dtype=np.float64)
        chunk = np.zeros((10, 7), dtype=np.float32)
        cur = pos.copy()
        for i in range(10):
            diff = self.target_pos - cur
            dist = float(np.linalg.norm(diff))
            if dist > 0.015:
                step_m = diff / max(dist, 1e-8) * min(dist, 0.015)
                chunk[i, :3] = (step_m / 0.05).astype(np.float32)
                chunk[i, 6] = -1.0
                cur = cur + step_m * 0.5
            else:
                chunk[i, 6] = 1.0
        return chunk


class TestStage1Diagnostics(unittest.TestCase):
    def test_so3_composition_roundtrip_and_noncommutativity(self):
        v = np.array([0.3, -0.2, 0.4])
        R = axis_angle_to_rotmat(v)
        v_back = rotmat_to_axis_angle(R)
        np.testing.assert_allclose(v, v_back, atol=1e-6)

        # Orthogonal 90-deg rotations: SO(3) composition differs significantly from sum
        d = np.array([[np.pi / 2.0 / 0.5, 0.0, 0.0], [0.0, np.pi / 2.0 / 0.5, 0.0]])
        exact = compose_axis_angle_deltas(d, rot_scale=0.5)
        naive = np.sum(d, axis=0)
        self.assertGreater(float(np.linalg.norm(exact - naive)), 0.5)

    def test_time_matched_schedule_invariants(self):
        for kind in ("step", "trapezoid", "scurve"):
            v = build_time_matched_schedule(9.0, 6, kind=kind, ramp_steps=2)
            self.assertEqual(len(v), 6)
            self.assertAlmostEqual(float(np.sum(v)), 9.0, places=9)
            self.assertTrue(np.all(v > 0.0))

        # Edge velocities of scurve/trapezoid must be smaller than step
        v_step = build_time_matched_schedule(9.0, 6, kind="step", ramp_steps=2)
        v_sc = build_time_matched_schedule(9.0, 6, kind="scurve", ramp_steps=2)
        self.assertLess(v_sc[0], v_step[0])
        self.assertLess(v_sc[-1], v_step[-1])
        self.assertGreater(v_sc[2], v_step[2])

    def test_error_decomposition(self):
        tot, par, perp = decompose_path_error(
            np.array([1.0, 0.0, 0.0]),
            np.array([0.8, 0.1, 0.0]),
            np.array([1.0, 0.0, 0.0]),
        )
        self.assertAlmostEqual(par, 0.2, places=6)
        self.assertAlmostEqual(perp, 0.1, places=6)
        self.assertAlmostEqual(tot, np.hypot(0.2, 0.1), places=6)

    def test_end_to_end_e0_e1_e2_e3_e4_and_summary(self):
        target = np.array([0.22, 0.08, 0.05])
        env = DampedLagToyEnv(target_pos=target, lag_alpha=0.35, max_step_m=0.012)
        pol = LinearGoalToyPolicy(target_pos=target)

        # E1 modes including Oracle-B (gated) and Oracle-C (joint K-step)
        summaries = []
        norm_recs = []
        intv_recs = []
        for mode in ("b0_cumulative", "e1a_se3", "e1_oracle_b_gated", "e1_oracle_c_joint"):
            s, recs, _ = run_diagnostic_episode(
                env,
                pol,
                instruction="reach and grasp",
                experiment="e1",
                condition=mode,
                benchmark="toy",
                policy_name="linear",
                task_name="toy_reach",
                init_id=0,
                seed=0,
                max_steps=80,
                speed=3.0,
                coverage=9,
                e1_mode=mode,  # type: ignore[arg-type]
                oracle_c_candidates=10,
                use_gripper_window=True,
            )
            summaries.append(s)
            self.assertGreater(s.num_steps, 0)
            if mode == "b0_cumulative":
                norm_recs = recs
            elif mode == "e1_oracle_c_joint":
                intv_recs = recs

        # Oracle-C should achieve lower P95 tracking error than raw b0_cumulative on damped lag
        s_b0 = summaries[0]
        s_c = summaries[-1]
        self.assertLessEqual(s_c.pos_err_p95_m, s_b0.pos_err_p95_m + 1e-3)

        # E2 time-matched schedules
        for skind in ("step", "trapezoid", "scurve"):
            s_e2, _, _ = run_diagnostic_episode(
                env,
                pol,
                instruction="reach and grasp",
                experiment="e2",
                condition=skind,
                benchmark="toy",
                policy_name="linear",
                task_name="toy_reach",
                speed=3.0,
                coverage=9,
                schedule_kind=skind,  # type: ignore[arg-type]
                ramp_steps=2,
                max_steps=80,
            )
            self.assertGreater(s_e2.num_steps, 0)

        # E3 counterfactual fork
        forks = run_e3_counterfactual_fork(
            env,
            pol,
            instruction="reach and grasp",
            init_id=0,
            seed=0,
            max_steps=80,
            speed=3.0,
            coverage=9,
            drift_thresh_m=0.005,
            max_forks=2,
        )
        self.assertGreaterEqual(len(forks), 1)

        # E4 coverage audit
        cov = compute_action_coverage_audit(norm_recs, intv_recs, knn_k=3)
        self.assertIn("p99_out_of_box_rate", cov)
        self.assertIn("knn_ood_rate", cov)

        # Verify summarizer script works end-to-end
        from scripts.summarize_results import summarize_episodes, summarize_forks
        from speedvla_diag.telemetry import summary_to_dict

        ep_rows = [summary_to_dict(s) for s in summaries]
        ep_tbl = summarize_episodes(ep_rows)
        self.assertEqual(len(ep_tbl), 4)
        fork_tbl = summarize_forks(forks)
        self.assertEqual(len(fork_tbl), 1)


if __name__ == "__main__":
    unittest.main()
