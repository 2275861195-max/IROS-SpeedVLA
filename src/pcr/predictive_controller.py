"""Opt-in LIBERO predictive response-aware controller (causal, no look-ahead).

Key invariants:
1. Strict chunk-entry native reference: at each new chunk query, the virtual
   native-pace (1x) rollout is anchored to the exact same measured initial
   physical state (last_y, last_c) as the real robot, then rolled causally
   through the current chunk's raw source actions without mid-chunk re-anchoring.
2. Separate regime telemetry & opt-in gating: saturation, suspected contact,
   residual spikes, and dynamics shifts are logged independently. Empirical
   residual attenuation (enable_gate) is opt-in so it can be ablated cleanly.
3. Decoupled SO(3) rotation: translation and rotation maintain independent
   ARX(1,2) models, units (0.05 m vs 0.5 rad), and priors (rot_prior_theta
   defaults to None and never copies translation parameters).
"""
import numpy as np
from .predictive_response import (
    SecondOrderResponse,
    osc_arx12_prior,
    quat_rel_rotvec,
    roll_native_step,
    solve_preview,
)


class PredictiveController:
    def __init__(self, horizon=4, position_unit=0.05, rotation_unit=0.5, limit=4.0,
                 prior_theta="libero_default", rot_prior_theta=None,
                 enable_rotation=False, rot_frame="world", enable_gate=False,
                 max_jump=None, trust=None, reg_rel=0.015, smooth_rel=0.02,
                 online_adapt=True):
        if horizon < 1 or position_unit <= 0 or rotation_unit <= 0 or limit <= 0:
            raise ValueError("invalid preview configuration")
        if rot_frame not in ("world", "body"):
            raise ValueError(f"invalid rot_frame: {rot_frame!r}")
        self.horizon = int(horizon)
        self.unit = float(position_unit)
        self.rot_unit = float(rotation_unit)
        self.limit = float(limit)
        self.enable_rotation = bool(enable_rotation)
        self.rot_frame = rot_frame
        self.enable_gate = bool(enable_gate)
        self.max_jump = None if max_jump is None else float(max_jump)
        self.trust = None if trust is None else float(trust)
        self.reg_rel = float(reg_rel)
        self.smooth_rel = float(smooth_rel)
        self.online_adapt = bool(online_adapt)

        if isinstance(prior_theta, str):
            if prior_theta != "libero_default":
                raise ValueError(f"unknown prior_theta preset: {prior_theta!r}")
            pt = osc_arx12_prior(kp=150.0, dt=0.05)
        else:
            pt = prior_theta

        if isinstance(rot_prior_theta, str):
            if rot_prior_theta != "libero_default":
                raise ValueError(f"unknown rot_prior_theta preset: {rot_prior_theta!r}")
            rpt = osc_arx12_prior(kp=150.0, dt=0.05)
        else:
            rpt = rot_prior_theta

        self.model = SecondOrderResponse(prior_theta=pt)
        self.rot_model = SecondOrderResponse(prior_theta=rpt)
        self.previous = np.zeros(3, dtype=np.float64)
        self.previous_rot = np.zeros(3, dtype=np.float64)
        self._pos_ref_y = np.zeros(3, dtype=np.float64)
        self._pos_ref_c = np.zeros(3, dtype=np.float64)
        self._rot_ref_y = np.zeros(3, dtype=np.float64)
        self._rot_ref_c = np.zeros(3, dtype=np.float64)
        self._last_chunk = -1
        self._last_in_window = False
        self._rot_observed = False
        self.last = {}
        self.last_nominal = np.zeros(7, dtype=np.float64)
        self.counts = {"optimized": 0, "fallback": 0, "protected": 0}

    def _horizon_intervals(self, rt, u0, u1):
        intervals = [(float(u0), float(u1))]
        cursor = float(u1)
        sign = rt.last_sign
        for _ in range(1, self.horizon):
            if np.sign(rt.raw[rt.row(cursor), 6]) != sign or cursor >= rt.U - 1e-9:
                break
            end = min(cursor + rt.s, rt.U)
            if end - cursor <= 1.0 + 1e-9:
                break
            intervals.append((cursor, float(end)))
            cursor = float(end)
        return intervals

    def _solve_channel(self, model, cum_fn, intervals, ref_y, ref_c, prev_cmd):
        theta = model.theta
        if theta is None:
            return None, {"converged": False, "reason": "unidentified"}, ref_y, ref_c

        ref_list = []
        base_list = []
        yr, cr = ref_y.copy(), ref_c.copy()
        next_yr, next_cr = ref_y.copy(), ref_c.copy()
        for idx, (ia, ib) in enumerate(intervals):
            disp, yr, cr = roll_native_step(theta, yr, cr, cum_fn, ia, ib)
            if idx == 0:
                next_yr, next_cr = yr.copy(), cr.copy()
            ref_list.append(disp)
            base_list.append(cum_fn(ib) - cum_fn(ia))

        ref_arr = np.stack(ref_list, axis=0)
        base_arr = np.stack(base_list, axis=0)
        raw_gate = float(model.gate)
        eff_gate = raw_gate if self.enable_gate else 1.0

        z, info = solve_preview(
            ref_arr,
            base_arr,
            theta,
            model.last_y,
            model.last_c,
            prev_cmd,
            limit=self.limit,
            trust=self.trust,
            max_jump=self.max_jump,
            reg_rel=self.reg_rel,
            smooth_rel=self.smooth_rel,
        )
        info = dict(info, gate=raw_gate, effective_gate=eff_gate, horizon=len(intervals))
        if not info.get("converged", False):
            return None, info, next_yr, next_cr
        base0 = np.clip(base_arr[0], -self.limit, self.limit)
        cmd0 = base0 + eff_gate * (z[0] - base0)
        return cmd0, info, next_yr, next_cr

    def plan(self, rt, u0, u1, nominal):
        """Called before float32 cast; uses only current chunk, never queries policy.

        Preview stops at first predicted executed gripper transition; protected
        steps and gripper column are never modified. Supports 7D delta LIBERO.
        """
        if rt.action_mode != "delta" or rt.D != 7 or rt.gcol != 6:
            raise ValueError("predictive candidate supports 7D delta only")
        out = nominal.copy()
        self.last_nominal = nominal.copy()

        # Anchor the virtual native-pace reference to the identical measured
        # physical state at episode start and when exiting a 1x protection window
        # (where real velocity matches native pace). Across consecutive accelerated
        # chunks, preserve the native-pace virtual velocity so the QP cancels
        # excess high-speed coasting momentum rather than accumulating drift.
        if self._last_chunk == -1 or self._last_in_window:
            self._pos_ref_y = self.model.last_y.copy()
            self._pos_ref_c = self.model.last_c.copy()
            self._rot_ref_y = self.rot_model.last_y.copy()
            self._rot_ref_c = self.rot_model.last_c.copy()
        self._last_chunk = rt.chunks

        cum_pos = lambda u: rt._pos(u)[:3]
        cum_rot = lambda u: rt._pos(u)[3:6]

        if u1 - u0 <= 1.0 + 1e-9:
            self._last_in_window = True
            if self.model.theta is not None:
                _, self._pos_ref_y, self._pos_ref_c = roll_native_step(
                    self.model.theta, self._pos_ref_y, self._pos_ref_c, cum_pos, u0, u1
                )
            if self.rot_model.theta is not None:
                _, self._rot_ref_y, self._rot_ref_c = roll_native_step(
                    self.rot_model.theta, self._rot_ref_y, self._rot_ref_c, cum_rot, u0, u1
                )
            self.counts["protected"] += 1
            self.last = {"reason": "native_stride", "gate": float(self.model.gate)}
            return out

        self._last_in_window = False
        if self.model.theta is None:
            self.counts["fallback"] += 1
            self.last = {"reason": "unidentified", "gate": float(self.model.gate)}
            return out

        intervals = self._horizon_intervals(rt, u0, u1)
        pos_cmd, pos_info, next_pyr, next_pcr = self._solve_channel(
            self.model, cum_pos, intervals, self._pos_ref_y, self._pos_ref_c, self.previous
        )
        self._pos_ref_y, self._pos_ref_c = next_pyr, next_pcr

        rot_active = self.enable_rotation and self.rot_model.theta is not None and (
            self._rot_observed or self.rot_model.prior_theta is not None
        )
        rot_info = None
        if rot_active:
            rot_cmd, rot_info, next_ryr, next_rcr = self._solve_channel(
                self.rot_model, cum_rot, intervals, self._rot_ref_y, self._rot_ref_c, self.previous_rot
            )
            self._rot_ref_y, self._rot_ref_c = next_ryr, next_rcr
            if rot_cmd is not None:
                out[3:6] = rot_cmd

        self.last = dict(pos_info, rot_active=bool(rot_active and rot_info and rot_info.get("converged", False)))
        if rot_info is not None:
            self.last["rot_gate"] = rot_info.get("gate")
        if pos_cmd is not None:
            out[:3] = pos_cmd
            self.counts["optimized"] += 1
        else:
            self.counts["fallback"] += 1
        return out

    def observe(self, sent, before, after, quat_before=None, quat_after=None, in_window=None):
        """Update once AFTER env.step; controller input clips at +/-limit.

        Always observes SO(3) rotation when quaternions are provided (passively
        logging/identifying rotational dynamics even when enable_rotation=False).
        """
        raw = np.asarray(sent, dtype=np.float64)
        raw_pos = raw[:3]
        applied_pos = np.clip(raw_pos, -self.limit, self.limit)
        y_pos = (np.asarray(after, dtype=np.float64) - np.asarray(before, dtype=np.float64)) / self.unit
        win = self._last_in_window if in_window is None else bool(in_window)

        self.previous = applied_pos.copy()
        if not np.isfinite(y_pos).all():
            self.model.reset()
            return False

        sat_pos = bool(np.any(np.abs(raw_pos) >= self.limit - 1e-6))
        eligible_pos = bool(self.online_adapt and (not sat_pos) and (not win))
        ok_pos = self.model.observe(
            applied_pos,
            y_pos,
            eligible=eligible_pos,
            saturated=sat_pos,
            in_window=win,
            update_gate=(not win),
        )

        if quat_before is not None and quat_after is not None and raw.shape[0] >= 6:
            self._rot_observed = True
            raw_rot = raw[3:6]
            applied_rot = np.clip(raw_rot, -self.limit, self.limit)
            y_rot = quat_rel_rotvec(quat_before, quat_after, frame=self.rot_frame) / self.rot_unit
            self.previous_rot = applied_rot.copy()
            if np.isfinite(y_rot).all():
                sat_rot = bool(np.any(np.abs(raw_rot) >= self.limit - 1e-6))
                eligible_rot = bool(self.online_adapt and (not sat_rot) and (not win))
                self.rot_model.observe(
                    applied_rot,
                    y_rot,
                    eligible=eligible_rot,
                    saturated=sat_rot,
                    in_window=win,
                    update_gate=(not win),
                )
        return ok_pos
