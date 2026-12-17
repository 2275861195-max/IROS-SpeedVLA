"""Opt-in LIBERO translational preview controller, no simulator look-ahead."""
import numpy as np
from .predictive_response import SecondOrderResponse, solve_preview


class PredictiveController:
    def __init__(self, horizon=4, position_unit=.05, limit=4.):
        if horizon < 1 or position_unit <= 0 or limit <= 0:
            raise ValueError("invalid preview configuration")
        self.horizon, self.unit, self.limit = horizon, position_unit, limit
        self.model = SecondOrderResponse()
        self.previous = np.zeros(3)
        self.last = {}
        self.counts = {"optimized": 0, "fallback": 0, "protected": 0}

    def plan(self, rt, u0, u1, nominal):
        """Called before cast; use only current chunk, never query policy.

        Preview stops at first predicted executed gripper transition; the
        protected step itself is not modified. Only 7D delta LIBERO is allowed.
        """
        if rt.action_mode != "delta" or rt.D != 7 or rt.gcol != 6 or rt.tve is not None:
            raise ValueError("predictive candidate supports 7D delta with TVE off")
        out = nominal.copy()
        self.last_nominal = nominal.copy()
        if u1-u0 <= 1.+1e-9:
            self.counts["protected"] += 1
            self.last = {"reason": "native_stride"}
            return out
        if self.model.theta is None:
            self.counts["fallback"] += 1
            self.last = {"reason": "unidentified"}
            return out
        seq = [out[:3].copy()]
        cursor = u1
        sign = rt.last_sign
        for _ in range(1, self.horizon):
            if np.sign(rt.raw[rt.row(cursor), 6]) != sign or cursor >= rt.U-1e-9:
                break
            end = min(cursor+rt.s, rt.U)
            if end-cursor <= 1.+1e-9:
                break
            seq.append((rt._pos(end)-rt._pos(cursor))[:3])
            cursor = end
        n = np.stack(seq)
        z, info = solve_preview(n, n, self.model.theta, self.model.history,
                                self.previous, limit=self.limit)
        self.last = dict(info, horizon=len(n))
        if info["converged"]:
            out[:3] = z[0]
            self.counts["optimized"] += 1
        else:
            self.counts["fallback"] += 1
        return out

    def observe(self, sent, before, after):
        """Update once, AFTER env.step; controller input clips at +/-limit."""
        raw = np.asarray(sent, dtype=float)[:3]
        applied = np.clip(raw, -self.limit, self.limit)
        y = (np.asarray(after, dtype=float)-np.asarray(before, dtype=float))/self.unit
        # Saturated samples do not establish a trustworthy free-motion fit.
        eligible = bool(np.isfinite(y).all() and np.all(np.abs(raw) < self.limit-1e-6))
        self.previous = applied.copy()
        if not np.isfinite(y).all():
            self.model.reset()
            return False
        return self.model.observe(applied, y, eligible=eligible)
