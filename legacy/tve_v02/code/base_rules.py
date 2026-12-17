"""Item 7 (2026-11-02): retime bases at 3x, Executor B, each alone and with the method, through the P1 cursor interface.

  uniform (test only)  3 source steps per control step, cumulative interpolation; == rt3p0, and == p1e with the method
  fs3e  FreeSpeed† fs3p0 (freespeed.py) with the method. fs3p0 itself runs through its own condition. Rows 0, 3, 6 of the H=8
        prefix, arm scaled by the chunk factor, a query when the cursor passes the prefix; on return from a window the base
        continues from the cursor (row u, then u+3, ...) with the same factor
  da3 / da3e  SAIL aggregated actions (sail_aggregate.aggregate_delta_actions) over the 9 source rows a query consumes, without
        merging across a gripper sign change; a query when 9 source steps are consumed; da3e re-aggregates the remaining rows
        after a window
  cf1 / cf3 / cf3e  SAIL control-frequency retiming: raw rows unchanged, no interpolation, 5 rows per query as NORMAL, at CF_HZ
        (cf1: 20 Hz, unit check == normal bitwise). cf3e: the 11 actions of a window at 20 Hz. int(1/60/0.002) = 8 substeps, so a
        60 Hz step lasts 16 ms of simulated time (robosuite truncates the substep count)

Method (fs3e, da3e, cf3e): after an executed gripper switch the next 11 source steps at 1x, bypassing the base, one source step
per 50 ms control step; a switch executed inside a window restarts it, the rule of p1e."""
import numpy as np

import p1_rules
from freespeed import freespeed
from p1_rules import EPS, P1Executor, Step, gidx
from sail_aggregate import aggregate_delta_actions

BASE_ARMS = {"fs3e": "fs", "da3": "da", "da3e": "da", "cf1": "cf", "cf3": "cf", "cf3e": "cf"}
CF_HZ = {"cf1": 20.0, "cf3": 60.0, "cf3e": 60.0}
NOMINAL_HZ = 20.0
DA_ROWS = 9
# SAIL defaults (limit 1.0) give 1.51 source steps per control step on the recorded NORMAL chunks (P1N, P3E: 800 episodes, 25673
# chunks, calib_v10/da_rate.py); the limit is calibrated offline to 3.01, the direction threshold stays at its default.
DA_PARAMS = dict(delta_action_magnitude_limit=2.625, delta_action_direction_threshold=0.25)


def aggregate_rows(raw, u, params=None):
    """Groups (first row, rows, 7-vector) over rows u..DA_ROWS-1, split at gripper sign changes. The row index travels in an extra
    column so that the SAIL function is called unchanged and its group boundaries can be read back."""
    params = DA_PARAMS if params is None else params
    rows = np.asarray(raw[u:DA_ROWS], dtype=np.float64)
    sign = np.sign(rows[:, 6])
    edges = [0] + [i for i in range(1, len(rows)) if sign[i] != sign[i - 1]] + [len(rows)]
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        aug = np.concatenate((rows[a:b, :6], np.arange(a, b, dtype=np.float64)[:, None], rows[a:b, 6:]), axis=1)
        merged = aggregate_delta_actions(aug, **params)
        starts = [int(g[6]) for g in merged] + [b]
        for g, s0, s1 in zip(merged, starts[:-1], starts[1:]):
            out.append((u + s0, s1 - s0, np.concatenate((g[:6], g[7:]))))
    return out


class BaseExecutor(P1Executor):
    def __init__(self, arm, suite=None, kind=None):
        super().__init__(arm, suite)
        self.kind = kind or BASE_ARMS[arm]
        self.hz = CF_HZ.get(arm, NOMINAL_HZ)
        self.raw32 = None
        self.factor = None
        self.plan = []

    def new_chunk(self, raw):
        super().new_chunk(raw)
        self.raw32 = np.asarray(raw, dtype=np.float32)
        self.plan = []
        if self.kind == "fs":
            self.factor = freespeed(self.raw32, 3)[2]

    def _exact(self, row, u1, action, kind, speed, hz=NOMINAL_HZ):
        self.u = u1
        return Step(action=action, hold=False, gripper=float(action[6]), u0=float(row), u1=u1, speed=speed, kind=kind,
                    gidx=row, new_run=False, hz=hz)

    def _window(self, u):
        self.e_left = max(0.0, self.e_left - 1.0)
        if self.kind == "cf":
            row = int(round(u))
            return self._exact(row, u + 1.0, self.raw32[row].copy(), "window", 1.0)
        step = self._motion(u, min(u + 1.0, self.coverage), speed=1.0, kind="window")
        step.hz = NOMINAL_HZ
        return step

    def next_step(self, executed_sign):
        u = self.u
        if self.e_speed is not None and self.e_left > EPS:
            self.plan = []
            return self._window(u)
        if self.kind == "uniform":
            step = self._motion(u, min(u + self.base, self.coverage), speed=self.base)
            step.hz = NOMINAL_HZ
            return step
        if self.kind == "fs":
            row = int(round(u))
            action = self.raw32[row].copy()
            action[:6] *= self.factor
            return self._exact(row, u + 3.0, action, "fs", 3.0)
        if self.kind == "da":
            if not self.plan:
                self.plan = aggregate_rows(self.raw32, int(round(u)))
            row, n, g = self.plan.pop(0)
            return self._exact(row, float(row + n), g.astype(np.float32), "aggregate", float(n))
        row = int(round(u))
        return self._exact(row, u + 1.0, self.raw32[row].copy(), "raw", 1.0, self.hz)

    def after_step(self, step, switched, new_sign):
        if switched and self.e_speed is not None:
            if self.e_left > EPS:
                self.events.append(dict(kind="window_restart", chunk=self.chunk, left=self.e_left))
            self.e_left = float(self.e_window)
        return 0


def executor(arm, suite):
    return BaseExecutor(arm, suite) if arm in BASE_ARMS else p1_rules.P1Executor(arm, suite)
