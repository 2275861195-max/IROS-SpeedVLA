"""P1 (event time allocation, 2026-10-29) cursor executor: one control step at a time at 3x, Executor B.

Arms (all switches unless stated; holds are goal-mode holds, plan paused, no query):
  p1r0  uniform 3x through this executor (unit check: == rt3p0 bitwise)
  p1a   W(7, goal) after every executed switch (unit check: == g3h7 bitwise)
  p1b   CLOSE lead 0.05 s: CLOSE is issued once J - u_{k+1} <= round(0.05/0.05 * v_k) = 3 source steps, J a CLOSE row
        inside the executed rows (< 9) of the current chunk; W(7, goal) starts after the step whose cursor passes J
        (where the switch would have executed); OPEN and non-advanced CLOSEs: W(7, goal) after the executed switch
  p1c   linear slowdown over 6 source steps before the next visible switch (any type), speed linear in source
        position from 3 to 1, limited to the visible range; W(6, goal) after the executed switch; then 3x at once
  p1s   stop-then-switch: the step that would execute a switch is split at the switch row J (arm to knot J, gripper
        unchanged), W(2, goal) settle with the old gripper value, then W(h_S=4, goal) with the new gripper value,
        then the rest of the row; OPEN and CLOSE alike
  p1e   slow window 11: after every executed switch the next 11 source steps at 1x (crossing chunk boundaries;
        a later switch restarts the window), then 3x at once
  p1e4  (2026-10-30) p1e at a 4x base: uniform 4x, coverage 8 source steps per chunk (as u4p0: 2 rows x 4), the
        same 1x window of 11 source steps after every executed switch
  e2p0 / e2p5 / e3p0 / e4p0  (2026-10-30, final method: 1x for 11 source steps after every executed switch) at a
        2x / 2.5x / 3x / 4x base; coverage per query as the uniform arm of that rate (rt2p0 2x5 rows = 10, u2p5 2.5x4 = 10,
        rt3p0 3x3 = 9, u4p0 4x2 = 8). e3p0 == p1e and e4p0 == p1e4 step for step (other names for the WAM collector).
  P6 ablations (2026-10-30, 3x base, window 1x unless stated):
  eclose / eopen  window of 11 source steps only after an executed CLOSE / OPEN (the other type changes nothing)
  ew6 / ew8 / ew16  window of 6 / 8 / 16 source steps after every executed switch
  epre  pre-switch trigger: 1x from W_PRE source steps before the next visible switch row of the current chunk (rows
        0-9, any type) until the step that executes it; the 3x step that would cross the slow start lands on it;
        3x again right after the switch. W_PRE = 9 = slow from the first visible row: on realized 3x switches the budget
        saturates at W_PRE >= 8 (3.6 extra steps per switch vs 7.0 for the 11-step window; P6_BUDGETS.json)
  eprepost  epre before every switch and the 11-step 1x window after it (pre- and post-switch trigger)
  epre2p0 / epre4p0  (2026-11-02) epre at a 2x / 4x base, same rule and W_PRE; coverage as e2p0 / e4p0
  fs3e / da3 / da3e / cf1 / cf3 / cf3e  (2026-11-02) retime bases, executed by base_rules.BaseExecutor
  code_v13 (2026-11-26, window-length scan and low-rate PNW; table entries only, every code_v11 arm unchanged):
  ew4 / ew14 / ew22  3x base, window of 4 / 14 / 22 source steps after every executed switch (as ew6 / ew8 / ew16)
  e2w6 / e2w16  2x base (coverage 10, as e2p0 / rt2p0), window 6 / 16
  e4w6 / e4w16  4x base (coverage 8, as p1e4 / u4p0), window 6 / 16
  e1p25 / e1p5 / e1p75  1.25x / 1.5x / 1.75x base, window 11 (the p1e rule); coverage as u1p25 / u1p5 / u1p75
        (8 rows x 1.25 = 10, 6 x 1.5 = 9, 5 x 1.75 = 8.75)
  code_v14 (2026-11-27, PTS gripper synchronization, arXiv 2611.01390v1 Section 4.2 R3, Algorithm 1 line 6, App. B.1; only
        this rule; not the PTS path layer R1 (rolling continuation, one-step decoding), the rate limit R4 or asynchronous
        execution; increments are the existing cumulative interpolation, i.e. PTS R2 summation):
  pts2p0 / pts3p0 / pts4p0  2x / 3x / 4x base, coverage as e2p0 / p1e / p1e4. After every executed gripper flip
        (CLOSE and OPEN; the flip step t0 itself at the base rate) the arm runs at 1x (one source row per control
        step) at steps t with 1 <= t - t0 <= 12 while t - t0 <= 2 or the faster finger's speed exceeds 0.02 m/s
        (max |qvel| of the two finger slide joints, MuJoCo velocities, read at the start of step t, i.e. after step
        t - 1; set by the evaluator in finger_speed); the first step t >= t0 + 3 with speed <= 0.02 m/s ends the window
        (latched: no re-entry before the next flip); a flip inside the window restarts it (t0 = the latest flip).
        Gripper command: right endpoint row of the step, as every other arm (PTS: "the gripper takes the command at the
        end of the consumed interval").
Query rule: a new chunk is queried when the source cursor reaches the 3x coverage (9 source steps); the last step of
a chunk is clamped to 9. Arm increments: cumulative linear interpolation of the raw chunk (runtime_retime contract);
gripper: raw row ceil(u_{k+1}) - 1 (right endpoint), except the CLOSE-lead override of p1b."""
from pcr_value import ValueModel, eligible
import math
import os

import numpy as np

BASE, COVERAGE, FLOOR = 3.0, 9.0, 1.0
SLOW_SRC, H_C = 6, 6
LEAD_SECONDS, DT = 0.05, 0.05
SETTLE, H_S = 2, 4
E_WINDOW = 11
HOLD_A = 7
ACCEL = 2.0 / 3.0           # largest per-step speed increase when returning to 3x from a slowed state (p1c only)
# Slow-window variants (2026-10-29 follow-up): (slow speed, window in source steps).
E_ARMS = {"p1e": (1.0, 11), "p1e15": (1.5, 25), "p1e2": (2.0, 54), "p1e4": (1.0, 11),
          "e2p0": (1.0, 11), "e2p5": (1.0, 11), "e3p0": (1.0, 11), "e4p0": (1.0, 11),
          "eclose": (1.0, 11), "eopen": (1.0, 11), "ew6": (1.0, 6), "ew8": (1.0, 8), "ew16": (1.0, 16), "eprepost": (1.0, 11),
          "fs3e": (1.0, 11), "da3e": (1.0, 11), "cf3e": (1.0, 11),
          # code_v13
          "ew4": (1.0, 4), "ew14": (1.0, 14), "ew22": (1.0, 22), "e2w6": (1.0, 6), "e2w16": (1.0, 16),
          "e4w6": (1.0, 6), "e4w16": (1.0, 16), "e1p25": (1.0, 11), "e1p5": (1.0, 11), "e1p75": (1.0, 11)}   # windows calibrated to ~7 extra steps per switch on realized 3x switches (p1e, p1e15, p1e2)
E_TYPE = {"eclose": 1.0, "eopen": -1.0}   # window only after an executed switch to this gripper sign
W_PRE = 9
PRE_ARMS = ("epre", "eprepost", "epre2p0", "epre4p0")
# p1es: 1x window per suite from NORMAL tau_grip medians (object 0.35 s, goal 0.55 s, spatial 0.65 s; long: goal value)
E_SUITE_WINDOW = {"libero_object": 7, "libero_goal": 11, "libero_spatial": 13, "libero_10": 11}
MATCHED_ARMS = ("matchpre", "matchhold", "matchmove")
P1_ARMS = MATCHED_ARMS + ("p1r0", "p1a", "p1b", "p1c", "p1s", "p1e", "p1e15", "p1e2", "p1es", "p1e4", "e2p0", "e2p5", "e3p0", "e4p0",
           "eclose", "eopen", "ew6", "ew8", "ew16", "epre", "eprepost", "epre2p0", "epre4p0",
           "fs3e", "da3", "da3e", "cf1", "cf3", "cf3e",
           "ew4", "ew14", "ew22", "e2w6", "e2w16", "e4w6", "e4w16", "e1p25", "e1p5", "e1p75")
RATE = {"p1e4": (4.0, 8.0), "e2p0": (2.0, 10.0), "e2p5": (2.5, 10.0), "e3p0": (3.0, 9.0), "e4p0": (4.0, 8.0),
        "epre2p0": (2.0, 10.0), "epre4p0": (4.0, 8.0), "fs3e": (3.0, 8.0), "da3": (3.0, 9.0), "da3e": (3.0, 9.0),
        "cf1": (1.0, 5.0), "cf3": (1.0, 5.0), "cf3e": (1.0, 5.0),
        "e2w6": (2.0, 10.0), "e2w16": (2.0, 10.0), "e4w6": (4.0, 8.0), "e4w16": (4.0, 8.0),
        "e1p25": (1.25, 10.0), "e1p5": (1.5, 9.0), "e1p75": (1.75, 8.75)}  # arm -> (base rate, coverage in source steps); all other arms BASE, COVERAGE
PTS_ARMS = ("pts2p0", "pts3p0", "pts4p0")
PTS_MIN, PTS_MAX, PTS_VEL = 2, 12, 0.02     # PTS App. B.1
P1_ARMS = P1_ARMS + PTS_ARMS
RATE.update({"pts2p0": (2.0, 10.0), "pts3p0": (3.0, 9.0), "pts4p0": (4.0, 8.0)})
# Additional window-grid parameters; execution logic is shared with existing W arms.
GRID_ARMS = {f"e{rate}w{window}": (rate, window)
             for rate in (2, 4) for window in (4, 8, 14, 22)}
E_ARMS.update({arm: (1.0, window) for arm, (_, window) in GRID_ARMS.items()})
RATE.update({arm: (float(rate), 10.0 if rate == 2 else 8.0)
             for arm, (rate, _) in GRID_ARMS.items()})
P1_ARMS += tuple(GRID_ARMS)

# Matched 15-control-interval post-switch schedules, all covering 11 source rows.
TIME_SCALED_ARMS = {"e3slow": (0.75, 11), "e3hold4": (1.0, 11), "e3fasthold7": (1.5, 11)}
E_ARMS.update(TIME_SCALED_ARMS)
P1_ARMS += tuple(TIME_SCALED_ARMS)
WINDOW_HOLD_STEPS = {"e3hold4": 4, "e3fasthold7": 7}
EPS = 1e-9


def gidx(u_next):
    return min(max(int(np.floor(np.nextafter(u_next, -math.inf))), 0), 9)


def sign(x):
    return 1.0 if x > 0 else -1.0


class Step:
    __slots__ = ("action", "hold", "gripper", "u0", "u1", "speed", "kind", "gidx", "new_run", "hz")

    def __init__(self, **kw):
        for k in self.__slots__:
            setattr(self, k, kw.get(k))


class P1Executor:
    def __init__(self, arm, suite=None):
        if arm not in P1_ARMS:
            raise ValueError(arm)
        self.arm = arm
        self.base, self.coverage = RATE.get(arm, (BASE, COVERAGE))
        self.e_speed, self.e_window = ((1.0, E_SUITE_WINDOW[suite]) if arm == "p1es" else E_ARMS.get(arm, (None, None)))
        self.matched_schedule = []
        self.local_offset = int(os.environ.get("PCR_OFFSET", "-1"))
        model_path = os.environ.get("PCR_MODEL")
        self.value_model = ValueModel.load(model_path) if model_path else None
        if self.value_model and self.local_offset >= 0:
            raise ValueError("model and forced intervention are mutually exclusive")
        self.history = []
        self.first_window = False
        self.seen_close = False
        self.raw = None
        self.cum = None
        self.u = 0.0
        self.chunk = -1
        self.v_prev = self.base
        self.holds = []              # pending hold steps: gripper values in order (None = last executed value)
        self.hold_run_open = False
        self.remainder = None        # p1s: (u_target) rest of the split row after the holds
        self.ramp = None             # p1c: (chunk, J, u_s, v0)
        self.lead = None             # p1b: (chunk, J) CLOSE issued early, hold not yet anchored
        self.e_left = 0.0            # p1e: source steps left at 1x
        self.e_hold_pending = 0      # extra target-hold intervals after matched-time windows
        self.pre = None              # epre: (chunk, J) of the switch being approached
        self.events = []             # telemetry: leads, splits, ramps, windows
        self.pts_k = None            # PTS: control steps since the latest flip (None: no window open)
        self.finger_speed = None     # PTS: max |finger qvel| at the start of the step (set by the evaluator)

    # ---------------------------------------------------------------- chunk handling
    def needs_query(self):
        return self.raw is None or (self.u >= self.coverage - EPS and not self.holds and self.remainder is None)

    def new_chunk(self, raw):
        raw = np.asarray(raw, dtype=np.float64)
        if raw.shape != (10, 7):
            raise ValueError(raw.shape)
        self.raw = raw
        self.cum = np.zeros((11, 6), dtype=np.float64)
        self.cum[1:] = np.cumsum(raw[:, :6], axis=0)
        self.u = 0.0
        self.chunk += 1

    def _pos(self, u):
        knots = np.arange(11, dtype=np.float64)
        return np.array([np.interp(u, knots, self.cum[:, d]) for d in range(6)])

    def _motion(self, u0, u1, gripper=None, kind="motion", speed=None):
        out = np.empty(7, dtype=np.float64)
        out[:6] = self._pos(u1) - self._pos(u0)
        g = gidx(u1)
        out[6] = self.raw[g, 6] if gripper is None else gripper
        self.u = u1
        return Step(action=out.astype(np.float32), hold=False, gripper=float(out[6]), u0=u0, u1=u1,
                    speed=speed if speed is not None else u1 - u0, kind=kind, gidx=g, new_run=False)

    def _switch_row(self, executed_sign, last_row, upto):
        """First row J in (last_row, upto] starting the run of the opposite sign that reaches row `upto`."""
        if sign(self.raw[upto, 6]) == executed_sign:
            return None
        j = upto
        while j > max(last_row + 1, 0) and sign(self.raw[j - 1, 6]) != executed_sign:
            j -= 1
        return j

    def _next_visible_switch(self, executed_sign, from_row):
        for r in range(max(from_row, 0), 10):
            if sign(self.raw[r, 6]) != executed_sign:
                return r
        return None

    # ---------------------------------------------------------------- one control step
    def next_step(self, executed_sign):
        if self.arm in MATCHED_ARMS:
            if not self.seen_close and executed_sign < 0:
                j = self._next_visible_switch(executed_sign, gidx(self.u) + 1 if self.u else 0)
                if j is not None and j < self.coverage:
                    self.seen_close = True
                    if self.u == 0 and 3 <= j <= 5 and all(sign(g) > 0 for g in self.raw[j:j+4, 6]):
                        self.events.append(dict(kind="matched_start", chunk=self.chunk, row=j))
                        pre = [1, 1, 1] if self.arm == "matchpre" else [3]
                        post = {"matchpre": [3], "matchhold": [0, 0, 3], "matchmove": [1, 1, 1]}[self.arm]
                        self.matched_schedule = ([j - 3] if j > 3 else []) + pre + [1] + post
            if self.matched_schedule:
                advance = self.matched_schedule.pop(0)
                if advance:
                    return self._motion(self.u, self.u + advance, kind="matched_motion")
                return Step(action=None, hold=True, gripper=None, u0=self.u, u1=self.u,
                            speed=0.0, kind="matched_hold", gidx=None, new_run=False)
        if self.holds:
            g = self.holds.pop(0)
            new_run = not self.hold_run_open
            self.hold_run_open = True
            return Step(action=None, hold=True, gripper=g, u0=self.u, u1=self.u, speed=0.0, kind="hold", gidx=None, new_run=new_run)
        self.hold_run_open = False
        if self.remainder is not None:
            u1, self.remainder = self.remainder, None
            return self._motion(self.u, u1, kind="split_rest", speed=self.base)
        u = self.u
        last_row = gidx(u) if u > EPS else -1
        if self.arm in PTS_ARMS:
            v = self._pts_speed()
        elif self.arm == "p1c":
            v = self._c_speed(executed_sign, u)
        elif self.e_speed is not None and self.e_left > EPS:
            v = self.e_speed
            if self.first_window:
                offset = int(self.e_window - self.e_left)
                compress = offset == self.local_offset
                if self.value_model:
                    scores = self.value_model.predict(self.raw, int(u), offset, self.base, self.history)
                    if scores:
                        self.events.append(dict(kind="pcr_value", offset=offset, **scores))
                        compress = scores["compress"]
                if compress:
                    assert eligible(self.raw, int(u), offset, self.base)
                    self.events.append(dict(kind="local_pair", offset=offset, chunk=self.chunk, u=u))
                    self.first_window = False
                    v = 2.0
        elif self.arm in PRE_ARMS:
            v = self._pre_speed(executed_sign, u)
        else:
            v = self.base
        u1 = min(u + v, self.coverage)
        if self.e_speed is not None and self.e_left > EPS:
            u1 = min(u1, u + self.e_left) if self.e_left < self.e_speed else u1
            self.e_left = max(0.0, self.e_left - (u1 - u))
        if self.arm == "p1s":
            J = self._switch_row(executed_sign, last_row, gidx(u1))
            if J is not None:
                new_g = float(self.raw[J, 6])
                self.holds = [None] * SETTLE + [new_g] * H_S      # None: keep the last executed gripper value
                self.events.append(dict(kind="split", chunk=self.chunk, J=J, u0=u, u1=u1, split=J > u + EPS))
                if J > u + EPS:
                    self.remainder = u1
                    step = self._motion(u, float(J), kind="split_to_J", speed=float(J) - u)
                    return step
                # J == u: no partial step; settle, switch, hold, then the full row
                self.remainder = u1
                return self.next_step(executed_sign)
        gripper = None
        if self.arm == "p1b" and executed_sign < 0:
            if self.lead is None or self.lead[0] != self.chunk:
                J = self._next_visible_switch(executed_sign, gidx(u1) + 1)
                lead_src = round(LEAD_SECONDS / DT * v)
                if J is not None and J < COVERAGE and J - u1 <= lead_src + EPS:
                    self.lead = (self.chunk, J)
                    self.events.append(dict(kind="lead", chunk=self.chunk, J=J, u1=u1, lead_src=J - u1, requested=lead_src))
            if self.lead is not None and self.lead[0] == self.chunk:
                gripper = float(self.raw[self.lead[1], 6])
        if self.arm == "p1b" and self.lead is not None and self.lead[0] == self.chunk and executed_sign > 0 and gidx(u1) < self.lead[1]:
            gripper = float(self.raw[self.lead[1], 6])
        self.v_prev = v
        return self._motion(u, u1, gripper=gripper, speed=v)

    def _pts_speed(self):
        """1x inside the PTS gripper window, else the base rate. Called once per motion step (no holds on PTS arms)."""
        if self.pts_k is None:
            return self.base
        k = self.pts_k + 1                          # t - t0 of this step
        if k > PTS_MAX or (k > PTS_MIN and not (self.finger_speed is not None and self.finger_speed > PTS_VEL)):
            self.events.append(dict(kind="pts_end", chunk=self.chunk, steps=k - 1, speed=self.finger_speed,
                                    reason="max" if k > PTS_MAX else "stopped"))
            self.pts_k = None
            return self.base
        self.pts_k = k
        return 1.0

    def _pre_speed(self, executed_sign, u):
        last_row = gidx(u) if u > EPS else -1
        J = self._next_visible_switch(executed_sign, last_row + 1)
        if J is None:
            return self.base
        start = J - W_PRE
        if u >= start - EPS:
            if self.pre != (self.chunk, J):
                self.pre = (self.chunk, J)
                self.events.append(dict(kind="pre", chunk=self.chunk, J=J, u=u))
            return FLOOR
        if u + self.base > start + EPS:
            return start - u
        return self.base

    def _c_speed(self, executed_sign, u):
        last_row = gidx(u) if u > EPS else -1
        J = self._next_visible_switch(executed_sign, last_row + 1)
        v_up = min(BASE, self.v_prev + ACCEL)
        if J is None:
            self.ramp = None
            return v_up
        if self.ramp is None or self.ramp[:2] != (self.chunk, J):
            if u <= J - SLOW_SRC + EPS:
                u_s, v0 = J - SLOW_SRC, BASE
            else:
                u_s, v0 = u, min(self.v_prev, BASE)
            self.ramp = (self.chunk, J, u_s, v0)
            self.events.append(dict(kind="ramp", chunk=self.chunk, J=J, u_s=u_s, v0=v0, visible=J - u))
        _, J, u_s, v0 = self.ramp
        if u < u_s - EPS or J - u_s <= EPS:
            return v_up
        v = v0 - (v0 - FLOOR) * (u - u_s) / (J - u_s)
        return float(min(v_up, max(FLOOR, min(BASE, v))))

    # ---------------------------------------------------------------- after the environment step
    def after_step(self, step, switched, new_sign):
        """Schedule holds / windows. Returns the number of hold steps scheduled (for telemetry)."""
        if step.hold:
            if not self.holds:
                self.v_prev = self.base     # holds over: resume 3x at once
            return 0
        n = 0
        if self.arm == "p1a" and switched:
            n = HOLD_A
        elif self.arm == "p1c" and switched:
            n = H_C
            self.ramp = None
        elif self.arm == "p1b":
            if self.lead is not None and self.lead[0] == self.chunk and step.u1 > self.lead[1] + EPS:
                n = HOLD_A                    # anchored where the switch would have executed
                self.events.append(dict(kind="lead_hold", chunk=self.chunk, J=self.lead[1], u1=step.u1))
                self.lead = None
            elif switched and not (self.lead is not None and self.lead[0] == self.chunk and new_sign > 0):
                n = HOLD_A
        elif self.arm in PTS_ARMS:
            if switched:
                if self.pts_k is not None:
                    self.events.append(dict(kind="pts_restart", chunk=self.chunk, steps=self.pts_k))
                self.pts_k = 0
                self.events.append(dict(kind="pts_start", chunk=self.chunk, u1=step.u1, sign=new_sign))
        elif self.e_speed is not None and switched and E_TYPE.get(self.arm, new_sign) == new_sign:
            if self.e_left > EPS:
                self.events.append(dict(kind="window_restart", chunk=self.chunk, left=self.e_left))
            self.first_window = self.arm in ("e2p0", "e3p0", "e4p0") and not self.seen_close and new_sign > 0
            if self.first_window:
                self.seen_close = True
            self.e_left = float(self.e_window)
            self.e_hold_pending = WINDOW_HOLD_STEPS.get(self.arm, 0)
        elif self.e_speed is not None and self.e_left <= EPS and self.e_hold_pending:
            n = self.e_hold_pending
            self.e_hold_pending = 0
            self.events.append(dict(kind="post_window_hold", steps=n, source_cursor=self.u))
        if n:
            self.holds = [step.gripper] * n
        return n
