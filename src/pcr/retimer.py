"""Execution-time retiming of action chunks for a frozen policy. numpy only.

A cursor u walks through the rows of a chunk. One control step covers u0 -> u1, so "3x" means three rows per step.

native  : the first N rows of every chunk, executed as given.
uniform : s rows per step until U = s * floor(H_used / s), then a new chunk.
pcr     : MODULE 1, gripper window. As uniform, but after every EXECUTED gripper flip the cursor advances 1 row per step
          (native speed) for W source rows: W_close after a flip to the closing sign, W_open after a flip to the other sign.
          FW-11 is W_close = W_open = 11.  The window is counted in source rows, continues across chunks and restarts at a new flip.
          When fewer than 1 row of window is left, the step moves only that fraction and the base speed resumes on the next step.
tve     : MODULE 2, speed between windows (tve.py). Optional, only together with module 1. It picks s once per segment, on the first
          step outside a window, and never shortens a window.

Action of a step that moves u0 -> u1:
  delta    : arm = C(u1) - C(u0), C = running sum of the arm rows, linear between rows, every component summed on its own
             (rotation included); gripper = value of the source row at the right end of the step.
  absolute : arm = target interpolated at u1 (knot 0 = `start` given with the chunk, knot j+1 = row j); quaternions by slerp."""
import math

import numpy as np

EPS = 1e-9


def coverage(s, h_used):
    """U = s * floor(H_used / s) (source rows covered by one chunk)."""
    k = math.floor(h_used / s + EPS)
    if k < 1:
        raise ValueError('rate %r too high for H_used %r' % (s, h_used))
    return s * k


def _slerp(q0, q1, t):
    q0 = q0 / np.linalg.norm(q0); q1 = q1 / np.linalg.norm(q1)
    d = float(np.dot(q0, q1))
    if d < 0.0:
        q1, d = -q1, -d
    if d > 1.0 - 1e-12:
        q = q0 + t * (q1 - q0)
        return q / np.linalg.norm(q)
    th = math.acos(d)
    return (math.sin((1 - t) * th) * q0 + math.sin(t * th) * q1) / math.sin(th)


class StepResult:
    __slots__ = ('action', 'v', 'u0', 'u1', 'e_left', 'row', 'query')

    def __init__(self, **kw):
        for k in self.__slots__:
            setattr(self, k, kw[k])


class Retimer:
    """mode 'native' | 'uniform' | 'pcr'.  N: rows executed per query in native mode (required there, ignored otherwise).  s: speed-up.  H_used: chunk rows used per query.  W_close / W_open: pcr windows (source rows).
    close_sign: sign of the gripper command that closes (LIBERO +1).  initial_sign: executed sign before the first step (LIBERO -1).
    action: 'delta' | 'absolute'.  gripper_index: column of the gripper command.  quat: slice of a quaternion in absolute mode.
    tve: a tve.TVE object; it then sets the speed between windows and `s` is ignored."""

    def __init__(self, mode, s, H_used=10, W_close=None, W_open=None, close_sign=1.0, initial_sign=-1.0, action='delta',
                 gripper_index=-1, quat=None, U=None, N=None, tve=None, response=None):
        if mode not in ('native', 'uniform', 'pcr'):
            raise ValueError(mode)
        if action not in ('delta', 'absolute'):
            raise ValueError(action)
        if mode == 'pcr' and (W_close is None or W_open is None):
            raise ValueError('pcr needs W_close and W_open')
        if close_sign not in (1.0, -1.0) or initial_sign not in (1.0, -1.0):
            raise ValueError('signs are +1 or -1')
        if mode == 'native':
            if N is None or float(s) != 1.0:
                raise ValueError('native needs N and s = 1')
            H_used = int(N)
        if tve is not None and (mode != 'pcr' or action != 'delta' or U is not None):
            raise ValueError('TVE needs gripper windows (mode pcr) and delta actions, and sets U itself')
        if tve is not None and tve.model is not None and list(tve.model['training_windows']) != [W_open, W_close]:
            raise ValueError('this TVE model was trained with windows [open, close] = %r' % (tve.model['training_windows'],))
        self.close_sign, self.last_sign = float(close_sign), float(initial_sign)
        self.tve = tve
        self.response = response
        if response is not None and (mode != 'pcr' or action != 'delta'):
            raise ValueError('response candidate requires delta PCR')
        if response is not None and tve is not None and (tve.model is not None or tve.force is not None):
            raise ValueError('combined predictive candidate currently supports fixed-rate TVE only')
        if tve is not None:
            s = tve.default(self.last_sign == self.close_sign)
        self.mode, self.s, self.h = mode, float(s), int(H_used)
        self.U = float(self.h) if mode == 'native' else coverage(self.s, self.h) if U is None else float(U)
        if not 0 < self.U <= self.h + EPS:
            raise ValueError('U %r outside (0, H_used]' % self.U)
        self.w_close, self.w_open = W_close, W_open
        self.action_mode, self.g, self.quat = action, gripper_index, quat
        self.raw = None
        self.u = 0.0
        self.k = 0                  # steps taken in the current chunk (uniform cursor = k * s)
        self.e_left = 0.0           # window rows left
        self.chunks = 0
        self.flips = []             # (step index, new sign, window)
        self.steps = 0
        self.history = []           # last 8 actions sent (input of TVE)
        self.pending = tve is not None      # a new segment whose speed is not chosen yet
        self.decisions = []         # one dict per TVE decision
        self._queried = False

    # ------------------------------------------------------------ chunks
    def needs_query(self):
        return self.raw is None or self.u >= self.U - EPS

    def new_chunk(self, chunk, start=None):
        raw = np.asarray(chunk, dtype=np.float64)
        if raw.ndim != 2 or raw.shape[0] < self.h:
            raise ValueError('chunk shape %r, need (>= %d, D)' % (raw.shape, self.h))
        raw = raw[:self.h]
        self.raw = raw
        self.D = raw.shape[1]
        self.gcol = self.g % self.D
        self.arm = [d for d in range(self.D) if d != self.gcol]
        if self.action_mode == 'delta':
            self.cum = np.zeros((self.h + 1, len(self.arm)), dtype=np.float64)
            self.cum[1:] = np.cumsum(raw[:, self.arm], axis=0)
        else:
            if start is None:
                raise ValueError('absolute mode needs the start pose of the chunk')
            st = np.asarray(start, dtype=np.float64)
            self.knots = np.vstack([st[self.arm] if st.shape[0] == self.D else st, raw[:, self.arm]])
        self.u, self.k = 0.0, 0
        self.chunks += 1
        self._queried = True

    def _pos(self, u):
        knots = np.arange(self.h + 1, dtype=np.float64)
        return np.array([np.interp(u, knots, self.cum[:, d]) for d in range(self.cum.shape[1])])

    def _abs(self, u):
        knots = np.arange(self.h + 1, dtype=np.float64)
        out = np.array([np.interp(u, knots, self.knots[:, d]) for d in range(self.knots.shape[1])])
        if self.quat is not None:
            qs = [self.arm.index(d) for d in range(self.D)[self.quat]]
            j = min(int(math.floor(u)), self.h - 1); t = u - j
            out[qs] = _slerp(self.knots[j, qs], self.knots[j + 1, qs], t) if t > 0 else self.knots[j, qs] / np.linalg.norm(self.knots[j, qs])
        return out

    def row(self, u1):
        """Source row whose gripper value is executed at a step ending at u1 (right end, clamped)."""
        return min(max(int(np.floor(np.nextafter(u1, -math.inf))), 0), self.h - 1)

    # ------------------------------------------------------------ module 2
    @property
    def decision_due(self):
        """True when the next step() lets TVE choose the speed of a new segment."""
        return self.pending and self.e_left <= EPS

    def _segment_speed(self, physical):
        if self.decision_due:
            d = self.tve.decide(len(self.decisions), self.raw, self.u, self.last_sign == self.close_sign, self.history, self.gcol, self.close_sign, physical)
            self.s = d['rate']; self.pending = False
            self.decisions.append(dict(d, step=self.steps, chunk=self.chunks - 1))
        if self.u == 0:                                     # rows used of this chunk; fixed for the whole chunk, also if s changes inside it
            self.U = float(self.tve.rows or coverage(self.s, self.h))

    # ------------------------------------------------------------ one control step
    def step(self, physical=None):
        """physical: robot state for a TVE model that was trained with it (tve.physical_state); needed only when decision_due."""
        if self.needs_query():
            raise RuntimeError('query first: needs_query() is True')
        if self.tve is not None:
            self._segment_speed(physical)
        u = self.u
        in_window = self.mode == 'pcr' and self.e_left > EPS
        v = 1.0 if in_window else self.s
        if self.mode == 'uniform':
            u1 = min((self.k + 1) * self.s, self.U)
        else:
            u1 = min(u + v, self.U)
            if in_window:
                if self.e_left < 1.0:
                    u1 = min(u1, u + self.e_left)
                self.e_left = max(0.0, self.e_left - (u1 - u))
        out = np.empty(self.D, dtype=np.float64)
        if self.mode == 'native':
            out[self.arm] = self.raw[self.k, self.arm]          # the policy rows as they are
        else:
            out[self.arm] = self._pos(u1) - self._pos(u) if self.action_mode == 'delta' else self._abs(u1)
        r = self.row(u1)
        out[self.gcol] = self.raw[r, self.gcol]
        if self.response is not None:
            out = self.response.plan(self, u, u1, out)
        self.u, self.k = u1, self.k + 1
        sent = out.astype(np.float32)
        self.history = (self.history + [sent])[-8:]
        res = StepResult(action=sent, v=v, u0=u, u1=u1, e_left=self.e_left, row=r, query=self._queried)
        self._queried = False
        return res

    def executed(self, gripper_command):
        """Call after the environment executed the step, with the gripper command actually sent (or its sign).
        A flip is a change of the EXECUTED sign; a source flip that was skipped by the cursor never opens a window."""
        new = float(np.sign(gripper_command))
        switched = new != self.last_sign
        if switched:
            w = None
            if self.mode == 'pcr':
                w = self.w_close if new == self.close_sign else self.w_open
                self.e_left = float(w)
            if self.tve is not None:
                self.s = self.tve.default(new == self.close_sign); self.pending = True
            self.flips.append((self.steps, new, w))
        self.last_sign = new
        self.steps += 1
        return switched

    def __call__(self, chunk_source, start=None):
        """Convenience: one step; chunk_source() is called when a query is needed. Returns (StepResult); call executed() after."""
        if self.needs_query():
            self.new_chunk(chunk_source(), start)
        return self.step()
