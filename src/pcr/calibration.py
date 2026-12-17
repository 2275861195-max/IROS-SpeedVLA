"""Gripper window from step-response measurements (rules of our LIBERO bench). numpy only.

One measurement = one command step response: the per-step finger positions q (n x 2, m), finger velocities v (n x 2, m/s) read at the END
of control steps 1..n after the command (step 1 = the step in which the command is sent), their timestamps t (n, s), and contact flags.
  End point T (steps): the FIRST step k of the first run of 3 consecutive steps with both |finger speed| < 0.02 m/s, where runs are
     counted only from the first step at which a finger has moved >= 1 mm from its position at the command (q0). The 3 confirming steps
     are not part of T. T_seconds = t[T-1] - t_command (with t_command the time the command was sent; defaults to T x dt).
  Validity: invalid if no such run within the recording; close: also invalid if both fingers/pads do not touch the object at the end of
     step T; open: also invalid if the object is not held (both touching) when the open command is sent.
  Window: per event, the 90 % point of T over all valid measurements (all object categories), rounded up: 9 of 10 closings are finished
     inside the window. On the default LIBERO gripper this gives 11 rows for closing, FW-11's value. Method pcr's default 7 / 11
     are medians (quantile=0.5), which leave 4 of 10 closings unfinished; see docs/gripper_calibration.md.
     If more than 10 % of the measurements of any (category, event) cell are invalid, the result is flagged (look at those cells first).
usage: python -m pcr.calibration measurements.json <dt in s> [quantile]
       (list of dicts: category, event, q, v, [t], [t_command], contact | held_at_command)"""
import json, math, sys
from collections import defaultdict

import numpy as np

RUN, VSTOP, MOVED = 3, 0.02, 0.001


def endpoint(q, v, q0, vstop=VSTOP, moved_min=MOVED, run_len=RUN):
    moved = False; run = 0
    for k, (qk, vk) in enumerate(zip(np.asarray(q, float), np.asarray(v, float)), 1):
        moved = moved or np.abs(qk - np.asarray(q0, float)).max() >= moved_min
        run = run + 1 if moved and np.abs(vk).max() < vstop else 0
        if run == run_len:
            return k - run_len + 1
    return None


def measure(event, q, v, q0, contact=None, held_at_command=None, t=None, t_command=None, dt=None):
    """event 'close' | 'open'. contact: per-step bool (both fingers on the object at the end of the step), needed for close.
    held_at_command: bool, needed for open. Returns dict(T, T_s, valid, reason)."""
    if event not in ('close', 'open'):
        raise ValueError(event)
    T = endpoint(q, v, q0)
    reason = '' if T is not None else 'no stop within %d steps' % len(q)
    if not reason and event == 'close':
        if contact is None:
            raise ValueError('close needs per-step contact flags')
        if not contact[T - 1]:
            reason = 'fingers not both on the object at T'
    if not reason and event == 'open':
        if held_at_command is None:
            raise ValueError('open needs held_at_command')
        if not held_at_command:
            reason = 'object not held at the command'
    T_s = None
    if T is not None:
        if t is not None:
            t0 = t_command if t_command is not None else t[0] - (t[1] - t[0])
            T_s = float(t[T - 1] - t0)
        elif dt is not None:
            T_s = T * dt
    return dict(T=T, T_s=T_s, valid=not reason, reason=reason)


def windows(measurements, dt, quantile=0.9):
    """measurements: list of dict(category, event, T, valid). Per event: n, valid, the median and the `quantile` point of T, W (that point
    rounded up, in steps of dt), the share of valid measurements finished within W, and the cells with more than 10 % invalid."""
    if not 0 < quantile <= 1:
        raise ValueError(quantile)
    out = {}
    cells = defaultdict(list)
    for m in measurements:
        cells[m['category'], m['event']].append(m)
    for event in ('close', 'open'):
        v = [m for m in measurements if m['event'] == event]; T = np.array([m['T'] for m in v if m['valid']], float)
        bad = [c for (c, e), ms in cells.items() if e == event and sum(not m['valid'] for m in ms) > 0.1 * len(ms)]
        med = tq = W = None
        if len(T):
            med, tq = float(np.median(T)), float(np.quantile(T, quantile)); W = int(math.ceil(tq - 1e-9))
        out[event] = dict(n=len(v), valid=len(T), quantile=quantile, T_median_steps=med, T_median_s=None if med is None else med * dt,
                          T_quantile_steps=tq, W=W, W_s=None if W is None else W * dt,
                          share_within_W=None if W is None else float((T <= W).mean()), cells_over_10pct_invalid=sorted(bad))
    return out


if __name__ == '__main__':
    M = json.load(open(sys.argv[1])); dt = float(sys.argv[2]) if len(sys.argv) > 2 else 0.05
    quantile = float(sys.argv[3]) if len(sys.argv) > 3 else 0.9
    res = []
    for m in M:
        r = measure(m['event'], m['q'], m['v'], m['q'][0] if 'q0' not in m else m['q0'], m.get('contact'), m.get('held_at_command'),
                    m.get('t'), m.get('t_command'), dt)
        res.append(dict(r, category=m['category'], event=m['event']))
    print(json.dumps(dict(measurements=res, windows=windows(res, dt, quantile)), indent=1))
