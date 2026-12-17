"""Gripper window measurement on constructed curves."""
import json
from pathlib import Path

import numpy as np

import pcr
from pcr.calibration import endpoint, measure, windows


def curve(stop_at, n=30, speed=0.05, jitter_after=None):
    """Fingers move 2.5 mm per step (|v| = 0.05 m/s) until step stop_at-1, then still. Optional speed blip after stopping."""
    q = np.zeros((n, 2)); v = np.zeros((n, 2)); x = 0.0
    for k in range(1, n + 1):
        if k < stop_at:
            x += speed * 0.05; v[k - 1] = [speed, -speed]
        q[k - 1] = [x, -x]
    if jitter_after is not None:
        v[jitter_after - 1] = [0.03, 0.0]
    return q, v


def test_endpoint_basic():
    q, v = curve(8)
    assert endpoint(q, v, [0, 0]) == 8                     # steps 8, 9, 10 below threshold -> T = 8


def test_run_reset_by_blip():
    q, v = curve(8, jitter_after=9)                        # step 9 too fast: the run restarts at 10
    assert endpoint(q, v, [0, 0]) == 10


def test_no_motion_no_endpoint_before_1mm():
    q = np.zeros((20, 2)); v = np.zeros((20, 2))           # never moves 1 mm: no end point at all
    assert endpoint(q, v, [0, 0]) is None
    q2 = q.copy(); q2[5:] = [0.0005, -0.0005]; v2 = v.copy()   # 0.5 mm only: still none
    assert endpoint(q2, v2, [0, 0]) is None


def test_slow_start_counts_from_1mm():
    n = 20; q = np.zeros((n, 2)); v = np.zeros((n, 2))     # still for 4 steps (speed 0) before moving: those zeros do not count
    for k in range(5, 9):
        q[k - 1:] += [0.0006, -0.0006]; v[k - 1] = [0.012, -0.012]
    v[4:8] = 0.03
    assert endpoint(q, v, [0, 0]) == 9


def test_validity_close_and_open():
    q, v = curve(7)
    c = [False] * 30; c[6] = True
    r = measure('close', q, v, [0, 0], contact=c, dt=0.05)
    assert r['T'] == 7 and abs(r['T_s'] - 0.35) < 1e-12 and r['valid'] and r['reason'] == ''
    c[6] = False
    assert not measure('close', q, v, [0, 0], contact=c, dt=0.05)['valid']
    assert measure('open', q, v, [0, 0], held_at_command=True, dt=0.05)['valid']
    assert measure('open', q, v, [0, 0], held_at_command=False, dt=0.05)['reason'] == 'object not held at the command'
    q2, v2 = curve(40, n=30)
    assert measure('open', q2, v2, [0, 0], held_at_command=True)['reason'].startswith('no stop')


def test_timestamps():
    q, v = curve(7); t = 0.05 * np.arange(1, 31)
    assert abs(measure('open', q, v, [0, 0], held_at_command=True, t=t, t_command=0.0)['T_s'] - 0.35) < 1e-12


def _measurements():
    M = [dict(category='a', event='close', T=T, valid=True) for T in (6, 7, 8)] + [dict(category='b', event='close', T=7.5, valid=True)]
    return M + [dict(category='a', event='open', T=T, valid=True) for T in (10, 11)] + [dict(category='b', event='open', T=None, valid=False)]


def test_windows_default_covers_90_percent():
    M = [dict(category='a', event=e, T=T, valid=True) for e in ('close', 'open') for T in range(1, 12)]     # 1 ... 11
    w = windows(M, 0.05)['close']
    assert w['quantile'] == 0.9 and w['W'] == 10 and w['T_quantile_steps'] == 10.0 and abs(w['W_s'] - 0.5) < 1e-12
    assert w['T_median_steps'] == 6.0 and abs(w['share_within_W'] - 10 / 11) < 1e-12
    assert windows(_measurements(), 0.05)['close']['W'] == 8 and windows(_measurements(), 0.05)['open']['W'] == 11


def test_windows_median_rule():
    w = windows(_measurements(), 0.05, quantile=0.5)
    assert w['close']['T_median_steps'] == 7.25 and w['close']['W'] == 8 and w['close']['cells_over_10pct_invalid'] == []
    assert w['open']['W'] == 11 and w['open']['valid'] == 2 and w['open']['cells_over_10pct_invalid'] == ['b']


def test_windows_without_valid_measurements():
    w = windows([dict(category='a', event='close', T=None, valid=False)], 0.05)
    assert w['close']['W'] is None and w['close']['share_within_W'] is None and w['open']['n'] == 0


def test_libero_bench_table():
    """Stored LIBERO bench results: the 90 % point of the default gripper's closing time is FW-11's 11 rows; pcr's 7 / 11 are medians."""
    t = json.loads((Path(pcr.__file__).resolve().parent / 'windows_libero.json').read_text())['levels']
    assert (t['1.0']['W_close'], t['1.0']['W_open']) == (7, 11) and t['1.0']['T90_close_steps'] == 11
    assert all(v['T90_close_steps'] >= v['T_close_steps'] and v['T90_open_steps'] >= v['T_open_steps'] for v in t.values())
