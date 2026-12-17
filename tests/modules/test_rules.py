"""Rules of the retimer on constructed chunks."""
import math

import numpy as np

from pcr import Retimer, coverage

RNG = np.random.default_rng(0)
# rows covered per query in our LIBERO runs (10-row chunks), by speed
ROWS_PER_QUERY = {1.25: 10.0, 1.5: 9.0, 1.75: 8.75, 2.0: 10.0, 2.5: 10.0, 3.0: 9.0, 4.0: 8.0}


def chunk(grip, h=10, d=7):
    c = RNG.normal(size=(h, d)); c[:, -1] = grip
    return c


def run(rt, chunks, n):
    it = iter(chunks); out = []
    for _ in range(n):
        if rt.needs_query():
            rt.new_chunk(next(it))
        r = rt.step(); rt.executed(r.action[-1]); out.append(r)
    return out


def test_rows_per_query():
    for s, u in ROWS_PER_QUERY.items():
        assert coverage(s, 10) == u, (s, coverage(s, 10), u)


def test_increments_sum_to_C_of_U():
    for mode in ('uniform', 'pcr'):
        for s in ROWS_PER_QUERY:
            c = chunk(-1.0); rt = Retimer(mode, s, W_close=7, W_open=11)
            rt.new_chunk(c); acc = np.zeros(6, np.float64)
            while not rt.needs_query():
                acc += rt.step().action[:6]
            knots = np.concatenate([[0], np.cumsum(c[:, 0])])
            U = coverage(s, 10); want = np.array([np.interp(U, np.arange(11), np.concatenate([[0], np.cumsum(c[:, d])])) for d in range(6)])
            assert np.allclose(acc, want, atol=1e-5), (mode, s)


def test_window_one_row_per_step_and_partial_step():
    g = np.full(10, -1.0); g[2:] = 1.0                      # close at source row 2
    rt = Retimer('pcr', 3.0, W_close=7, W_open=11)
    rs = run(rt, [chunk(g), chunk(1.0), chunk(1.0)], 12)
    assert rs[0].row == 2 and rt.flips[0][:2] == (0, 1.0)   # executed flip at step 0 (row 2 is +1)
    adv = [round(r.u1 - r.u0, 9) for r in rs[1:]]
    # window of 7 rows: 1 row per step for 7 steps (crossing the chunk end at u = 9), then the base rate
    assert adv[:7] == [1.0] * 7, adv
    assert adv[7] == 3.0, adv


def test_window_fraction_at_chunk_end_and_continuation():
    g = np.full(10, -1.0); g[8:] = 1.0                      # at 1.75x: step ends 1.75, 3.5, ..., 8.75 (row 8 -> +1, flip)
    rt = Retimer('pcr', 1.75, W_close=7, W_open=11)
    rs = run(rt, [chunk(g), chunk(1.0), chunk(1.0)], 14)
    k = [i for i, r in enumerate(rs) if r.row == 8 and r.query is False][0]
    assert rt.flips[0][0] == k
    after = rs[k + 1:]
    total = 0.0
    for r in after:
        if total >= 7 - 1e-9:
            assert abs((r.u1 - r.u0) - 1.75) < 1e-9 or r.u1 == coverage(1.75, 10)
            break
        assert r.v == 1.0
        total += r.u1 - r.u0
    assert abs(total - 7.0) < 1e-9, total                   # exactly W source rows, counted across the chunk boundary


def test_new_flip_restarts_window():
    g1 = np.full(10, -1.0); g1[0:] = 1.0                    # close at step 0
    g2 = np.full(10, 1.0); g2[1:] = -1.0                    # open a few steps later
    rt = Retimer('pcr', 3.0, W_close=7, W_open=11)
    rt.new_chunk(chunk(g1)); r = rt.step(); rt.executed(r.action[-1]); assert rt.e_left == 7.0
    r = rt.step(); rt.executed(r.action[-1]); assert abs(rt.e_left - 6.0) < 1e-9
    rt.raw[:, -1] = g2                                      # next rows open
    r = rt.step(); rt.executed(r.action[-1])
    assert rt.flips[-1][1] == -1.0 and rt.e_left == 11.0


def test_skipped_source_flip_opens_no_window():
    g = np.full(10, -1.0); g[3:5] = 1.0                     # +1 only at rows 3, 4; at 3x the steps end on rows 2, 5, 8
    rt = Retimer('pcr', 3.0, W_close=7, W_open=11)
    rs = run(rt, [chunk(g)], 3)
    assert [r.row for r in rs] == [2, 5, 8] and rt.flips == [] and all(r.v == 3.0 for r in rs)


def test_sign_convention_inverted():
    """close = -1, initial executed sign +1: mirrored commands give the same windows (close keeps W_close)."""
    g = np.full(10, -1.0); g[2:] = 1.0
    a = Retimer('pcr', 3.0, W_close=7, W_open=11)
    run(a, [chunk(g), chunk(1.0), chunk(1.0)], 1)
    b = Retimer('pcr', 3.0, W_close=7, W_open=11, close_sign=-1.0, initial_sign=1.0)
    run(b, [chunk(-g), chunk(-1.0), chunk(-1.0)], 1)
    assert a.flips[0][2] == b.flips[0][2] == 7 and a.e_left == b.e_left == 7.0
    g2 = np.full(10, 1.0); g2[2:] = -1.0                    # LIBERO open flip -> 11; mirrored -> still open -> 11
    a = Retimer('pcr', 3.0, W_close=7, W_open=11, initial_sign=1.0); run(a, [chunk(g2)], 1)
    b = Retimer('pcr', 3.0, W_close=7, W_open=11, close_sign=-1.0, initial_sign=-1.0); run(b, [chunk(-g2)], 1)
    assert a.flips[0][2] == b.flips[0][2] == 11


def test_uniform_never_opens_window():
    g = np.full(10, -1.0); g[2:] = 1.0
    rt = Retimer('uniform', 3.0); rs = run(rt, [chunk(g), chunk(1.0)], 6)
    assert all(r.v == 3.0 for r in rs) and rt.flips and rt.flips[0][2] is None


def test_chunk_shape_H_D():
    rt = Retimer('pcr', 2.0, H_used=16, W_close=7, W_open=11)
    c = RNG.normal(size=(24, 8)); c[:, -1] = -1.0
    rt.new_chunk(c); n = 0
    while not rt.needs_query():
        r = rt.step(); n += 1; assert r.action.shape == (8,)
    assert n == 8 and rt.U == 16.0


def test_absolute_mode_linear_and_slerp():
    h = 10; start = np.zeros(8); start[3:7] = [0, 0, 0, 1]
    rows = np.zeros((h, 8)); rows[:, 0] = np.arange(1, h + 1) * 0.1
    ang = np.linspace(0.1, 1.0, h)
    rows[:, 3:7] = np.stack([np.zeros(h), np.zeros(h), np.sin(ang / 2), np.cos(ang / 2)], 1); rows[:, 7] = -1.0
    rt = Retimer('uniform', 2.5, action='absolute', quat=slice(3, 7))
    rt.new_chunk(rows, start=start)
    r = rt.step()                                           # u1 = 2.5: halfway between row 1 (t=2) and row 2 (t=3)
    assert abs(r.action[0] - 0.25) < 1e-6
    q = r.action[3:7]; assert abs(np.linalg.norm(q) - 1) < 1e-6
    want = (ang[1] + ang[2]) / 2                            # slerp about one axis: angle interpolates linearly
    assert abs(2 * math.atan2(q[2], q[3]) - want) < 1e-5
    while not rt.needs_query():
        r = rt.step()
    assert np.allclose(r.action[:7], rows[-1, :7], atol=1e-6)   # U = 10 ends on the last target


def test_native_N_rows_exactly():
    for N in (5, 10):
        c = RNG.normal(size=(10, 7)).astype(np.float32); rt = Retimer('native', 1.0, N=N); rt.new_chunk(c)
        got = np.array([rt.step().action for _ in range(N)])
        assert (got.view(np.uint32) == c[:N].view(np.uint32)).all() and rt.needs_query() and rt.U == N


def test_native_needs_N():
    for kw in (dict(), dict(N=5, s=2.0)):
        try:
            Retimer('native', **dict(dict(s=1.0), **kw))
        except ValueError:
            continue
        raise AssertionError(kw)


def test_absolute_mode_needs_start():
    rt = Retimer('pcr', 2.0, W_close=7, W_open=11, action='absolute')
    try:
        rt.new_chunk(np.zeros((10, 7)))
    except ValueError:
        return
    raise AssertionError

