"""Module 2 against the code it was ported from (legacy/tve_v02), bit for bit, and its training path on made-up episodes."""
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from pcr import TVE, make_retimer, physical_state
from pcr.tve import CANDIDATES, cross_check, fit, worth

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT / 'legacy' / 'tve_v02' / 'code'))
import train_tve2 as old_train
import tve2 as old

new_python = pytest.mark.skipif(sys.version_info < (3, 10), reason='the old code needs Python 3.10 here')
CHUNKS = [[np.asarray(q['raw_chunk'], np.float32) for q in e['queries']] for e in json.load(gzip.open(ROOT / 'tests/golden/golden_pcr_3x.json.gz', 'rt'))['episodes']]
HAND = dict(position=[0.1, -0.2, 1.0], quaternion=[1, 0, 0, 0], goal=[0.13, -0.24, 1.0], width=0.03, previous_width=0.04)


def made_up(seed, n=40):
    """Chunks with random motion and gripper flips at random rows."""
    r = np.random.default_rng(seed); g = -1.0; out = []
    for _ in range(n):
        c = r.normal(size=(10, 7)).astype(np.float32)
        for i in range(10):
            g = -g if r.random() < 0.06 else g; c[i, 6] = g
        out.append(c)
    return out


def play_old(ex, chunks, hand=None):
    it, actions, sign = iter(chunks), [], -1.0
    while True:
        if ex.needs_query():
            c = next(it, None)
            if c is None:
                return np.array(actions, np.float32), [e for e in ex.events if e['kind'] == 'tve_decision']
            ex.new_chunk(c)
        s = ex.next_step(sign, hand if ex.needs_physical else None); actions.append(s.action)
        ex.history = (ex.history + [s.action.tolist()])[-8:]
        new = float(np.sign(s.action[6])); ex.after_step(s, new != sign, new); sign = new


def play(rt, chunks, hand=None):
    it, actions = iter(chunks), []
    while True:
        if rt.needs_query():
            c = next(it, None)
            if c is None:
                return np.array(actions, np.float32), rt.decisions
            rt.new_chunk(c)
        a = rt.step(hand if rt.decision_due else None).action; rt.executed(a[6]); actions.append(a)


def same(a, b):
    assert a[0].shape == b[0].shape and (a[0].view(np.uint32) == b[0].view(np.uint32)).all()
    key = lambda d: (d['index'], d['step'], d['chunk'], d['cursor'], d['rate'], d['x'], d['physical'], d['scores'])
    assert [key(d) for d in a[1]] == [key(d) for d in b[1]]


def model(dim, seed=0, rows=None, mode='action', windows=(11, 11)):
    r = np.random.default_rng(seed); head = lambda b: dict(mean=r.normal(size=dim).tolist(), scale=r.uniform(.5, 2, dim).tolist(), bias=b, coef=(.15 * r.normal(size=dim)).tolist())
    return dict(version='tve-0.2', mode=mode, coverage=rows, training_windows=list(windows), heads={str(c): dict(success=head(.0), joint=head(.8), seconds=head(.3)) for c in CANDIDATES})


STREAMS = CHUNKS + [made_up(s) for s in range(12)]


@pytest.mark.parametrize('close', [7, 11])
@pytest.mark.parametrize('rates', [(3, 3), (2, 3), (3, 2), (2.5, 2.5), (2, 2), (4, 2.5)])
def test_fixed_speeds_equal_the_old_code(rates, close):
    for c in STREAMS:
        same(play(make_retimer('tve@%g/%g' % rates, windows=(close, 11)), c), play_old(old.SegmentExecutor(close_window=close, open_window=11, open_rate=float(rates[0]), closed_rate=float(rates[1])), c))


def test_same_speed_everywhere_is_fw11():
    for s in (2, 2.5, 3, 4):
        for c in STREAMS:
            a, b = make_retimer('tve@%g/%g' % (s, s)), make_retimer('fw11@%g' % s)
            assert (play(a, c)[0] == play(b, c)[0]).all()


@pytest.mark.parametrize('rows', [None, 6, 9, 10])
def test_learned_choice_equals_the_old_code(rows):
    used = set()
    for i, c in enumerate(STREAMS):
        m = model(23, i, rows)
        a = play(make_retimer('tve@3/3', tve=TVE(model=m, cost=.1, rows=rows)), c)
        same(a, play_old(old.SegmentExecutor(close_window=11, open_window=11, model=m, cost=.1, coverage=rows), c)); used |= {d['rate'] for d in a[1]}
    assert used == {2.0, 2.5, 3.0}


@new_python
@pytest.mark.parametrize('mode,dim', [('physical', 13), ('combined', 36)])
def test_hand_state_inputs_equal_the_old_code(mode, dim):
    hand, hand_old = physical_state(**HAND), old.physical_state(**HAND); assert hand == hand_old
    for i, c in enumerate(STREAMS):
        m = model(dim, i, mode=mode)
        same(play(make_retimer('tve@3/3', tve=TVE(model=m, cost=.1)), c, hand), play_old(old.SegmentExecutor(close_window=11, open_window=11, model=m, cost=.1), c, hand_old))


def test_one_slower_segment_changes_nothing_before_it():
    for c in STREAMS:
        ref, segments = play(make_retimer('tve@3/3'), c)
        for d in segments:
            a, other = play(make_retimer('tve@3/3', tve=TVE(force=(d['index'], 2.0))), c)
            assert (a[:d['step']] == ref[:d['step']]).all() and other[:d['index']] == segments[:d['index']] and other[d['index']] == dict(d, rate=2.0)
            same((a, other), play_old(old.SegmentExecutor(close_window=11, open_window=11, force=(d['index'], 2.0)), c))


def test_window_is_never_shortened_and_mirrored_gripper_sign():
    for c in STREAMS:
        a = make_retimer('tve@2/3', windows=(4, 6)); play(a, c)
        m = [np.hstack([x[:, :6], -x[:, 6:]]) for x in c]
        b = make_retimer('tve@2/3', windows=(4, 6), close_sign=-1.0, initial_sign=1.0); play(b, m)
        assert a.decisions == b.decisions and [(s, -g, w) for s, g, w in a.flips] == b.flips


def test_wrong_settings_are_refused():
    for kw in (dict(model=model(23)), dict(cost=.1), dict(open_rate=2., model=model(23), cost=.1), dict(model=model(23, rows=9), cost=.1), dict(force=(0, 1.5)), dict(closed_rate=.5)):
        with pytest.raises(ValueError):
            TVE(**kw)
    with pytest.raises(ValueError):
        make_retimer('tve@3/3', windows=(7, 11), tve=TVE(model=model(23), cost=.1))                # trained with other windows
    with pytest.raises(ValueError):
        play(make_retimer('tve@3/3', tve=TVE(model=model(13, mode='physical'), cost=.1)), CHUNKS[0])     # state of the hand missing


# ------------------------------------------------------------------ training
def record(config, chunks, ok, start):
    """An episode in the format of the old evaluator, for the old training script."""
    ex = old.SegmentExecutor(**config); a, _ = play_old(ex, chunks); n = len(a)
    same_for_all = dict(checkpoint_hash='c', controller_config_hash='c', evaluator_sha256='e', server_fingerprint='s', active_step_deadline=999, seed=7)
    return dict(same_for_all, suite='demo', task_id=start % 2, init_idx=start, future_key=dict(key_id=0), condition='tve2', success=ok, execution_steps=n,
                round=dict(p1_events=ex.events), physical_latency=dict(requested_steps_per_query=0), termination_reason='success' if ok else 'timeout',
                state_hash_trace=[hash(x.tobytes()) for x in a], step_records=[dict(executed_action_hash=hash(x.tobytes())) for x in a], simulated_seconds=n * .05,
                query_records=[dict(observation_input_hash=0, raw_chunk_hash=i, policy_seed=5) for i in range(len(chunks))])


def test_training_equals_the_old_script(tmp_path):
    r, windows, pairs = np.random.default_rng(1), dict(close_window=11, open_window=11), []
    for s in range(8):
        root = tmp_path / str(s); root.mkdir(); c = made_up(s, 12); ref = record(windows, c, bool(r.random() < .7), s); (root / 'ref').write_text(json.dumps(ref))
        _, segments = play(make_retimer('tve@3/3'), c); lines = []
        for d in segments:
            item = dict(ref='ref', index=d['index']); p = dict(start=['demo', s % 2, s, 0], index=d['index'], x=d['x'], physical=None, windows=[11, 11], rows=None)
            for k in CANDIDATES:
                alt = record(dict(windows, force=[d['index'], k]), c, bool(r.random() < .8), s); name = '%d_%s' % (d['index'], k); item[str(k)] = name
                (root / name).write_text(json.dumps(alt)); both = ref['success'] and alt['success']
                p[str(k)] = dict(gain=int(alt['success']) - int(ref['success']), joint=both, seconds=(alt['execution_steps'] - ref['execution_steps']) * .05 if both else None)
            pairs.append(p); lines.append(json.dumps(item))
        (root / 'pairs.jsonl').write_text('\n'.join(lines))
    a, b = fit(pairs), old_train.fit(tmp_path)
    assert a['heads'] == b['heads'] and all(a[k] == b[k] for k in ('version', 'mode', 'coverage', 'training_windows', 'starts', 'pairs_per_rate'))
    play(make_retimer('tve@3/3', tve=TVE(model=json.loads(json.dumps(a)), cost=.01)), CHUNKS[0])


def test_cross_check_finds_a_signal_and_worth_by_hand():
    r, pairs = np.random.default_rng(0), []
    for s in range(200):
        for i in range(2):
            x = r.normal(size=23); x[0] = i; helps = x[5] > 0
            a = lambda sec: dict(gain=int(helps and r.random() < .6), joint=True, seconds=sec)
            pairs.append(dict(start=['a', s % 10, s, 0], index=i, x=x.tolist(), physical=None, windows=[11, 11], rows=None, **{'2.0': a(.5), '2.5': a(.2)}))
    t = {name: (g, s) for name, g, s in cross_check(pairs)}
    assert t['TVE, cost 0.05'][0] > .8 * t['2x everywhere'][0] and t['TVE, cost 0.05'][1] < .7 * t['2x everywhere'][1]
    q = [dict(start=['a', 0, 0, 0], **{'2.0': dict(gain=1, joint=False, seconds=None)}), dict(start=['a', 0, 1, 0], **{'2.0': dict(gain=0, joint=True, seconds=.4)})]
    assert worth(q, [2.0, 2.0]) == (50.0, .4) and worth(q, [3.0, 2.0]) == (0.0, .2)


def test_collect_start_checks_that_runs_agree_before_the_segment():
    from tve_collect import collect_start
    c = made_up(3, 12); shake = [0.0]

    def run(force):
        rt = make_retimer('tve@3/3', tve=TVE(force=force)); a, d = play(rt, c)
        return dict(success=1, steps=len(a)), d, dict(chunks=list(range(len(c))), states=[x.tobytes() for x in a + np.float32(shake[0] if force else 0)])

    pairs = collect_start(run); n = run(None)[0]['steps']
    assert len(pairs) == len(run(None)[1]) > 2
    for p in pairs:
        assert p['2.5'] == dict(gain=0, joint=True, seconds=round((run((p['index'], 2.5))[0]['steps'] - n) * .05, 6))
    shake[0] = 1e-3
    with pytest.raises(RuntimeError):
        collect_start(run)
