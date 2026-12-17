"""Recorded chunks in, recorded actions out, bit for bit.
golden_*: 20 episodes of our LIBERO runs (native, uniform 3x, PCR 7/11 at 3x and 1.75x).
fw11_frozen.npz: FW-11 at 2x / 3x / 4x, as computed by the frozen evaluator of the paper runs."""
import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from pcr import Retimer, make_retimer

G = Path(__file__).resolve().parent.parent / 'golden'
same = lambda a, b: a.shape == b.shape and (np.asarray(a, np.float32).view(np.uint32) == np.asarray(b, np.float32).view(np.uint32)).all()


def replay(rt, chunks, steps=None):
    it, actions, queries = iter(chunks), [], []
    while steps is None or len(actions) < steps:
        if rt.needs_query():
            c = next(it, None)
            if c is None:
                break
            queries.append(len(actions)); rt.new_chunk(c)
        a = rt.step().action
        rt.executed(a[-1]); actions.append(a)
    return np.array(actions, np.float32), queries


@pytest.mark.parametrize('name', ['native_n5', 'uniform_3x', 'pcr_3x', 'pcr_1p75x'])
def test_recorded_episodes(name):
    d = json.load(gzip.open(G / ('golden_%s.json.gz' % name), 'rt'))
    for e in d['episodes']:
        a, q = replay(Retimer(**d['config']), [x['raw_chunk'] for x in e['queries']], e['steps'])
        assert same(a, np.asarray(e['actions'], np.float32)) and q == [x['active_step'] for x in e['queries']]


Z = np.load(G / 'fw11_frozen.npz')


@pytest.mark.parametrize('episode', range(4))
@pytest.mark.parametrize('speed', [2, 3, 4])
def test_fw11_equals_frozen_evaluator(episode, speed):
    assert same(replay(make_retimer('fw11@%d' % speed), Z['chunks_%d' % episode])[0], Z['fw11_%dx_%d' % (speed, episode)])
