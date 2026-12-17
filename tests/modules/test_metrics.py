import math

import pytest

from pcr.metrics import compare


def row(method, task, init, success, steps, rows=None):
    return dict(method=method, suite='s', task=task, init=init, key=0, success=success, steps=steps, rows=rows if rows is not None else steps)


NATIVE = [row('native', 'a', 0, 1, 100), row('native', 'a', 1, 1, 120), row('native', 'b', 0, 1, 200), row('native', 'b', 1, 0, 300)]
FAST = [row('x@2', 'a', 0, 1, 50, 100), row('x@2', 'a', 1, 0, 300, 600), row('x@2', 'b', 0, 1, 125, 250), row('x@2', 'b', 1, 1, 150, 300)]


def test_numbers_by_hand():
    n, x = compare(NATIVE + FAST, boot=50)
    assert n['method'] == 'native' and n['SR'] == 75 and x['SR'] == 75 and x['dSR'] == 0
    assert math.isclose(x['RS'], 300 / 175) and math.isclose(x['RS_task'], (100 / 50 + 200 / 125) / 2)
    assert math.isclose(x['extra'], 100 * (350 / 300 - 1)) and x['RS_ci'][0] <= x['RS'] <= x['RS_ci'][1]


def test_start_without_native_run_is_left_out():
    x = compare(NATIVE[:3] + FAST, boot=10)[1]
    assert x['pairs'] == 3 and x['unpaired'] == 1


def test_episode_listed_twice_is_refused():
    with pytest.raises(ValueError):
        compare(NATIVE + NATIVE[:1])
