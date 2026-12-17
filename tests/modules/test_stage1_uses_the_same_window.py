"""The Stage-1 diagnostics (speedvla_diag) schedule their chunks with code of their own. With windows 11 / 11 their baseline must send
exactly the actions of FW-11, otherwise its results cannot be compared with ours."""
import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from pcr import make_retimer
from speedvla_diag.interventions import GripperWindowState, _compute_segment_schedule
from speedvla_diag.schedules import compress_chunk_by_schedule

EPISODES = json.load(gzip.open(Path(__file__).resolve().parents[1] / 'golden/golden_pcr_3x.json.gz', 'rt'))['episodes']


@pytest.mark.parametrize('speed,rows', [(2, 10), (3, 9), (4, 8)])
@pytest.mark.parametrize('windows', [(11, 11), (7, 11)])
def test_same_actions(speed, rows, windows):
    for e in EPISODES:
        rt, gw = make_retimer('pcr@%d' % speed, windows=windows), GripperWindowState(close_window=windows[0], open_window=windows[1])
        for q in e['queries']:
            chunk = np.asarray(q['raw_chunk'], np.float32); rt.new_chunk(chunk)
            v = _compute_segment_schedule(rows, float(speed), 'step', 0, True, gw, chunk, 6)
            for a, step in zip(compress_chunk_by_schedule(chunk, v), v):
                ours = rt.step().action; assert (a == ours).all()
                rt.executed(ours[6]); gw.on_step(float(a[6]), float(step))
            assert rt.needs_query()
