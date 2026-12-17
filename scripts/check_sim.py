"""Does your LIBERO installation behave like ours?  Needs no policy and no GPU.

Replays recorded pi0.5 chunks (libero_10, task 0) through the retimer in the simulator. With the same versions every episode succeeds at
exactly the recorded step. If not, compare your packages with envs/libero_client_freeze.txt first (MuJoCo and robosuite versions matter).

  python scripts/check_sim.py            6 episodes, a few minutes
  python scripts/check_sim.py --all      15 episodes"""
import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))
from pcr import make_retimer
from pcr.adapters.libero import open_task, run_episode

SETS = {'native_n5': ('native', (10, 11, 12, 13, 14)), 'pcr_1p75x': ('pcr@1.75', (0, 10, 11, 12, 13)), 'pcr_3x': ('pcr@3', (0, 1, 10, 11, 12))}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--all', action='store_true'); a = ap.parse_args()
    env, states, _ = open_task('libero_10', 0); bad = 0
    for name, (method, inits) in SETS.items():
        episodes = json.load(gzip.open(ROOT / 'tests' / 'golden' / ('golden_%s.json.gz' % name), 'rt'))['episodes']
        for init, e in list(zip(inits, episodes))[:None if a.all else 2]:
            chunks = [np.asarray(q['raw_chunk'], dtype=np.float32) for q in e['queries']]
            rt = make_retimer(method, native_rows=5)
            try:
                r = run_episode(env, 'libero_10', states[init], rt, lambda obs, q: chunks[q])
                got = 'success at step %d' % r['steps'] if r['success'] else 'no success within %d steps' % r['steps']
                same = r['success'] and r['steps'] == e['steps']
            except IndexError:                               # the recording ended: the recorded episode had succeeded by now
                got, same = 'no success when the recording ended', False
            bad += not same
            print('%-9s init %-2d recorded: success at step %d | here: %s  %s' % (method, init, e['steps'], got, 'OK' if same else 'DIFFERENT'), flush=True)
    env.close()
    print('all equal' if not bad else '%d episode(s) differ' % bad)
    sys.exit(bool(bad))


if __name__ == '__main__':
    main()
