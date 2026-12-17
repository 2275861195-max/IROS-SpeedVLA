"""Evaluate pi0.5 on LIBERO with any list of methods; one CSV line per episode; restart-safe (finished episodes are skipped).

  python scripts/run_libero.py --methods native uniform@3 fw11@2 fw11@3 tve@2/3 tve@3/2 --suites libero_goal --tasks 0-9 --inits 0-19 \\
         --port 8000 --seeded --out results/goal.csv

Method names: src/pcr/methods.py.  Column `speeds` lists the speed TVE chose for every segment.

--seeded needs scripts/serve_pi05_seeded.py as the server: the policy noise then depends only on (suite, task, init, query), so methods
can be compared start by start. With openpi's own server leave it out."""
import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src'))
from pcr import make_retimer, parse
from pcr.adapters.libero import MAX_STEPS, open_task, pi05_observation, run_episode

FIELDS = ['method', 'suite', 'task', 'init', 'key', 'success', 'steps', 'limit', 'rows', 'queries', 'flips', 'speeds', 'seconds']


def numbers(text):
    out = []
    for part in text.split(','):
        a, _, b = part.partition('-')
        out += range(int(a), int(b or a) + 1)
    return out


def policy_seed(suite, task, init, key=0):
    """Seed of our LIBERO runs for this start (key 0 = main table)."""
    text = json.dumps(['pi05-retiming-scout-v3', suite, task, init, key], ensure_ascii=True, separators=(',', ':'))
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:4], 'big') & 0x7FFFFFFF


def connect(host, port):
    from openpi_client import websocket_client_policy
    return websocket_client_policy.WebsocketClientPolicy(host, port)


def pi05_chunks(client, text, seed=None):
    """-> get_chunk for run_episode. seed: fixes the policy noise of every query (server: scripts/serve_pi05_seeded.py)."""
    def chunk(obs, q):
        x = pi05_observation(obs, text)
        if seed is not None:
            x['retime_seed'] = np.asarray([seed, q], dtype=np.int32)
        c = np.asarray(client.infer(x)['actions'], dtype=np.float32)
        if c.shape != (10, 7) or not np.isfinite(c).all():
            raise RuntimeError('unexpected chunk %r' % (c.shape,))
        return c
    return chunk


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--methods', nargs='+', required=True); ap.add_argument('--suites', nargs='+', default=list(MAX_STEPS), choices=list(MAX_STEPS))
    ap.add_argument('--tasks', default='0-9'); ap.add_argument('--inits', default='0-19'); ap.add_argument('--key', type=int, default=0)
    ap.add_argument('--host', default='localhost'); ap.add_argument('--port', type=int, default=8000); ap.add_argument('--seeded', action='store_true')
    ap.add_argument('--out', required=True)
    ap.add_argument('--trace-dir', type=Path, default=None, help='optional per-episode diagnostic JSON, use a fresh output directory')
    a = ap.parse_args()
    for m in a.methods:
        parse(m)
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True); done = set()
    if out.exists():
        done = {(r['method'], r['suite'], int(r['task']), int(r['init']), int(r['key'])) for r in csv.DictReader(out.open())}
    client = connect(a.host, a.port)
    with out.open('a', newline='') as f:
        w = csv.DictWriter(f, FIELDS)
        if f.tell() == 0:
            w.writeheader()
        for suite in a.suites:
            for task in numbers(a.tasks):
                todo = [(i, m) for i in numbers(a.inits) for m in a.methods if (m, suite, task, i, a.key) not in done]
                if not todo:
                    continue
                env, states, text = open_task(suite, task)
                for init, method in todo:
                    t = time.monotonic(); rt = make_retimer(method, native_rows=5)
                    trace = {'detailed': True} if a.trace_dir is not None else None
                    r = run_episode(env, suite, states[init], rt, pi05_chunks(client, text, policy_seed(suite, task, init, a.key) if a.seeded else None), trace=trace)
                    elapsed = time.monotonic() - t
                    if trace is not None:
                        a.trace_dir.mkdir(parents=True, exist_ok=True)
                        safe = hashlib.sha256(method.encode()).hexdigest()[:12]
                        path = a.trace_dir / ('%s_%d_%d_%d_%s.json' % (suite, task, init, a.key, safe))
                        trace.update(method=method, suite=suite, task=task, init=init, key=a.key, summary=r)
                        tmp = path.with_suffix('.tmp')
                        tmp.write_text(json.dumps(trace, allow_nan=False))
                        tmp.replace(path)
                    w.writerow(dict(r, method=method, suite=suite, task=task, init=init, key=a.key, speeds=' '.join('%g' % d['rate'] for d in rt.decisions),
                                    seconds=round(elapsed, 1))); f.flush()
                    print(method, suite, task, init, 'success' if r['success'] else 'fail', r['steps'], flush=True)
                env.close()


if __name__ == '__main__':
    main()
