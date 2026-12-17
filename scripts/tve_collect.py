"""Training pairs for TVE (module 2): the same start again with ONE segment slowed down.  Read docs/TVE.md first: training is not recommended yet.

For every start: one reference run (3x, FW-11 windows), then, for every segment between two gripper flips and for 2x and 2.5x, one run in
which only that segment is slower.  K segments cost 1 + 2K episodes; our recorded FW-11 episodes have 3.3 segments, so about 8 episodes.

  python scripts/tve_collect.py --suites libero_goal --tasks 0-9 --inits 20-39 --port 8000 --out data/tve/goal.jsonl

Needs scripts/serve_pi05_seeded.py: both runs of a pair must be identical, state by state, up to the segment that differs. This is checked and
the script stops if it is not so.  One line per segment; finished starts are skipped when you run it again."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src'))
from pcr import TVE, make_retimer
from pcr.adapters.libero import MAX_STEPS, open_task, run_episode
from pcr.tve import CANDIDATES
from run_libero import connect, numbers, pi05_chunks, policy_seed

DT = 0.05
WINDOWS = (11, 11)                                          # rows after closing, after opening


def collect_start(run):
    """run(force) -> (result of run_episode, decisions, trace)"""
    ref, segments, t0 = run(None); out = []
    for d in segments:
        i, pair = d['index'], dict(index=d['index'], x=d['x'], physical=d['physical'], ref_success=ref['success'], ref_steps=ref['steps'])
        for c in CANDIDATES:
            alt, other, t = run((i, c))
            if t['chunks'][:d['chunk'] + 1] != t0['chunks'][:d['chunk'] + 1] or t['states'][:d['step']] != t0['states'][:d['step']] or \
                    len(other) <= i or other[:i] != segments[:i] or other[i] != dict(d, rate=c):
                raise RuntimeError('segment %d: the two runs differ before the segment starts. Is the server serve_pi05_seeded.py?' % i)
            both = bool(ref['success'] and alt['success'])
            pair[str(c)] = dict(gain=alt['success'] - ref['success'], joint=both, seconds=round((alt['steps'] - ref['steps']) * DT, 6) if both else None)
        out.append(pair)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--suites', nargs='+', default=list(MAX_STEPS), choices=list(MAX_STEPS)); ap.add_argument('--tasks', default='0-9')
    ap.add_argument('--inits', default='20-39'); ap.add_argument('--key', type=int, default=0); ap.add_argument('--host', default='localhost')
    ap.add_argument('--port', type=int, default=8000); ap.add_argument('--out', required=True)
    a = ap.parse_args()
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    done = {tuple(json.loads(line)['start']) for line in out.open()} if out.exists() else set()
    client = connect(a.host, a.port)
    with out.open('a') as f:
        for suite in a.suites:
            for task in numbers(a.tasks):
                todo = [i for i in numbers(a.inits) if (suite, task, i, a.key) not in done]
                if not todo:
                    continue
                env, states, text = open_task(suite, task)
                for init in todo:
                    def run(force):
                        rt = make_retimer('tve@3/3', windows=WINDOWS, tve=TVE(force=force, record_physical=True)); trace = {}
                        r = run_episode(env, suite, states[init], rt, pi05_chunks(client, text, policy_seed(suite, task, init, a.key)), trace)
                        return r, rt.decisions, trace

                    pairs = collect_start(run)
                    f.write(''.join(json.dumps(dict(p, start=[suite, task, init, a.key], windows=[WINDOWS[1], WINDOWS[0]], rows=None)) + '\n' for p in pairs)); f.flush()
                    print(suite, task, init, '%d segments, reference %s in %d steps' % (len(pairs), 'succeeded' if pairs[0]['ref_success'] else 'failed', pairs[0]['ref_steps']), flush=True)
                env.close()


if __name__ == '__main__':
    main()
