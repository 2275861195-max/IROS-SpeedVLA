"""Train TVE (module 2) on the pairs of scripts/tve_collect.py.  CPU, seconds.

  python scripts/tve_train.py data/tve/*.jsonl --mode action --out runs/tve/action.json

First it prints whether the learned choice beats fixed speeds on starts left out of the fit (5 parts). If no TVE line gives more success for the
same extra time than the fixed lines, do not spend GPU time on it.  Then it fits on all pairs and writes the model.
Use it with   run_libero.py --methods tve@runs/tve/action.json:0.01   (0.01 = cost, to be fixed on development tasks)."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src'))
from pcr.tve import MODES, cross_check, fit


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('files', nargs='+'); ap.add_argument('--mode', choices=MODES, default='action'); ap.add_argument('--out', required=True)
    a = ap.parse_args(); pairs = [json.loads(line) for name in a.files for line in open(name)]
    if Path(a.out).exists():
        sys.exit('%s exists already; models are never overwritten' % a.out)
    print('%d segments, %d starts. Per segment, against 3x:' % (len(pairs), len({tuple(p['start'][:3]) for p in pairs})))
    print('%-22s %16s %16s' % ('', 'success, points', 'extra seconds'))
    for name, gain, seconds in cross_check(pairs, a.mode):
        print('%-22s %+16.2f %+16.3f' % (name, gain, seconds))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True); Path(a.out).write_text(json.dumps(fit(pairs, a.mode)))
    print('wrote', a.out)


if __name__ == '__main__':
    main()
