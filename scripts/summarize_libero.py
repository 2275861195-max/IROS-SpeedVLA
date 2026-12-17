"""Table of SR, dSR and realized speedup from result files.   python scripts/summarize_libero.py results/*.csv"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src'))
from pcr.metrics import compare, load

ci = lambda d, k, f: ' [%s, %s]' % tuple(f % x for x in d[k]) if k in d else ''
print('%-16s %6s %6s  %-22s %-20s %-8s %s' % ('method', 'pairs', 'SR', 'dSR (points)', 'RS', 'RS_task', 'extra rows'))
for d in compare(load(sys.argv[1:])):
    print('%-16s %6d %6.1f  %-22s %-20s %-8s %.1f%%' % (d['method'], d['pairs'], d['SR'], '%+.1f' % d['dSR'] + ci(d, 'dSR_ci', '%.1f'),
                                                      '%.2f' % d['RS'] + ci(d, 'RS_ci', '%.2f'), '%.2f' % d['RS_task'], d['extra']))
    if d['unpaired']:
        print('  note: %d episodes of %s have no native run on the same start and were left out' % (d['unpaired'], d['method']))
