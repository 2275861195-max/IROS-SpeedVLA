"""Paired metrics of a method against native speed, on the same starts.

  SR       successes / episodes                     dSR  SR - native SR, percentage points
  RS       realized speedup on starts where BOTH succeed: sum of native steps / sum of method steps
  RS_task  the same ratio within each task, then the mean over tasks
  extra    chunk rows the policy used / rows used at native speed - 1, same starts as RS
Intervals: 95 %, whole tasks resampled."""
import csv

import numpy as np

KEY = ('suite', 'task', 'init', 'key')


def load(paths):
    rows = []
    for p in paths:
        with open(p) as f:
            rows += list(csv.DictReader(f))
    return rows


def _stats(a):
    """a: array (n, 6) of task number, native success, success, native steps, steps, rows"""
    c = a[(a[:, 1] > 0) & (a[:, 2] > 0)]
    if not len(c):
        return [100 * a[:, 2].mean(), 100 * (a[:, 2].mean() - a[:, 1].mean()), np.nan, np.nan, np.nan]
    t = [c[c[:, 0] == k] for k in np.unique(c[:, 0])]
    return [100 * a[:, 2].mean(), 100 * (a[:, 2].mean() - a[:, 1].mean()), c[:, 3].sum() / c[:, 4].sum(),
            float(np.mean([x[:, 3].sum() / x[:, 4].sum() for x in t])), 100 * (c[:, 5].sum() / c[:, 3].sum() - 1)]


def compare(rows, native='native', boot=2000, seed=0):
    """rows: episode dicts (method, suite, task, init, key, success, steps, rows). Returns one dict per method, native first."""
    by = {}
    for r in rows:
        k = tuple(str(r[x]) for x in KEY)
        if k in by.setdefault(r['method'], {}):
            raise ValueError('episode listed twice: %s %s' % (r['method'], k))
        by[r['method']][k] = (int(float(r['success'])), float(r['steps']), float(r['rows']))
    if native not in by:
        raise ValueError('no %r episodes to compare with' % native)
    n0, rng, out = by[native], np.random.default_rng(seed), []
    for m, e in by.items():
        keys = sorted(set(e) & set(n0))
        tasks = {t: i for i, t in enumerate(sorted({k[:2] for k in keys}))}
        a = np.array([[tasks[k[:2]], n0[k][0], e[k][0], n0[k][1], e[k][1], e[k][2]] for k in keys], dtype=float)
        s = _stats(a); d = dict(method=m, pairs=len(keys), unpaired=len(e) - len(keys), tasks=len(tasks), SR=s[0], dSR=s[1], RS=s[2], RS_task=s[3], extra=s[4])
        if m != native and len(tasks) > 1:
            groups = [a[a[:, 0] == i] for i in range(len(tasks))]
            b = np.array([_stats(np.vstack([np.column_stack([np.full(len(groups[j]), n), groups[j][:, 1:]]) for n, j in enumerate(rng.integers(0, len(groups), len(groups)))])) for _ in range(boot)])
            lo, hi = np.nanpercentile(b, [2.5, 97.5], axis=0); d.update(dSR_ci=(lo[1], hi[1]), RS_ci=(lo[2], hi[2]))
        out.append(d)
    return sorted(out, key=lambda d: (d['method'] != native, d['method']))
