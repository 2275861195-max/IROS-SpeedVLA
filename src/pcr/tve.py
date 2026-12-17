"""MODULE 2, TVE (time value estimator): how fast to go BETWEEN gripper windows. Port of TVE v0.2 (legacy/tve_v02), step for step.

Where it acts: an episode is cut into segments by the executed gripper flips. On the first step of a segment that is outside the window
it picks one speed, which holds until the next flip. It never shortens a window, never changes the gripper command.

Two ways to pick the speed
  fixed   : one speed for segments with an open gripper (usually reaching), one for segments with a closed gripper (usually carrying).
            No training.  TVE(open_rate=3, closed_rate=2)
  learned : 3x is the reference. For 2x and 2.5x three ridge regressions predict, against 3x for this segment only,
              gain     change of the success probability of the episode
              joint    probability that both versions succeed
              seconds  extra seconds when both succeed
            It takes the candidate with the largest  gain - cost * joint * seconds  if that is above 0, otherwise 3x.
            cost = how much success probability one second is worth; to be fixed on development tasks.
            TVE(model=json.load(...), cost=0.01).  THERE ARE NO TRAINED WEIGHTS YET (docs/TVE.md).

Inputs: the rest of the current chunk, the cursor, open / closed, the last 8 actions sent ("action", 23 numbers); or the state of the
hand before the step ("physical", 13); or both ("combined", 36). No images, no object positions, no task id."""
from collections import Counter

import numpy as np

REFERENCE, CANDIDATES = 3.0, (2.0, 2.5)
MODES = ('action', 'physical', 'combined')
PHYSICAL = ('x', 'y', 'z', 'qx', 'qy', 'qz', 'qw', 'err_x', 'err_y', 'err_z', 'err_norm', 'width', 'delta_width')


def cosine_inconsistency(chunk):
    """Largest direction change between neighbouring translation rows among the first 8 rows (measure of FreeSpeed, arXiv 2610.05734)."""
    t = np.asarray(chunk, dtype=np.float32)[:8, :3].astype(np.float64)
    a, b = t[:-1], t[1:]
    c = np.sum(a * b, axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-8)
    return float(np.max(1.0 - np.clip(c, -1.0, 1.0)))


def features(raw, cursor, closed, history, g=6, close_sign=1.0):
    """raw (H, 7): six arm columns, then the gripper in column g = 6."""
    rest = raw[int(cursor):]
    h = np.asarray(history, dtype=np.float64).reshape(-1, raw.shape[1])
    return [float(closed), float(cursor), float(np.mean(rest[:, g] * close_sign > 0)), cosine_inconsistency(raw),
            *np.linalg.norm(rest[:, :6], axis=0).tolist(), *rest[:, :6].sum(axis=0).tolist(), len(history), *h[:, :6].sum(axis=0).tolist()]


def physical_state(position, quaternion, goal, width, previous_width):
    """State of the hand before the step: metres, quaternion xyzw, `goal` = position target the controller was given last,
    width = distance between the fingers now and one step earlier."""
    position, quaternion, goal = (np.asarray(v, dtype=float) for v in (position, quaternion, goal))
    if position.shape != (3,) or quaternion.shape != (4,) or goal.shape != (3,) or previous_width is None:
        raise ValueError('incomplete state of the hand')
    err = goal - position
    v = np.array([*position, *quaternion, *err, np.linalg.norm(err), width, width - previous_width], dtype=float)
    if not np.isfinite(v).all() or abs(np.linalg.norm(quaternion) - 1) > 1e-3:
        raise ValueError('invalid state of the hand')
    return dict(zip(PHYSICAL, v.tolist()))


def inputs(x, physical, mode):
    if mode == 'action':
        return list(x)
    if mode not in MODES or not physical or set(physical) != set(PHYSICAL):
        raise ValueError('mode %r needs the state of the hand (physical_state)' % mode)
    p = [physical[k] for k in PHYSICAL]
    return p if mode == 'physical' else list(x) + p


def predict(head, x):
    return float((np.asarray(x) - head['mean']) / head['scale'] @ np.asarray(head['coef']) + head['bias'])


class TVE:
    """open_rate / closed_rate: fixed speeds.  model + cost: learned choice (both rates must then stay at 3).
    rows: use this many rows of every chunk instead of s * floor(H / s).  force: (decision number, speed), one segment at another speed, for
    collecting training pairs.  record_physical: ask for the state of the hand at every decision although the choice does not need it."""

    def __init__(self, open_rate=REFERENCE, closed_rate=REFERENCE, model=None, cost=None, rows=None, force=None, record_physical=False):
        if min(open_rate, closed_rate) < 1:
            raise ValueError('speeds start at 1')
        if (model is not None or force is not None) and (open_rate, closed_rate) != (REFERENCE, REFERENCE):
            raise ValueError('a model, or a forced segment, is defined against 3x')
        if model is not None:
            if force is not None or cost is None or not np.isfinite(cost) or cost < 0:
                raise ValueError('a model needs cost >= 0 (success probability per second) and no forced segment')
            if model.get('version') != 'tve-0.2' or model['coverage'] != rows or model.get('mode', 'action') not in MODES:
                raise ValueError('this model was trained for another version or another number of rows per query')
        elif cost is not None:
            raise ValueError('cost belongs to a model')
        if force is not None and (type(force[0]) is not int or force[0] < 0 or force[1] not in CANDIDATES):
            raise ValueError('force is (decision number, 2 or 2.5)')
        self.rates = float(open_rate), float(closed_rate)
        self.model, self.cost, self.rows, self.force = model, cost, rows, force
        self.mode = model.get('mode', 'action') if model else 'action'
        self.needs_physical = bool(record_physical or self.mode != 'action')

    def default(self, closed):
        return self.rates[int(closed)]

    def decide(self, index, raw, u, closed, history, g=6, close_sign=1.0, physical=None):
        """-> dict(index, cursor, rate, x, physical, scores)"""
        if self.needs_physical and physical is None:
            raise ValueError('this TVE needs step(physical=physical_state(...)) when decision_due')
        x = features(raw, u, closed, history, g, close_sign)
        rate, scores = self.default(closed), []
        if self.force is not None and self.force[0] == index:
            rate = float(self.force[1])
        elif self.model is not None:
            rate, scores = choose(self.model, inputs(x, physical, self.mode), self.cost)
        return dict(index=index, cursor=float(u), rate=rate, x=x, physical=physical, scores=scores)


def choose(model, x, cost):
    best, rate, scores = 0.0, REFERENCE, []
    for c in CANDIDATES:
        h = model['heads'][str(c)]
        gain, joint, seconds = predict(h['success'], x), float(np.clip(predict(h['joint'], x), 0.0, 1.0)), predict(h['seconds'], x)
        score = gain - cost * joint * seconds
        if not np.isfinite([gain, joint, seconds, score]).all():
            raise ValueError('invalid prediction')
        scores.append(dict(rate=c, gain=gain, joint=joint, seconds=seconds, score=score))
        if score > best:
            best, rate = score, c
    return rate, scores


# -------------------------------------------------------------------- training
def _ridge(x, y, w, strength=10.0):
    """Weighted ridge on standardised inputs; the intercept is the weighted mean."""
    if not len(y):
        raise ValueError('no pair where both succeeded: nothing to fit the extra time on')
    mean = np.average(x, axis=0, weights=w)
    scale = np.sqrt(np.average((x - mean) ** 2, axis=0, weights=w)); scale[scale < 1e-7] = 1
    z = (x - mean) / scale; bias = float(np.average(y, weights=w)); zt = z.T * w
    coef = np.linalg.solve(zt @ z + strength * np.eye(z.shape[1]), zt @ (y - bias))
    return dict(mean=mean.tolist(), scale=scale.tolist(), bias=bias, coef=coef.tolist())


def _start(p):
    """(suite, task, init): repeats with another policy seed belong to the same start."""
    return tuple(p['start'][:3])


def _weights(pairs):
    """Every start counts the same, however many segments it has."""
    n = Counter(map(_start, pairs))
    return np.array([1 / n[_start(p)] for p in pairs])


def fit(pairs, mode='action'):
    """pairs: one dict per decision, as scripts/tve_collect.py writes them:
    start [suite, task, init, key], index, x, physical, windows [W_open, W_close], rows, and '2.0' / '2.5': dict(gain -1 | 0 | 1, joint bool,
    seconds or None)."""
    if not pairs:
        raise ValueError('no pairs')
    if len({(tuple(p['windows']), p['rows']) for p in pairs}) > 1:
        raise ValueError('pairs from different windows or rows per query')
    if len({(tuple(p['start']), p['index']) for p in pairs}) < len(pairs):
        raise ValueError('a segment is listed twice')
    w = _weights(pairs); x = np.array([inputs(p['x'], p['physical'], mode) for p in pairs], dtype=float); heads = {}
    for c in CANDIDATES:
        y = [p[str(c)] for p in pairs]; both = np.array([bool(a['joint']) for a in y])
        heads[str(c)] = dict(success=_ridge(x, np.array([a['gain'] for a in y], float), w), joint=_ridge(x, both.astype(float), w),
                             seconds=_ridge(x[both], np.array([a['seconds'] for a in y if a['joint']], float), w[both]), joint_count=int(both.sum()))
    return dict(version='tve-0.2', mode=mode, coverage=pairs[0]['rows'], training_windows=list(pairs[0]['windows']),
                train_tasks=sorted({_start(p)[:2] for p in pairs}), starts=len(set(map(_start, pairs))), pairs_per_rate=len(pairs), heads=heads)


def worth(pairs, rates):
    """What a choice of speeds (one per pair) would have given on these pairs, per segment, against 3x:
    mean change of success in points, mean extra seconds where both succeeded. Starts weigh the same."""
    w = _weights(pairs); g = np.zeros(len(pairs)); t = np.zeros(len(pairs)); both = np.ones(len(pairs), bool)
    for i, (p, r) in enumerate(zip(pairs, rates)):
        if r != REFERENCE:
            a = p[str(float(r))]; g[i], both[i] = a['gain'], a['joint']; t[i] = a['seconds'] if a['joint'] else 0.0
    return 100 * float(np.average(g, weights=w)), float(np.average(t[both], weights=w[both])) if both.any() else float('nan')


def cross_check(pairs, mode='action', costs=(0.0, 0.005, 0.01, 0.02, 0.05), folds=5):
    """Does the learned choice beat fixed speeds on starts it was not trained on?  -> rows (name, gain in points, extra seconds)"""
    starts = sorted(set(map(_start, pairs))); order = np.random.default_rng(0).permutation(len(starts))
    fold = {starts[j]: i % folds for i, j in enumerate(order)}; k = [fold[_start(p)] for p in pairs]
    closed = [p['x'][0] > 0 for p in pairs]; out = []
    for name, r in (('open 2x, closed 3x', (2.0, 3.0)), ('open 3x, closed 2x', (3.0, 2.0)), ('2.5x everywhere', (2.5, 2.5)), ('2x everywhere', (2.0, 2.0))):
        out.append((name,) + worth(pairs, [r[int(c)] for c in closed]))
    models = [fit([p for p, a in zip(pairs, k) if a != f], mode) for f in range(folds)]
    for c in costs:
        out.append(('TVE, cost %g' % c,) + worth(pairs, [choose(models[a], inputs(p['x'], p['physical'], mode), c)[0] for p, a in zip(pairs, k)]))
    return out
