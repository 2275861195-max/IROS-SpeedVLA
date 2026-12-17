"""Action-only local compression inside the first FW-11 close window."""

import json
from pathlib import Path

import numpy as np
from freespeed import cosine_inconsistency

from pcr_grid import OFFSETS
COVERAGE = {2: 10, 3: 9, 4: 8}


def eligible(raw, cursor, offset, rate):
    return (
        offset in OFFSETS
        and cursor + 2 <= COVERAGE[rate]
        and np.all(raw[cursor : cursor + 2, 6] > 0)
    )


def features(raw, cursor, offset, rate, history, mode):
    # The same vector is built from pre-action data online and in replay.
    grip = raw[:, 6] > 0
    x = [
        rate,
        offset,
        cursor,
        *[float(offset == j) for j in OFFSETS],
        *grip,
        *[float(offset == j) * (rate - 3) for j in OFFSETS],
    ]
    if mode in ("G+H", "A+H"):
        x.extend([len(history), sum(a[6] > 0 for a in history)])
    if mode in ("A", "A+H"):
        pair = raw[cursor : cursor + 2, :6]
        x.extend(
            [
                cosine_inconsistency(raw),
                *pair.sum(0),
                *np.abs(np.diff(pair, axis=0)[0]),
                *np.linalg.norm(raw[:, :6], axis=0),
            ]
        )
        if mode == "A+H":
            h = np.asarray(history)[:, :6]
            x.extend([*h.sum(0), *np.linalg.norm(h, axis=0), *np.abs(pair[0] - h[-1])])
    return np.asarray(x, dtype=float)


class ValueModel:
    def __init__(self, params):
        self.params = params

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text()))

    def predict(self, raw, cursor, offset, rate, history):
        p = self.params
        if rate not in p["rates"] or not eligible(raw, cursor, offset, rate):
            return None
        x = features(raw, cursor, offset, rate, history, p["mode"])
        gain, seconds = ((x - p["mean"]) / p["scale"]) @ p["weights"] + p["bias"]
        return dict(
            success_gain=float(gain),
            seconds_saved=float(seconds),
            compress=bool(gain >= 0 and seconds > 0),
        )
