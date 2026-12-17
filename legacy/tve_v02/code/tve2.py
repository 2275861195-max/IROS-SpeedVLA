"""TVE v0.2, LIBERO 20 Hz. Only executed flips start a new segment."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np

from freespeed import cosine_inconsistency
from p1_rules import EPS, P1Executor, RATE
from provenance import sha256_json

RATES = {
    r: coverage for r, coverage in (RATE[k] for k in ("e2p0", "e2p5", "e3p0", "e4p0"))
}
CANDIDATES = (2.0, 2.5)
REFERENCE = 3.0
MODES = ("action", "physical", "combined")
PHYSICAL_FIELDS = (
    "x",
    "y",
    "z",
    "qx",
    "qy",
    "qz",
    "qw",
    "err_x",
    "err_y",
    "err_z",
    "err_norm",
    "width",
    "delta_width",
)


def physical_state(position, quaternion, goal, width, previous_width):
    """Pre-action observation in metres, xyzw, and previous OSC position target."""
    position, quaternion, goal = (
        np.asarray(v, dtype=float) for v in (position, quaternion, goal)
    )
    if (
        position.shape != (3,)
        or quaternion.shape != (4,)
        or goal.shape != (3,)
        or previous_width is None
    ):
        raise ValueError("incomplete pre-action state")
    error = goal - position
    values = np.array(
        [
            *position,
            *quaternion,
            *error,
            np.linalg.norm(error),
            width,
            width - previous_width,
        ],
        dtype=float,
    )
    if not np.isfinite(values).all() or not np.isclose(
        np.linalg.norm(quaternion), 1, atol=1e-3
    ):
        raise ValueError("invalid pre-action state")
    return dict(zip(PHYSICAL_FIELDS, values.tolist(), strict=True))


def inputs(action, physical, mode):
    if mode == "action":
        return action
    if mode not in MODES or not physical or set(physical) != set(PHYSICAL_FIELDS):
        raise ValueError("expected complete physical features for " + mode)
    values = [physical[k] for k in PHYSICAL_FIELDS]
    if not np.isfinite(values).all():
        raise ValueError("non-finite physical features")
    return values if mode == "physical" else action + values


def features(raw, cursor, closed, history):
    future = raw[int(cursor) :]
    return [
        float(closed),
        cursor,
        float(np.mean(future[:, 6] > 0)),
        cosine_inconsistency(raw),
        *np.linalg.norm(future[:, :6], axis=0).tolist(),
        *future[:, :6].sum(axis=0).tolist(),
        len(history),
        *np.asarray(history).reshape(-1, 7)[:, :6].sum(axis=0).tolist(),
    ]


def predict(head, x):
    z = (np.asarray(x) - head["mean"]) / head["scale"]
    return float(z @ head["coef"] + head["bias"])


def choose(model, x, cost):
    best, rate = 0.0, REFERENCE
    scores = []
    for candidate in CANDIDATES:
        heads = model["heads"][str(candidate)]
        gain = predict(heads["success"], x)
        joint = float(np.clip(predict(heads["joint"], x), 0.0, 1.0))
        seconds = predict(heads["seconds"], x)
        score = gain - cost * joint * seconds
        if not np.isfinite([gain, joint, seconds, score]).all():
            raise ValueError("invalid TVE prediction")
        scores.append(
            dict(rate=candidate, gain=gain, joint=joint, seconds=seconds, score=score)
        )
        if score > best:
            best, rate = score, candidate
    return rate, scores


class SegmentExecutor(P1Executor):
    def __init__(
        self,
        *,
        close_window,
        open_window,
        open_rate=3.0,
        closed_rate=3.0,
        force=None,
        model=None,
        cost=None,
        coverage=None,
        record_physical=False,
    ):
        if os.getenv("PCR_MODEL") or int(os.getenv("PCR_OFFSET", "-1")) != -1:
            raise ValueError("disable v0.1 overrides for TVE v0.2")
        super().__init__("p1e")
        if any(type(w) is not int or w < 0 for w in (close_window, open_window)):
            raise ValueError("windows must be nonnegative source row counts")
        if (
            open_rate not in RATES
            or closed_rate not in RATES
            or coverage not in (None, 6, 9, 10)
        ):
            raise ValueError("invalid rates or coverage")
        if force is not None:
            index, rate = force
            if (
                type(index) is not int
                or index < 0
                or rate not in CANDIDATES
                or model is not None
            ):
                raise ValueError("invalid forced segment")
        if (force is not None or model is not None) and (open_rate, closed_rate) != (
            REFERENCE,
            REFERENCE,
        ):
            raise ValueError("paired labels and inference use 3x as reference")
        if model is not None:
            if cost is None or not np.isfinite(cost) or cost < 0:
                raise ValueError(
                    "specify nonnegative success probability cost per second"
                )
            if model.get("version") != "tve-0.2" or model["coverage"] != coverage:
                raise ValueError("incompatible model or query protocol")
        elif cost is not None:
            raise ValueError("cost requires model")
        self.mode = model.get("mode", "action") if model else "action"
        if self.mode not in MODES or type(record_physical) is not bool:
            raise ValueError("invalid input mode or record_physical")
        self.record_physical = record_physical or self.mode != "action"
        self.windows = [open_window, close_window]
        self.rates = [open_rate, closed_rate]
        self.force, self.model, self.cost = force, model, cost
        self.fixed_coverage = coverage
        self.pending = True
        self.decision = 0
        self.steps = 0
        self.events.append(
            dict(
                kind="tve_config",
                mode=self.mode,
                record_physical=self.record_physical,
                windows=self.windows,
                rates=self.rates,
                force=force,
                cost=cost,
                coverage=coverage,
                model_sha256=sha256_json(model) if model is not None else None,
                code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            )
        )

    @classmethod
    def from_env(cls):
        path = Path(os.environ["TVE_CONFIG"])
        cfg = json.loads(path.read_text())
        if "model" in cfg:
            cfg["model"] = json.loads((path.parent / cfg["model"]).read_text())
        return cls(**cfg)

    @property
    def decision_due(self):
        return self.pending and self.e_left <= EPS

    @property
    def needs_physical(self):
        return self.record_physical and self.decision_due

    def next_step(self, executed_sign, physical=None):
        if self.decision_due:
            if self.record_physical and physical is None:
                raise ValueError("missing pre-action physical state")
            closed = bool(executed_sign > 0)
            x = features(self.raw, self.u, closed, self.history)
            rate, scores = self.rates[closed], []
            if self.force is not None and self.force[0] == self.decision:
                rate = self.force[1]
            elif self.model is not None:
                rate, scores = choose(
                    self.model, inputs(x, physical, self.mode), self.cost
                )
            self.base = rate
            self.events.append(
                dict(
                    kind="tve_decision",
                    index=self.decision,
                    step=self.steps,
                    chunk=self.chunk,
                    cursor=self.u,
                    rate=rate,
                    x=x,
                    physical=physical,
                    scores=scores,
                )
            )
            self.decision += 1
            self.pending = False
        # Never truncate or reopen a prefix already consumed in part.
        if self.u == 0:
            self.coverage = self.fixed_coverage or RATES[self.base]
            self.events.append(
                dict(kind="tve_prefix", chunk=self.chunk, coverage=self.coverage)
            )
        return super().next_step(executed_sign)

    def after_step(self, step, switched, new_sign):
        self.steps += 1
        if switched:
            self.base = self.rates[int(new_sign > 0)]
            self.e_window = self.windows[int(new_sign > 0)]
            self.pending = True
            self.events.append(
                dict(kind="tve_window", step=self.steps, rows=self.e_window)
            )
        return super().after_step(step, switched, new_sign)
