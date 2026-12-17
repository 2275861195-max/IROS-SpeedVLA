"""FreeSpeed† H=8 paper-based local reimplementation."""

import math

import numpy as np


def _prefix(action_chunk):
    actions = np.asarray(action_chunk, dtype=np.float32)
    if actions.shape != (10, 7) or not np.isfinite(actions).all():
        raise ValueError("expected finite (10,7) action chunk")
    return actions[:8]


def reference(action_chunk):
    return _prefix(action_chunk).copy()


def cosine_inconsistency(action_chunk):
    translation = _prefix(action_chunk)[:, :3].astype(np.float64)
    left, right = translation[:-1], translation[1:]
    numerator = np.sum(left * right, axis=1)
    denominator = np.linalg.norm(left, axis=1) * np.linalg.norm(right, axis=1) + 1e-8
    return float(np.max(1.0 - np.clip(numerator / denominator, -1.0, 1.0)))


def freespeed(action_chunk, rho):
    if rho not in (2, 3):
        raise ValueError("only integer 2x and 3x are preregistered")
    actions = _prefix(action_chunk)
    retained = np.arange(0, 8, rho)
    if len(retained) != round(8 / rho):
        raise ValueError("resampled action count differs from round(H/rho)")
    score = cosine_inconsistency(action_chunk)
    factor = 1.0 + (0.9 * rho - 1.0) * math.exp(-50.0 * score)
    output = actions[retained].copy()
    output[:, :6] *= factor
    return output, score, factor, retained.tolist()


def vanilla_2x(action_chunk):
    actions = _prefix(action_chunk)
    output = actions[[0, 2, 4, 6]].copy()
    output[:, :6] = actions[:, :6].astype(np.float64).reshape(4, 2, 6).sum(axis=1)
    return output
