"""FULLBENCH_PREREG_PART3: FreeSpeed† at integer rho = 4 (not in the paper; extrapolated, same formula).

freespeed.py (frozen, sha256 ef3dbb9c…) accepts rho 2 and 3 only and is left unchanged. This applies its
rule literally at rho = 4: keep every rho-th of the first H = 8 actions (indices 0, 4), scale the arm
dimensions by 1 + (0.9 rho - 1) exp(-50 s), s = max cosine inconsistency of the 8-step translation prefix.
For rho in (2, 3) it returns exactly freespeed.freespeed (unit-tested).
"""

import math

import numpy as np

from freespeed import _prefix, cosine_inconsistency


def freespeed_rho(action_chunk, rho):
    if rho not in (2, 3, 4):
        raise ValueError("rho must be 2, 3 or 4")
    actions = _prefix(action_chunk)
    retained = np.arange(0, 8, rho)
    if len(retained) != round(8 / rho):
        raise ValueError("resampled action count differs from round(H/rho)")
    score = cosine_inconsistency(action_chunk)
    factor = 1.0 + (0.9 * rho - 1.0) * math.exp(-50.0 * score)
    output = actions[retained].copy()
    output[:, :6] *= factor
    return output, score, factor, retained.tolist()
