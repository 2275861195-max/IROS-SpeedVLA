"""Exact separable box projection for a one-step response objective."""
import numpy as np


def reconstruct(proposal, desired=None, previous_response=None, params=None,
                lower=-4.0, upper=4.0, regularization=1.0,
                previous_command=None, max_change=None):
    """Return a translational candidate only; never changes cursor or gripper.

    With no response model, reduce to projection of the proposal.
    Caller must bypass this on protected steps and apply common limits.
    """
    b = np.asarray(proposal, dtype=np.float64)
    if b.shape != (3,) or not np.isfinite(b).all():
        raise ValueError("expected finite 3-vector")
    lo = np.broadcast_to(np.asarray(lower, dtype=float), b.shape).copy()
    hi = np.broadcast_to(np.asarray(upper, dtype=float), b.shape).copy()
    if not np.isfinite(lo).all() or not np.isfinite(hi).all():
        raise ValueError("nonfinite bounds")
    if max_change is not None:
        p = np.asarray(previous_command, dtype=float)
        d = np.broadcast_to(np.asarray(max_change, dtype=float), b.shape)
        if p.shape != b.shape or not np.isfinite(p).all() or not np.isfinite(d).all() or np.any(d < 0):
            raise ValueError("invalid rate bound")
        lo, hi = np.maximum(lo, p-d), np.minimum(hi, p+d)
    if np.any(lo > hi):
        raise ValueError("infeasible bounds")
    z = b
    if params is not None:
        alpha, beta = map(float, params)
        r, y = np.asarray(desired, dtype=float), np.asarray(previous_response, dtype=float)
        lam = float(regularization)
        if (r.shape != b.shape or y.shape != b.shape or not np.isfinite(r).all()
                or not np.isfinite(y).all() or not 0 <= alpha < 1
                or not 0 < beta <= 2 or not np.isfinite(lam) or lam <= 0):
            raise ValueError("invalid response objective")
        z = (beta*(r-alpha*y)+lam*b)/(beta*beta+lam)
    return np.clip(z, lo, hi)
