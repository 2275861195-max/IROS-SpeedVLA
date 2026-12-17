"""Causal second-order response identification and finite-horizon reconstruction.

Translation only, calibrated normalized delta commands. No oracle rollout.
This is a candidate, not the private Lag Matching implementation.
"""
from collections import deque
import numpy as np


class SecondOrderResponse:
    """Shared ARX(2,1): y_t = a1*y[t-1]+a2*y[t-2]+b*c_t.

    The estimate is fitted after execution; all parameters used at t are
    determined by observations through t-1. Windowed ridge, with rank,
    stability and residual checks; reject rather than silently extrapolate.
    """
    def __init__(self, window=48, minimum=12, ridge=1e-3,
                 condition_limit=200., residual_limit=.25):
        if not 3 <= minimum <= window or ridge <= 0:
            raise ValueError("invalid identification configuration")
        self.samples = deque(maxlen=window)
        self.minimum, self.ridge = minimum, ridge
        self.condition_limit, self.residual_limit = condition_limit, residual_limit
        self.reset()

    def reset(self):
        self.samples.clear()
        self.history = []
        self.theta = None
        self.diagnostics = {}

    @staticmethod
    def vec(x):
        x = np.asarray(x, dtype=np.float64)
        if x.shape != (3,) or not np.isfinite(x).all():
            raise ValueError("expected finite 3-vector")
        return x

    def observe(self, command, response, eligible=True):
        c, y = self.vec(command), self.vec(response)
        if not eligible:
            self.reset()
            return False
        if len(self.history) == 2:
            p, q = self.history
            self.samples.append((np.column_stack((p, q, c)), y.copy()))
        self.history = [y.copy()] + self.history[:1]
        self.theta = None
        self.diagnostics = {"samples": len(self.samples)}
        if len(self.samples) < self.minimum:
            return False
        X = np.concatenate([x for x, _ in self.samples])
        Y = np.concatenate([v for _, v in self.samples])
        sv = np.linalg.svd(X, compute_uv=False)
        cond = float(sv[0]/sv[-1]) if sv[-1] > 1e-9 else float("inf")
        self.diagnostics["condition"] = cond if np.isfinite(cond) else None
        if cond > self.condition_limit:
            return False
        theta = np.linalg.solve(X.T @ X + self.ridge*np.eye(3), X.T @ Y)
        a1, a2, b = theta
        radius = float(np.max(np.abs(np.roots([1., -a1, -a2]))))
        rmse = float(np.sqrt(np.mean((X@theta-Y)**2)))
        self.diagnostics.update(rmse=rmse, spectral_radius=radius, theta=theta.tolist())
        if not (radius < .98 and 0 < b <= 2 and rmse <= self.residual_limit):
            return False
        self.theta = theta
        return True


def response_map(theta, history, horizon):
    """y = G*c + d, with time along axis 0 and three independent channels."""
    a1, a2, b = np.asarray(theta, dtype=float)
    if horizon < 1 or len(history) != 2:
        raise ValueError("need horizon and two measured responses")
    p, q = map(SecondOrderResponse.vec, history)
    G, d = np.zeros((horizon, horizon)), np.zeros((horizon, 3))
    for i in range(horizon):
        G[i, i] = b
        if i >= 1:
            G[i] += a1*G[i-1]
        if i >= 2:
            G[i] += a2*G[i-2]
        d[i] = a1*(d[i-1] if i >= 1 else p) + a2*(d[i-2] if i >= 2 else (p if i == 1 else q))
    return G, d


def solve_preview(nominal, proposal, theta, history, previous_command,
                  limit=4., trust=1., tracking=1., terminal=3.,
                  regularization=.3, smoothness=.1, max_iter=500, tol=1e-7):
    """Convex box-constrained QP via projected gradient, no extra dependency.

    Track cumulative realized translation, not each command. The reference
    is the estimated DC gain times cumulative nominal commands, a causal
    proxy (not a measured counterfactual native trajectory).
    Return (candidate, diagnostics); on nonconvergence return common-clipped
    proposal. The optional trust radius bounds deviations from that proposal.
    """
    n, b = np.asarray(nominal, dtype=float), np.asarray(proposal, dtype=float)
    if n.ndim != 2 or n.shape[1] != 3 or n.shape != b.shape or len(n) < 1:
        raise ValueError("expected matched Kx3 arrays")
    if not np.isfinite(n).all() or not np.isfinite(b).all():
        raise ValueError("nonfinite commands")
    if min(limit, regularization, tol) <= 0 or min(trust, tracking, terminal, smoothness) < 0 or max_iter < 1:
        raise ValueError("invalid optimization parameters")
    prev = SecondOrderResponse.vec(previous_command)
    base = np.clip(b, -limit, limit)
    lo, hi = np.maximum(-limit, base-trust), np.minimum(limit, base+trust)
    a1, a2, gain = np.asarray(theta, dtype=float)
    if np.max(np.abs(np.roots([1., -a1, -a2]))) >= .98 or not 0 < gain <= 2:
        return base, {"converged": False, "reason": "unstable_response"}
    dc = gain/(1-a1-a2)
    G, d = response_map(theta, history, len(n))
    S = np.tril(np.ones((len(n), len(n))))
    A = S @ G
    target = dc*(S@n) - S@d
    w = np.full(len(n), tracking)
    w[-1] += terminal
    D = np.eye(len(n))
    if len(n) > 1:
        D[1:, :-1] -= np.eye(len(n)-1)
    boundary = np.zeros_like(n)
    boundary[0] = prev
    H = A.T@(w[:, None]*A) + regularization*np.eye(len(n)) + smoothness*D.T@D
    rhs = A.T@(w[:, None]*target) + regularization*base + smoothness*D.T@boundary
    step = 1./np.linalg.eigvalsh(H)[-1]
    z = base.copy()
    residual = float("inf")
    for i in range(max_iter):
        nxt = np.clip(z-step*(H@z-rhs), lo, hi)
        residual = float(np.max(np.abs(nxt-z))/step)
        z = nxt
        if residual <= tol:
            return z, {"converged": True, "iterations": i+1, "kkt_residual": residual, "dc_gain": float(dc)}
    return base, {"converged": False, "reason": "solver_limit", "kkt_residual": residual}
