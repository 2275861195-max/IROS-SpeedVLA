"""Causal ARX(1,2) physical response identification and finite-horizon convex QP.

Exact discrete representation of a second-order critically damped operational-space
controller (OSC) in normalized delta-command units:
    y_t = a * y_{t-1} + b0 * c_t + b1 * c_{t-1}

Key design properties:
- Prior-anchored online ridge regression (zero cold-start blind window when a
  calibrated prior is given; pure online mode supported via prior_theta=None).
- Saturation- and window-safe updates: ineligible steps break only the 1-step
  Markov link instead of clearing the historical sample buffer.
- Residual safety gate gamma_t in [0, 1] attenuates compensation under severe
  model mismatch (e.g., contact blocking or uncalibrated soft-arm mismatch).
- Scale-invariant convex QP matching a causal virtual native-pace physical
  reference under box limits and optional slew-rate (jump) bounds.

No oracle rollout, no future policy queries, and no private formulas.
"""
from collections import deque
import math
import numpy as np


def osc_arx12_prior(kp=150.0, dt=0.05):
    """Exact discrete ARX(1,2) parameters for a critically damped 2nd-order OSC."""
    if kp <= 0 or dt <= 0:
        raise ValueError("kp and dt must be positive")
    w = math.sqrt(float(kp))
    e = math.exp(-w * dt)
    b_p = 1.0 - (1.0 + w * dt) * e
    a_p_n = e
    b_v_n = (w * w) * (dt * dt) * e
    a_v = (1.0 - w * dt) * e
    b1 = a_p_n * b_v_n - a_v * b_p
    return np.array([a_v, b_p, b1], dtype=np.float64)


def _valid_arx12(theta):
    a, b0, b1 = map(float, theta)
    if not (np.isfinite(a) and np.isfinite(b0) and np.isfinite(b1)):
        return False
    if abs(a) >= 0.98 or not (0.02 <= b0 <= 2.0):
        return False
    dc = (b0 + b1) / (1.0 - a)
    return 0.02 < dc <= 2.5


def quat_rel_rotvec(quat_before, quat_after, frame="world"):
    """Relative SO(3) rotation vector (axis-angle, rad) from quat_before to quat_after.

    Expects robosuite/LIBERO [x, y, z, w] quaternion convention:
    - frame="world": left-multiplied delta (R_after = exp(rv) @ R_before),
      computed as q_rel = q_after * conj(q_before). Matches robosuite OSC_POSE.
    - frame="body": right-multiplied delta (R_after = R_before @ exp(rv)),
      computed as q_rel = conj(q_before) * q_after.
    """
    qb = np.asarray(quat_before, dtype=np.float64)
    qa = np.asarray(quat_after, dtype=np.float64)
    if qb.shape != (4,) or qa.shape != (4,) or not (np.isfinite(qb).all() and np.isfinite(qa).all()):
        raise ValueError("expected finite 4-vector quaternions [x, y, z, w]")
    nb, na = np.linalg.norm(qb), np.linalg.norm(qa)
    if nb < 1e-9 or na < 1e-9:
        raise ValueError("zero-norm quaternion")
    qb, qa = qb / nb, qa / na
    qb_inv = np.array([-qb[0], -qb[1], -qb[2], qb[3]], dtype=np.float64)
    if frame == "world":
        x1, y1, z1, w1 = qa
        x2, y2, z2, w2 = qb_inv
    elif frame == "body":
        x1, y1, z1, w1 = qb_inv
        x2, y2, z2, w2 = qa
    else:
        raise ValueError(f"unknown rotation frame: {frame!r} (expected 'world' or 'body')")
    qr = np.array([
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
    ], dtype=np.float64)
    if qr[3] < 0.0:
        qr = -qr
    v = qr[:3]
    sin_half = float(np.linalg.norm(v))
    if sin_half < 1e-12:
        return 2.0 * v
    angle = 2.0 * math.atan2(sin_half, min(max(float(qr[3]), -1.0), 1.0))
    return (angle / sin_half) * v


class SecondOrderResponse:
    """Shared-channel ARX(1,2): y_t = a*y_{t-1} + b0*c_t + b1*c_{t-1}.

    All parameters used at step t are determined strictly by observations
    through t-1 (and optional offline prior). Ineligible steps (e.g. saturated
    commands or contact windows) break the 1-step Markov link without wiping
    historical free-motion samples.
    """

    def __init__(self, window=48, minimum=12, ridge=1e-3, prior_theta=None,
                 prior_weight=0.02, condition_limit=200.0, residual_limit=0.25,
                 gate_free=0.25, gate_cutoff=0.75, gate_attack=0.65, gate_recover=0.25):
        if not 3 <= minimum <= window or ridge <= 0 or prior_weight < 0:
            raise ValueError("invalid identification configuration")
        if not (0.0 <= gate_free < gate_cutoff and 0.0 < gate_attack <= 1.0 and 0.0 < gate_recover <= 1.0):
            raise ValueError("invalid safety gate configuration")
        self.samples = deque(maxlen=window)
        self.minimum = int(minimum)
        self.ridge = float(ridge)
        self.prior_weight = float(prior_weight)
        self.condition_limit = float(condition_limit)
        self.residual_limit = float(residual_limit)
        self.gate_free = float(gate_free)
        self.gate_cutoff = float(gate_cutoff)
        self.gate_attack = float(gate_attack)
        self.gate_recover = float(gate_recover)
        if prior_theta is not None:
            pt = np.asarray(prior_theta, dtype=np.float64)
            if pt.shape != (3,) or not _valid_arx12(pt):
                raise ValueError("invalid ARX(1,2) prior_theta")
            self.prior_theta = pt.copy()
        else:
            self.prior_theta = None
        self.reset()

    def reset(self):
        self.samples.clear()
        self.last_y = np.zeros(3, dtype=np.float64)
        self.last_c = np.zeros(3, dtype=np.float64)
        self.has_prev = False
        self.has_prev_obs = False
        self.theta = self.prior_theta.copy() if self.prior_theta is not None else None
        self.gate = 1.0
        self.residual_ema = 0.0
        self.diagnostics = {
            "samples": 0,
            "gate": 1.0,
            "residual_ema": 0.0,
            "source": "prior" if self.theta is not None else "none",
            "theta": self.theta.tolist() if self.theta is not None else None,
        }

    @property
    def history(self):
        """Return [last_y, last_c] for trace compatibility."""
        return [self.last_y.copy(), self.last_c.copy()]

    @staticmethod
    def vec(x):
        x = np.asarray(x, dtype=np.float64)
        if x.shape != (3,) or not np.isfinite(x).all():
            raise ValueError("expected finite 3-vector")
        return x

    def predict(self, command):
        c = self.vec(command)
        if self.theta is None:
            return None
        a, b0, b1 = self.theta
        return a * self.last_y + b0 * c + b1 * self.last_c

    def observe(self, command, response, eligible=True, saturated=False, in_window=False, update_gate=True):
        c, y = self.vec(command), self.vec(response)
        pred_err = None
        rel_err = None
        response_ratio = None
        contact_suspected = False
        residual_spike = False
        dynamics_shift = False

        if self.theta is not None and self.has_prev_obs:
            a, b0, b1 = self.theta
            pred = a * self.last_y + b0 * c + b1 * self.last_c
            pred_norm = float(np.linalg.norm(pred))
            y_norm = float(np.linalg.norm(y))
            pred_err = float(np.linalg.norm(y - pred))
            if pred_norm > 0.03:
                rel_err = pred_err / (pred_norm + 0.02)
                response_ratio = y_norm / pred_norm
                residual_spike = bool(rel_err > 0.50)
                if not saturated:
                    if pred_norm > 0.04 and response_ratio < 0.20:
                        contact_suspected = True
                    elif 0.20 <= response_ratio <= 0.75 or response_ratio >= 1.35:
                        dynamics_shift = True
                if update_gate:
                    alpha_ema = self.gate_attack if rel_err > self.residual_ema else self.gate_recover
                    self.residual_ema = (1.0 - alpha_ema) * self.residual_ema + alpha_ema * rel_err
                    excess = max(0.0, self.residual_ema - self.gate_free)
                    self.gate = float(np.clip(1.0 - excess / (self.gate_cutoff - self.gate_free), 0.0, 1.0))

        regime_flags = {
            "saturated": bool(saturated),
            "in_window": bool(in_window),
            "contact_suspected": contact_suspected,
            "residual_spike": residual_spike,
            "dynamics_shift": dynamics_shift,
            "rel_err": rel_err,
            "response_ratio": response_ratio,
        }

        if (not eligible) or contact_suspected:
            # Break only the 1-step free-motion fit link; never discard historical samples or valid theta.
            self.last_y = y.copy()
            self.last_c = c.copy()
            self.has_prev = False
            self.has_prev_obs = True
            self.diagnostics.update(
                samples=len(self.samples),
                gate=self.gate,
                residual_ema=self.residual_ema,
                pred_err=pred_err,
                eligible=False,
                **regime_flags,
            )
            return self.theta is not None

        if self.has_prev:
            X_step = np.column_stack((self.last_y, c, self.last_c))
            self.samples.append((X_step, y.copy()))
        self.last_y = y.copy()
        self.last_c = c.copy()
        self.has_prev = True
        self.has_prev_obs = True

        self.diagnostics = {
            "samples": len(self.samples),
            "gate": self.gate,
            "residual_ema": self.residual_ema,
            "pred_err": pred_err,
            "eligible": True,
            "theta": self.theta.tolist() if self.theta is not None else None,
            **regime_flags,
        }
        if len(self.samples) < self.minimum:
            self.diagnostics["source"] = "prior" if self.theta is not None else "warming"
            return self.theta is not None

        X = np.concatenate([x for x, _ in self.samples], axis=0)
        Y = np.concatenate([v for _, v in self.samples], axis=0)
        sv = np.linalg.svd(X, compute_uv=False)
        cond = float(sv[0] / sv[-1]) if sv[-1] > 1e-9 else float("inf")
        self.diagnostics["condition"] = cond if np.isfinite(cond) else None
        if cond > self.condition_limit:
            self.diagnostics["fit_status"] = "ill_conditioned"
            if self.prior_theta is None:
                self.theta = None
            return self.theta is not None

        if self.prior_theta is not None:
            reg_w = max(self.ridge, self.prior_weight)
            lhs = X.T @ X + reg_w * np.eye(3)
            rhs = X.T @ Y + reg_w * self.prior_theta
        else:
            lhs = X.T @ X + self.ridge * np.eye(3)
            rhs = X.T @ Y
        theta = np.linalg.solve(lhs, rhs)
        rmse = float(np.sqrt(np.mean((X @ theta - Y) ** 2)))
        a, b0, b1 = map(float, theta)
        dc = (b0 + b1) / (1.0 - a) if abs(1.0 - a) > 1e-9 else float("inf")
        self.diagnostics.update(rmse=rmse, pole=abs(a), dc_gain=dc, candidate_theta=theta.tolist())

        if _valid_arx12(theta) and rmse <= self.residual_limit:
            self.theta = theta
            self.diagnostics["theta"] = theta.tolist()
            self.diagnostics["source"] = "online"
            self.diagnostics["fit_status"] = "accepted"
            return True

        self.diagnostics["fit_status"] = "rejected"
        if self.prior_theta is None:
            self.theta = None
        return self.theta is not None


def response_map(theta, y_prev, c_prev, horizon):
    """Exact lifted ARX(1,2) map: Y = G @ C + d, time along axis 0, 3 channels."""
    a, b0, b1 = map(float, theta)
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    yp = SecondOrderResponse.vec(y_prev)
    cp = SecondOrderResponse.vec(c_prev)
    G = np.zeros((horizon, horizon), dtype=np.float64)
    d = np.zeros((horizon, 3), dtype=np.float64)
    for i in range(horizon):
        G[i, i] = b0
        if i == 0:
            d[i] = a * yp + b1 * cp
        else:
            G[i, :i] = a * G[i - 1, :i]
            G[i, i - 1] += b1
            d[i] = a * d[i - 1]
    return G, d


def roll_native_step(theta, y_ref, c_ref, cum_fn, u0, u1):
    """Roll virtual native-pace (1x) ARX(1,2) response over source interval [u0, u1]."""
    a, b0, b1 = map(float, theta)
    yr = SecondOrderResponse.vec(y_ref).copy()
    cr = SecondOrderResponse.vec(c_ref).copy()
    cur = float(u0)
    disp = np.zeros(3, dtype=np.float64)
    while cur < u1 - 1e-9:
        nxt = min(cur + 1.0, float(u1))
        frac = nxt - cur
        if frac >= 1.0 - 1e-9:
            r = SecondOrderResponse.vec(cum_fn(nxt) - cum_fn(cur))
            yr = a * yr + b0 * r + b1 * cr
            cr = r
            disp += yr
        else:
            r_full = SecondOrderResponse.vec((cum_fn(nxt) - cum_fn(cur)) / frac)
            y_full = a * yr + b0 * r_full + b1 * cr
            disp += frac * y_full
            yr = (1.0 - frac) * yr + frac * y_full
            cr = (1.0 - frac) * cr + frac * r_full
        cur = nxt
    return disp, yr, cr


def solve_preview(ref_disps, proposal, theta, y_prev, c_prev, previous_command,
                  limit=4.0, trust=None, max_jump=None, tracking=1.0, terminal=3.0,
                  reg_rel=0.015, smooth_rel=0.02, max_iter=300, tol=1e-7):
    """Scale-invariant convex box- and jump-constrained QP via projected gradient.

    Tracks cumulative native-paced reference displacements S @ ref_disps while
    regularizing deviation from the clipped baseline proposal and step-to-step
    command changes relative to the tracking Hessian energy (scale-invariant
    across controller stiffnesses Kp).
    """
    r = np.asarray(ref_disps, dtype=np.float64)
    b = np.asarray(proposal, dtype=np.float64)
    if r.ndim != 2 or r.shape[1] != 3 or r.shape != b.shape or len(r) < 1:
        raise ValueError("expected matched Kx3 arrays")
    if not np.isfinite(r).all() or not np.isfinite(b).all():
        raise ValueError("nonfinite inputs")
    if min(limit, tol) <= 0 or min(tracking, terminal, reg_rel, smooth_rel) < 0 or max_iter < 1:
        raise ValueError("invalid optimization parameters")
    prev = SecondOrderResponse.vec(previous_command)
    base = np.clip(b, -limit, limit)
    if not _valid_arx12(theta):
        return base, {"converged": False, "reason": "unstable_response"}

    K = len(r)
    lo = np.full_like(base, -limit)
    hi = np.full_like(base, limit)
    if trust is not None:
        if trust < 0:
            raise ValueError("trust must be >= 0")
        lo = np.maximum(lo, base - trust)
        hi = np.minimum(hi, base + trust)
    if max_jump is not None:
        if max_jump < 0:
            raise ValueError("max_jump must be >= 0")
        lo[0] = np.maximum(lo[0], prev - max_jump)
        hi[0] = np.minimum(hi[0], prev + max_jump)
    if np.any(lo > hi + 1e-12):
        # Relax jump bound cleanly if trust & jump intersect emptily.
        lo = np.full_like(base, -limit)
        hi = np.full_like(base, limit)
        if max_jump is not None:
            lo[0] = np.maximum(lo[0], prev - max_jump)
            hi[0] = np.minimum(hi[0], prev + max_jump)

    G, d = response_map(theta, y_prev, c_prev, K)
    S = np.tril(np.ones((K, K), dtype=np.float64))
    A = S @ G
    target = S @ r - S @ d
    w = np.full(K, tracking, dtype=np.float64)
    w[-1] += terminal
    H_track = A.T @ (w[:, None] * A)
    h_scale = max(float(np.trace(H_track)) / K, 1e-6)
    lam = max(reg_rel * h_scale, 1e-8)
    mu = smooth_rel * h_scale

    D = np.eye(K, dtype=np.float64)
    if K > 1:
        D[1:, :-1] -= np.eye(K - 1, dtype=np.float64)
    boundary = np.zeros_like(base)
    boundary[0] = prev

    H = H_track + lam * np.eye(K) + mu * (D.T @ D)
    rhs = A.T @ (w[:, None] * target) + lam * base + mu * (D.T @ boundary)
    a, b0, b1 = map(float, theta)
    dc = (b0 + b1) / (1.0 - a)

    # Fast exact closed-form path when unconstrained optimum satisfies box/jump bounds.
    z_unc = np.linalg.solve(H, rhs)
    if np.all(z_unc >= lo - 1e-12) and np.all(z_unc <= hi + 1e-12):
        z_exact = np.clip(z_unc, lo, hi)
        return z_exact, {
            "converged": True,
            "iterations": 0,
            "kkt_residual": 0.0,
            "dc_gain": float(dc),
            "h_scale": h_scale,
        }

    # Nesterov-accelerated projected gradient (FISTA with adaptive restart) for active bounds.
    eig_max = float(np.linalg.eigvalsh(H)[-1])
    step = 1.0 / max(eig_max, 1e-12)
    z = np.clip(z_unc, lo, hi)
    y_acc = z.copy()
    t_acc = 1.0
    residual = float("inf")
    for i in range(max_iter):
        grad_y = H @ y_acc - rhs
        nxt = np.clip(y_acc - step * grad_y, lo, hi)
        grad_nxt = H @ nxt - rhs
        proj_step = np.clip(nxt - step * grad_nxt, lo, hi) - nxt
        residual = float(np.max(np.abs(proj_step)) / step)
        if residual <= tol:
            return nxt, {
                "converged": True,
                "iterations": i + 1,
                "kkt_residual": residual,
                "dc_gain": float(dc),
                "h_scale": h_scale,
            }
        # Adaptive gradient restart prevents oscillations on active box faces.
        if float(np.sum((y_acc - nxt) * (nxt - z))) > 0.0:
            t_acc = 1.0
            y_acc = nxt.copy()
        else:
            t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t_acc * t_acc))
            y_acc = nxt + ((t_acc - 1.0) / t_next) * (nxt - z)
            t_acc = t_next
        z = nxt
    return base, {"converged": False, "reason": "solver_limit", "kkt_residual": residual}
