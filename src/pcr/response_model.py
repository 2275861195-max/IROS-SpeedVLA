"""Small causal translational response model; experimental, NumPy only."""
from collections import deque
import numpy as np


class ResponseModel:
    """Fit y_t = alpha*y_prev + beta*applied_t after observing y_t.

    All vectors use the same calibrated units; caller owns gating and reset.
    A rejected fit clears parameters, so no stale model is used implicitly.
    """
    def __init__(self, window=32, min_samples=8, ridge=1e-3,
                 max_condition=100.0, max_rmse=0.15):
        if (not 2 <= min_samples <= window or ridge <= 0 or
                max_condition < 1 or max_rmse <= 0):
            raise ValueError("invalid model configuration")
        self.data = deque(maxlen=window)
        self.min_samples = min_samples
        self.ridge = ridge
        self.max_condition = max_condition
        self.max_rmse = max_rmse
        self.reset()

    def reset(self):
        self.data.clear()
        self.prev = None
        self.params = None
        self.rmse = None
        self.condition = None

    @staticmethod
    def _vec(x):
        x = np.asarray(x, dtype=np.float64)
        if x.shape != (3,) or not np.isfinite(x).all():
            raise ValueError("expected finite translational 3-vector")
        return x

    def observe(self, applied, response, eligible=True):
        """Call once AFTER each real step; ineligible samples are not fitted."""
        c, y = self._vec(applied), self._vec(response)
        if not eligible:
            self.reset()
            return False
        if self.prev is not None:
            self.data.append((self.prev.copy(), c.copy(), y.copy()))
        self.prev = y.copy()
        self.params = self.rmse = self.condition = None
        if len(self.data) < self.min_samples:
            return False
        X = np.concatenate([np.column_stack((p, u)) for p, u, _ in self.data])
        target = np.concatenate([v for _, _, v in self.data])
        singular = np.linalg.svd(X, compute_uv=False)
        if singular[-1] <= 1e-9:
            return False
        self.condition = float(singular[0] / singular[-1])
        if self.condition > self.max_condition:
            return False
        theta = np.linalg.solve(X.T @ X + self.ridge * np.eye(2), X.T @ target)
        alpha, beta = map(float, theta)
        self.rmse = float(np.sqrt(np.mean((X @ theta - target)**2)))
        if not (0 <= alpha < 1 and 0 < beta <= 2 and self.rmse <= self.max_rmse):
            return False
        self.params = (alpha, beta)
        return True

    def predict(self, applied):
        c = self._vec(applied)
        if self.params is None or self.prev is None:
            return None
        alpha, beta = self.params
        return alpha * self.prev + beta * c
