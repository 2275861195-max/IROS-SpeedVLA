"""LIBERO loop and CALVIN wrapper against small stand-in environments; seeds of the paper runs."""
import numpy as np

from pcr import make_retimer
from pcr.adapters import libero
from pcr.adapters.calvin import RetimedCalvinModel
from run_libero import numbers, policy_seed


class Env:
    """Succeeds at active step `good` (never if None)."""
    def __init__(self, good=None): self.good, self.n, self.log = good, 0, []
    def reset(self): pass
    def set_init_state(self, s): return {}
    def step(self, a):
        self.n += 1; self.log.append(a); k = self.n - libero.SETTLE_STEPS
        return {}, 0.0, self.good is not None and k >= self.good, {}


def chunk(g):
    c = np.full((10, 7), 0.1, np.float32); c[:, 6] = g
    return c


def test_libero_loop(monkeypatch):
    monkeypatch.setattr(libero, 'configure_executor', lambda *a: None)
    env = Env(good=8)
    r = libero.run_episode(env, 'libero_goal', None, make_retimer('fw11@3'), lambda obs, q: chunk(-1.0 if q == 0 else 1.0))
    # chunk 0: 3 steps at 3x; chunk 1: close at its first step (3 rows), then 1 row per step
    assert r['success'] == 1 and r['steps'] == 8 and r['rows'] == 9 + 3 + 4 and r['queries'] == 2 and r['flips'] == 1
    assert env.log[:10] == [libero.DUMMY] * 10 and np.allclose(env.log[10][:6], 0.3) and np.allclose(env.log[14][:6], 0.1)


def test_libero_failure_runs_to_the_limit(monkeypatch):
    monkeypatch.setattr(libero, 'configure_executor', lambda *a: None)
    r = libero.run_episode(Env(), 'libero_spatial', None, make_retimer('uniform@2'), lambda obs, q: chunk(-1.0))
    assert r['success'] == 0 and r['steps'] == r['limit'] == 220


def test_calvin_wrapper():
    obs = {'robot_obs': np.array([0.0] * 14 + [1.0])}                      # gripper open (+1) before the subtask
    m = RetimedCalvinModel(lambda o, g: chunk(1.0 if m.queries == 0 else -0.3), 'pcr@2', native_rows=5, H_used=10, windows=(4, 4))
    m.reset(); a = [m.step(obs, 'goal') for _ in range(12)]
    assert [x[6] for x in a] == [1.0] * 5 + [-1.0] * 7                     # commands are exactly +1 / -1; -1 closes
    assert np.allclose([x[0] for x in a], [0.2] * 6 + [0.1] * 4 + [0.2] * 2)   # 2x, then 4 rows at 1x after the close, then 2x
    m.reset(); m.step({'robot_obs': np.array([0.0] * 14 + [-1.0])}, 'goal')
    assert m.rt.flips == []                                                # a subtask that starts with a closed gripper opens no window


def test_seeds_are_those_of_the_paper_runs():
    assert [policy_seed('libero_10', 0, i) for i in (0, 10, 11)] == [883342150, 786464458, 1445847944]
    assert numbers('0-2,7') == [0, 1, 2, 7]
