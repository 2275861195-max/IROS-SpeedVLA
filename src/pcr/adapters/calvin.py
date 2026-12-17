"""Wrap a chunk policy for CALVIN's official evaluation (model.reset() before every subtask, model.step(obs, goal) every control step).

Facts checked in the official calvin_env (calvin_env/robot/robot.py, conf/): 30 Hz; relative actions are scaled by 0.02 m / 0.05 rad and
added to the previous TARGET (use_target_pose: true), euler angles included, without clipping; gripper +1 opens, -1 closes, nothing else
is accepted.  So merged rows keep the full displacement.  If your own policy wrapper clips actions to [-1, 1], lift that clip for every
method, native included, or 2x and above is partly lost.

windows: rows at 1x after a flip. Do not reuse LIBERO's 11 rows blindly: CALVIN's gripper needs about 3 steps (0.1 s), LIBERO's about 10
(0.5 s); both measured without an object. Compare 4 rows with 11."""
import numpy as np

from ..methods import make_retimer


class RetimedCalvinModel:
    def __init__(self, get_chunk, method, native_rows, H_used, windows=(4, 4)):
        """get_chunk(obs, goal) -> (>= H_used, 7) relative actions.  method: native, uniform@2, pcr@2 or tve@2/3 (use `windows`), fw11@2 (11 rows)."""
        self.get_chunk, self.method, self.windows = get_chunk, method, windows
        self.kw = dict(native_rows=native_rows, H_used=H_used, close_sign=-1.0, action='delta')
        self.rt = None
        self.steps = self.queries = 0

    def reset(self):
        self.rt = None

    def step(self, obs, goal):
        if self.rt is None:                                  # robot_obs[14] is the last gripper command
            sign = 1.0 if float(np.asarray(obs['robot_obs']).reshape(-1)[14]) > 0 else -1.0
            self.rt = make_retimer(self.method, windows=self.windows, initial_sign=sign, **self.kw)
        if self.rt.needs_query():
            chunk = np.array(self.get_chunk(obs, goal), dtype=np.float64)
            chunk[:, 6] = np.where(chunk[:, 6] > 0, 1.0, -1.0)
            self.rt.new_chunk(chunk)
            self.queries += 1
        a = self.rt.step().action
        self.rt.executed(a[6])                               # calvin_env executes exactly this command
        self.steps += 1
        return a
