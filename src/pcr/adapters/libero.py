"""LIBERO side of the evaluation, shared by every policy. The settings below are those of all our LIBERO results; keep them.

  env      OffScreenRenderEnv, 256 x 256 cameras, env.seed(7), OSC_POSE delta control at 20 Hz
  settle   10 dummy steps ([0]*6 + [-1]) after set_init_state
  limits   active steps after settling, the same for every method: spatial 220, object 280, goal 300, libero_10 520
  range    the controller's input and output range x4 for EVERY method, native included (executor_limits.py), set after every reset.
           Without it more than half of the 3x steps are clipped.
  gripper  +1 closes, -1 opens; the sign before the first active step is -1"""
import hashlib
import math
import os

import numpy as np

from ..tve import physical_state
from .executor_limits import configure_executor

MAX_STEPS = {'libero_spatial': 220, 'libero_object': 280, 'libero_goal': 300, 'libero_10': 520}
SETTLE_STEPS = 10
DUMMY = [0.0] * 6 + [-1.0]


def open_task(suite, task_id):
    """-> env, initial states, instruction"""
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    b = benchmark.get_benchmark_dict()[suite]()
    task = b.get_task(task_id)
    env = OffScreenRenderEnv(bddl_file_name=os.path.join(get_libero_path('bddl_files'), task.problem_folder, task.bddl_file),
                             camera_heights=256, camera_widths=256)
    env.seed(7)
    return env, b.get_task_init_states(task_id), str(task.language)


def _width(obs):
    q = obs['robot0_gripper_qpos']
    return float(q[0] - q[1])


def _digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]


def run_episode(env, suite, init_state, retimer, get_chunk, trace=None):
    """get_chunk(obs, query index) -> (H, 7) chunk in LIBERO's action convention. The simulator waits while the policy runs.
    trace: a dict to fill with one hash per chunk received ('chunks') and one per simulator state after each step ('states')."""
    env.reset()
    obs = env.set_init_state(init_state)
    configure_executor(env, 'B', 'normal')
    for _ in range(SETTLE_STEPS):
        last = obs
        obs, _, done, _ = env.step(DUMMY)
        if done:
            raise RuntimeError('success during settling')
    rows, steps, done, hand = 0.0, 0, False, retimer.tve is not None and retimer.tve.needs_physical
    if trace is not None:
        trace.update(chunks=[], states=[])
    while steps < MAX_STEPS[suite] and not done:
        if retimer.needs_query():
            chunk = get_chunk(obs, retimer.chunks)
            retimer.new_chunk(chunk)
            if trace is not None:
                trace['chunks'].append(_digest(chunk))
        state = physical_state(obs['robot0_eef_pos'], obs['robot0_eef_quat'], env.robots[0].controller.goal_pos, _width(obs), _width(last)) \
            if hand and retimer.decision_due else None
        r = retimer.step(state)
        last = obs
        obs, _, done, _ = env.step(r.action.tolist())
        retimer.executed(r.action[-1])
        if retimer.response is not None:
            retimer.response.observe(r.action, last['robot0_eef_pos'], obs['robot0_eef_pos'])
        rows += r.u1 - r.u0
        steps += 1
        if trace is not None:
            trace['states'].append(_digest(env.sim.get_state().flatten()))
    return dict(success=int(bool(done)), steps=steps, limit=MAX_STEPS[suite], rows=round(rows, 4), queries=retimer.chunks, flips=len(retimer.flips))


def _axis_angle(quat):
    q = np.array(quat, dtype=float)
    q[3] = min(max(q[3], -1.0), 1.0)
    den = math.sqrt(1.0 - q[3] * q[3])
    return np.zeros(3) if math.isclose(den, 0.0) else q[:3] * 2.0 * math.acos(q[3]) / den


def pi05_observation(obs, instruction):
    """Observation of openpi's LIBERO example: both images rotated by 180 degrees, padded to 224, uint8."""
    from openpi_client import image_tools
    img = lambda k: image_tools.convert_to_uint8(image_tools.resize_with_pad(np.ascontiguousarray(obs[k][::-1, ::-1]), 224, 224))
    state = np.concatenate((obs['robot0_eef_pos'], _axis_angle(obs['robot0_eef_quat']), obs['robot0_gripper_qpos']))
    return {'observation/image': img('agentview_image'), 'observation/wrist_image': img('robot0_eye_in_hand_image'),
            'observation/state': state, 'prompt': instruction}
