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
import time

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
    response = getattr(retimer, 'response', None)
    detailed = trace is not None and trace.get('detailed', False)
    if trace is not None:
        trace.update(chunks=[], states=[])
    if detailed:
        trace['steps'] = []
        trace['queries'] = []
        trace['control_hz'] = 20.0
        trace['position_unit_m'] = response.unit if response is not None else .05
    while steps < MAX_STEPS[suite] and not done:
        if retimer.needs_query():
            query_t = time.perf_counter() if detailed else 0.
            chunk = get_chunk(obs, retimer.chunks)
            if detailed:
                trace['queries'].append(dict(query=retimer.chunks, step=steps, seconds=time.perf_counter()-query_t, raw_chunk=np.asarray(chunk).tolist()))
            retimer.new_chunk(chunk)
            if trace is not None:
                trace['chunks'].append(_digest(chunk))
        state = physical_state(obs['robot0_eef_pos'], obs['robot0_eef_quat'], env.robots[0].controller.goal_pos, _width(obs), _width(last)) \
            if hand and retimer.decision_due else None
        before = np.asarray(obs['robot0_eef_pos'], dtype=float).copy() if response is not None or detailed else None
        quat_before = np.asarray(obs['robot0_eef_quat'], dtype=float).copy() if response is not None or detailed else None
        if detailed:
            theta_before = response.model.theta.tolist() if response is not None and response.model.theta is not None else None
            history_before = [v.tolist() for v in response.model.history] if response is not None else []
            window_before = float(retimer.e_left)
        t_plan = time.perf_counter() if detailed else 0.
        r = retimer.step(state)
        plan_s = time.perf_counter()-t_plan if detailed else 0.
        last = obs
        env_t = time.perf_counter() if detailed else 0.
        obs, _, done, _ = env.step(r.action.tolist())
        env_s = time.perf_counter()-env_t if detailed else 0.
        retimer.executed(r.action[-1])
        t_fit = time.perf_counter() if detailed else 0.
        if response is not None:
            response.observe(
                r.action, before, obs['robot0_eef_pos'],
                quat_before=quat_before, quat_after=obs['robot0_eef_quat'],
                in_window=(r.u1 - r.u0 <= 1.0 + 1e-9),
            )
        if detailed:
            fit_s = time.perf_counter()-t_fit
            nominal = response.last_nominal if response is not None else r.action
            trace['steps'].append(dict(step=steps, chunk=retimer.chunks-1, u0=r.u0, u1=r.u1,
                nominal=nominal.tolist(), sent=r.action.tolist(), rate=r.v, window_before=window_before,
                row=r.row, query_started=bool(r.query), theta_before=theta_before, history_before=history_before,
                applied_arm=np.clip(r.action[:6], -4., 4.).tolist(),
                pos_before=before.tolist(), pos_after=np.asarray(obs['robot0_eef_pos']).tolist(),
                quat_before=quat_before.tolist(), quat_after=np.asarray(obs['robot0_eef_quat']).tolist(),
                gripper_opening=_width(obs), plan_seconds=plan_s, fit_seconds=fit_s, env_seconds=env_s,
                optimizer=dict(response.last) if response is not None else None,
                model=dict(response.model.diagnostics) if response is not None else None,
                rot_model=dict(response.rot_model.diagnostics) if response is not None and hasattr(response, 'rot_model') else None))
        rows += r.u1 - r.u0
        steps += 1
        if trace is not None:
            trace['states'].append(_digest(env.sim.get_state().flatten()))
    if detailed:
        trace['tve_decisions'] = [dict(step=d['step'], chunk=d['chunk'], rate=d['rate']) for d in retimer.decisions]
        trace['response_counts'] = dict(response.counts) if response is not None else None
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
