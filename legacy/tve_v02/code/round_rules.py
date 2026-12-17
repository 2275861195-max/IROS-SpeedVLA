"""ROUND_20261025 arm rules (pure functions; the evaluator applies them). Spec: ROUND_SPEC.md."""

import hashlib

import numpy as np

CLOSE, OPEN = 1.0, -1.0
OSC_INPUT_PER_METRE = 1.0 / 0.05     # Executor B: input 1 -> 0.05 m, same scale as Executor A
HOLD_INPUT_LIMIT = 4.0

A1_ARMS = ("rt1q10", "u1p25", "u1p5", "u1p75", "u2p5")
# A2 order: anchors first, then the new arms. rt2p0/rt2wait7/rt2grip2/rt2waitclose7 are existing conditions.
A2_ARMS = ("rt2p0", "rt2wait7", "rt2grip2", "rt2wait4", "rt2wait4lock", "rt2wait7lock", "rt2wait7goal",
           "rt2grip1p5", "rt2grip3", "rt2closelead2", "rt2closelead4", "rt2wait7rq", "rt2waitclose7")
A2_NEW_ARMS = ("rt2wait4", "rt2wait4lock", "rt2wait7lock", "rt2wait7goal", "rt2grip1p5", "rt2grip3",
               "rt2closelead2", "rt2closelead4", "rt2wait7rq")
A3_ARMS = ("rt3grip2", "rt3grip2wait7", "rt2grip2wait7")
# Round addendum (2026-10-26): uniform 4x, floor(10/4) = 2 rows per query covering 8 source steps.
A4_ARMS = ("u4p0", "u4p0wait7", "u4p0grip2")

WAIT_STEPS = {"rt2wait4": 4, "rt2wait4lock": 4, "rt2wait7lock": 7, "rt2wait7goal": 7, "rt2wait7rq": 7,
              "rt3grip2wait7": 7, "rt2grip2wait7": 7, "u4p0wait7": 7}
HOLD_MODE = {arm: "zero" for arm in WAIT_STEPS}
HOLD_MODE.update({"rt2wait4lock": "lock", "rt2wait7lock": "lock", "rt2wait7goal": "goal"})
CLOSE_ONLY = set()                    # W7 close-only is the existing rt2waitclose7 condition
REQUERY_AFTER_HOLD = {"rt2wait7rq"}
GRIP_MULTIPLIER = {"rt2grip1p5": 1.5, "rt2grip3": 3.0, "rt3grip2": 2.0, "rt3grip2wait7": 2.0, "rt2grip2wait7": 2.0, "u4p0grip2": 2.0}
CLOSE_LEAD = {"rt2closelead2": 2, "rt2closelead4": 4}


def trigger_ok(arm, new_sign):
    return arm not in CLOSE_ONLY or new_sign == CLOSE


def anchor(mode, eef_before_switch, osc_goal_pos):
    """lock: actual EEF position before the switch step; goal: OSC position goal at hold start; zero: none."""
    if mode == "lock":
        return np.asarray(eef_before_switch, dtype=np.float64).copy()
    if mode == "goal":
        return np.asarray(osc_goal_pos, dtype=np.float64).copy()
    return None


def hold(mode, last_gripper_value, target, eef_now):
    """Hold action: zero increment, or a clipped translation back to the anchor; rotation always zero."""
    action = np.zeros(7, dtype=np.float32)
    action[6] = last_gripper_value
    if mode != "zero":
        delta = (np.asarray(target, dtype=np.float64) - np.asarray(eef_now, dtype=np.float64)) * OSC_INPUT_PER_METRE
        action[:3] = np.clip(delta, -HOLD_INPUT_LIMIT, HOLD_INPUT_LIMIT)
    return action


def close_lead(execute, last_executed_sign, lead):
    """Move each open->close switch in this resampled queue `lead` output rows earlier.

    The new CLOSE starts at max(0, j - lead), but at least one OPEN row is kept after any earlier CLOSE
    (in this queue, or the last executed step), so no OPEN event is removed or advanced. Arm columns are untouched. Returns (queue, events) with the
    obtained lead of every event, including events at the queue start that cannot be advanced."""
    execute = np.asarray(execute, dtype=np.float32).copy()
    signs = np.sign(execute[:, 6])
    events = []
    previous = float(last_executed_sign)
    last_close = -1 if previous == CLOSE else None
    for j, s in enumerate(signs):
        if s == CLOSE and previous != CLOSE:
            start = max(0, j - lead, 0 if last_close is None else last_close + 2)
            reason = ("prior_close" if start > max(0, j - lead) else "queue_start" if j == 0
                      else "short_queue" if j < lead else "full")
            execute[start:j, 6] = execute[j, 6]
            events.append({"switch_row": j, "requested_lead": lead, "obtained_lead": j - start, "reason": reason,
                           "queue_len": len(execute)})
        if s == CLOSE:
            last_close = j
        previous = s
    return execute, events


def input_hash(image, wrist, state):
    digest = hashlib.sha256()
    for value in (image, wrist, state):
        data = np.ascontiguousarray(value)
        digest.update(data.dtype.str.encode())
        digest.update(np.asarray(data.shape, dtype=np.int64).tobytes())
        digest.update(data.tobytes())
    return digest.hexdigest()


def sim_state_hash(env):
    # get_sim_state only copies qpos/qvel/act/time; no forward call.
    return hashlib.sha256(np.ascontiguousarray(env.get_sim_state()).tobytes()).hexdigest()


# ---- Wait-formula week (2026-10-27): dynamically named arms --------------------------------------------------------
# w<S>h<H>  W(H, plain) after every executed switch, uniform rate S
# g<S>h<H>  W(H, goal)  after every executed switch, uniform rate S
# d<S>f<H>  first executed CLOSE: W(H, plain); every other switch: W(7, plain)
# S is written with 'p' for the decimal point (2p25 = 2.25). Rows per query: the largest integer with rows * S <= 10.
import re as _re
DYNAMIC_RE = _re.compile(r'^([wgd])(\d+(?:p\d+)?)([hf])(\d+)$')
FIRST_CLOSE_DOSE = {}
DYNAMIC_ARMS = set()


def is_dynamic(name):
    m = DYNAMIC_RE.match(name)
    return bool(m) and ((m.group(1) == 'd') == (m.group(3) == 'f'))


def register_dynamic(name):
    kind, s_txt, _, h_txt = DYNAMIC_RE.match(name).groups()
    speed = float(s_txt.replace('p', '.')); h = int(h_txt)
    rows = int(np.floor(10.0 / speed + 1e-9))
    if speed <= 0 or rows < 1 or h > 30:
        raise ValueError('unsupported dynamic arm %s' % name)
    WAIT_STEPS[name] = 7 if kind == 'd' else h
    HOLD_MODE[name] = 'goal' if kind == 'g' else 'zero'
    if kind == 'd':
        FIRST_CLOSE_DOSE[name] = h
    DYNAMIC_ARMS.add(name)
    return {"speed": speed, "exec_len": rows, "coverage": rows * speed, "retime": True}


def hold_steps_for(arm, new_sign, first_close_seen):
    """Hold length after an executed switch: the first CLOSE of a dose arm gets its dose, everything else its base."""
    if arm in FIRST_CLOSE_DOSE and new_sign == CLOSE and not first_close_seen:
        return FIRST_CLOSE_DOSE[arm]
    return WAIT_STEPS[arm]
