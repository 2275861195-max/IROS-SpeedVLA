"""Gripper-timing intervention rules frozen in INTERVENTION_PREREG.md §2."""

import numpy as np

from runtime_retime import runtime_retime

CLOSE = 1.0
LOCK_STEPS = 7          # close transition is age 0; open commands at ages 1..6 are overridden
DEFER_THRESHOLD = 0.0005  # m of finger-width change per control step
DEFER_MAX_HOLDS = 10
SLOW_AFTER = 7          # 1x execution continues through 7 steps past the switch


def sign(value):
    return float(np.sign(value))


class GripperLock:
    """Replace executed open commands by close for LOCK_STEPS-1 steps after each close transition."""

    def __init__(self, last_sign=-1.0):
        self.last_sign = last_sign
        self.age = None
        self.overrides = 0

    def apply(self, action):
        action = np.array(action, dtype=np.float32, copy=True)
        age = None if self.age is None else self.age + 1
        overridden = age is not None and 1 <= age < LOCK_STEPS and action[6] < 0
        if overridden:
            action[6] = CLOSE
            self.overrides += 1
        return action, overridden

    def executed(self, gripper_value):
        s = sign(gripper_value)
        if s == CLOSE and self.last_sign != CLOSE:
            self.age = 0
        elif self.age is not None:
            self.age += 1
        self.last_sign = s


def gripper_width(gripper_qpos):
    return float(gripper_qpos[0] - gripper_qpos[1])


def gripper_moving(width_before, width_after):
    return width_before is not None and abs(width_after - width_before) > DEFER_THRESHOLD


# ABLATION_PREREG.md §2 additions.
STOP_ARM_MAX = 10       # arm c: at most 10 consecutive stopped steps
FIXED_WAIT_STEPS = 7    # arm d: holds after every executed gripper sign switch


def gripper_closing(width_before, width_after):
    """Arm e: only a closing finger motion (width decreasing) counts as moving."""
    return width_before is not None and (width_before - width_after) > DEFER_THRESHOLD


def stop_arm(action):
    """Arm c: discard the arm components of a planned action, keep its gripper value."""
    action = np.array(action, dtype=np.float32, copy=True)
    action[:6] = 0.0
    return action


def hold_action(last_gripper_value):
    return np.array([0.0] * 6 + [last_gripper_value], dtype=np.float32)


def switch_index(raw, last_executed_sign):
    """j per INTERVENTION_PREREG §2 (slow arm): 0 if raw[0] differs from the last executed sign,
    else the first index 1..8 whose gripper sign differs from its predecessor, else None."""
    signs = [sign(v) for v in np.asarray(raw)[:9, 6]]
    if last_executed_sign is not None and signs[0] != last_executed_sign:
        return 0
    return next((j for j in range(1, 9) if signs[j] != signs[j - 1]), None)


def slow_plan(raw, last_executed_sign):
    """Return (execute, j): raw[0:min(10, j+8)] at 1x if a switch exists, else the RT3 retime."""
    raw = np.asarray(raw, dtype=np.float32)
    j = switch_index(raw, last_executed_sign)
    if j is None:
        return runtime_retime(raw, 3.0, 3), None
    return raw[:min(10, j + SLOW_AFTER + 1)].copy(), j
