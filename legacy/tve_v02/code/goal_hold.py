"""Keep the existing OSC absolute pose goal while physics advances."""
from contextlib import contextmanager
import numpy as np


@contextmanager
def hold_osc_goal(controller):
    """Override only set_goal during a hold; normal control is restored on exit."""
    position = np.asarray(controller.goal_pos, dtype=np.float64).copy()
    orientation = np.asarray(controller.goal_ori, dtype=np.float64).copy()
    if position.shape != (3,) or orientation.shape != (3, 3):
        raise ValueError("OSC goal has unexpected shape")
    original = controller.set_goal

    def set_hold_goal(action, *args, **kwargs):
        if args or kwargs:
            raise RuntimeError("Unexpected OSC set_goal arguments during hold")
        return original(action, set_pos=position, set_ori=orientation)

    controller.set_goal = set_hold_goal
    try:
        yield position, orientation
    finally:
        controller.set_goal = original


def hold_action(gripper):
    result = np.zeros(7, dtype=np.float32)
    result[6] = float(gripper)
    return result
