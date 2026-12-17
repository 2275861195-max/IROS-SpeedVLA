"""SAIL aggregated actions, verbatim from robomimic/SAIL/utils/dev_utils.py at commit 1440c16 (MIT License,
Copyright (c) 2025 SAIL authors): in_same_direction and aggregate_delta_actions, with the two constants they read."""
import numpy as np

DELTA_ACTION_MAGNITUDE_LIMIT = 1.0
DELTA_EPSILON = np.array([1e-7, 1e-7, 1e-7])
DELTA_ACTION_DIRECTION_THRESHOLD = 0.25


def in_same_direction(act1, act2, threshold=DELTA_ACTION_DIRECTION_THRESHOLD):
    """
    Check if two actions are in the same direction
    """
    act1_delta_pos = act1[0:3] + DELTA_EPSILON
    act1_norm = np.linalg.norm(act1_delta_pos)
    act1_delta_pos /= act1_norm

    act2_delta_pos = act2[0:3] + DELTA_EPSILON
    act2_norm = np.linalg.norm(act2_delta_pos)
    act2_delta_pos /= act2_norm

    d_prod_1 = np.dot(act1_delta_pos, act2_delta_pos)

    act1_delta_angle = act1[3:6] + DELTA_EPSILON
    act1_norm = np.linalg.norm(act1_delta_angle)
    act1_delta_angle /= act1_norm

    act2_delta_angle = act2[3:6] + DELTA_EPSILON
    act2_norm = np.linalg.norm(act2_delta_angle)
    act2_delta_angle /= act2_norm

    d_prod_2 = np.dot(act1_delta_angle, act2_delta_angle)

    if d_prod_1 > threshold and d_prod_2 > threshold:
        return True
    else:
        return False

def aggregate_delta_actions(actions, **kwargs):
    """
    This function will take a list of delta OSC/pose actions, represented as [position, axis_angles, gripper] and
    aggregated them for scaled execution
    Args:
        actions: list/numpy array of [position, axis_angles, gripper]
        obs:
        **kwargs:
            delta_action_magnitude_limit: how large each aggregated delta action can be,
            in terms of position displacement. This should be the same units as the actions themselves
            delta_action_direction_threshold: how aligned the actions should be, in terms of dot product

    Returns: Aggregated delta actions

    """
    actions = np.array(actions)
    agg_actions = []
    curr_action = actions[0]

    # This is how large a single action can be
    delta_action_magnitude_limit = kwargs.get('delta_action_magnitude_limit', DELTA_ACTION_MAGNITUDE_LIMIT)

    # This is how aligned actions must be for aggregation
    delta_action_direction_threshold = kwargs.get('delta_action_direction_threshold', DELTA_ACTION_DIRECTION_THRESHOLD)

    for i in range(1, actions.shape[0]):

        # if the magnitude of the current aggregated action is larger than the limit, stop aggregating and
        # add it to the list
        if sum(np.abs(curr_action[0:3])) > delta_action_magnitude_limit:
            agg_actions.append(curr_action)
            curr_action = actions[i]
            continue

        same_dir = in_same_direction(np.copy(actions[i]), np.copy(curr_action), delta_action_direction_threshold)

        if same_dir:
            # If the current aggregated action and next action are in the same direction, keep aggregating
            curr_action[0:6] += actions[i][0:6]
            curr_action[-1] = actions[i][-1]
        else:
            # curr action and next action are not in the same direction
            # append the current action and start aggregating new
            agg_actions.append(curr_action)
            curr_action = actions[i]

    agg_actions.append(curr_action)
    return agg_actions
