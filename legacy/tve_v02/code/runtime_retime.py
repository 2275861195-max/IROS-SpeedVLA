import math

import numpy as np


def runtime_retime(action_chunk, speed, exec_len):
    """Retiming contract: cumulative componentwise interpolation, gripper ZOH."""
    actions = np.asarray(action_chunk, dtype=np.float64)
    if actions.shape != (10, 7):
        raise ValueError("expected (10,7), got %r" % (actions.shape,))

    source_knots = np.arange(11, dtype=np.float64)
    cumulative = np.zeros((11, 6), dtype=np.float64)
    cumulative[1:] = np.cumsum(actions[:, :6], axis=0)
    query_times = np.arange(exec_len + 1, dtype=np.float64) * float(speed)
    if query_times[-1] > 10.0 + 1e-12:
        raise ValueError("retime requests source %.6f > H=10" % query_times[-1])

    sampled = np.column_stack(
        [np.interp(query_times, source_knots, cumulative[:, dim]) for dim in range(6)]
    )
    output = np.empty((exec_len, 7), dtype=np.float64)
    output[:, :6] = np.diff(sampled, axis=0)
    for step in range(exec_len):
        right_inside = np.nextafter(query_times[step + 1], -math.inf)
        source_index = min(max(int(np.floor(right_inside)), 0), 9)
        output[step, 6] = actions[source_index, 6]
    return output.astype(np.float32)
