"""ABL2_PREREG arm rules (pure functions; the evaluator applies them)."""

import hashlib

import numpy as np

CLOSE, OPEN = 1.0, -1.0          # LIBERO gripper command sign: +1 close, -1 open (DUMMY starts open)
EVSLOW_WINDOW = {2.0: 14, 3.0: 10}   # source steps at 1x after an executed switch (extra time W - W/s: 7, 6.67)
DEBOUNCE_STEPS = 7
R7_P = {2.0: 0.02462, 3.0: 0.04236}  # W7 wait events per non-hold active step, fullbench part 2


def wait_direction_ok(direction, new_sign):
    """waitclose7 / waitopen7: trigger only on switches into the given sign; None = both (W7)."""
    return direction is None or new_sign == direction


def r7_uniforms(suite, task_id, init_idx, n):
    """R7 random stream: seed = H(task, init, "R7"), independent of the policy seed; one uniform per active step."""
    digest = hashlib.sha256(("%s|%d|%d|R7" % (suite, task_id, init_idx)).encode()).digest()
    rng = np.random.Generator(np.random.PCG64(int.from_bytes(digest[:8], "little")))
    return rng.random(n)


def evslow_segment(raw, executed_in_chunk, speed, window):
    """Version B: source already covered by the executed retimed actions of this chunk is executed_in_chunk * speed;
    the rest of the chunk's source (up to the window) runs at 1x. Returns (actions, covered_source)."""
    covered = int(round(executed_in_chunk * speed))
    if abs(covered - executed_in_chunk * speed) > 1e-9 or not 0 <= covered <= 10:
        raise ValueError("non-integer or out-of-range covered source %r" % (executed_in_chunk * speed,))
    return np.asarray(raw, dtype=np.float32)[covered:min(10, covered + window)].copy(), covered


def evslow_query(raw, remaining):
    """A query inside the window: raw source steps at 1x, exactly up to the window end."""
    if remaining <= 0:
        raise ValueError("no window remaining")
    return np.asarray(raw, dtype=np.float32)[:min(10, remaining)].copy()
