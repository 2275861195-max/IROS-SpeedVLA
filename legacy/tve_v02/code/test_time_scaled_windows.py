"""Offline schedule checks; no simulator or model is required."""

import numpy as np

from p1_rules import P1Executor


def run_window(arm, close_row):
    executor = P1Executor(arm)
    executed_sign = -1.0
    started = False
    window_source = 0.0
    window_steps = 0
    hold_steps = 0
    total_source = 0.0

    for _ in range(100):
        if executor.needs_query():
            chunk = np.zeros((10, 7), dtype=np.float32)
            chunk[:, 0] = 0.01
            chunk[:, 6] = -1.0
            if not started:
                chunk[close_row:, 6] = 1.0
            else:
                chunk[:, 6] = 1.0
            executor.new_chunk(chunk)

        step = executor.next_step(executed_sign)
        gripper = executed_sign if step.hold and step.gripper is None else step.gripper
        new_sign = 1.0 if gripper > 0 else -1.0
        switched = new_sign != executed_sign
        executor.after_step(step, switched, new_sign)
        executed_sign = new_sign

        if switched:
            started = True
            continue
        if started:
            window_steps += 1
            if step.hold:
                hold_steps += 1
            else:
                advance = step.u1 - step.u0
                window_source += advance
                total_source += advance
            if window_source >= 11.0 - 1e-9 and not executor.holds:
                return window_steps, hold_steps, window_source

    raise AssertionError("window did not complete: %s" % arm)


expected = {"e3slow": (15, 0), "e3hold4": (15, 4), "e3fasthold7": (15, 7)}
for close_row in (0, 3, 6):
    for arm, (steps, holds) in expected.items():
        actual_steps, actual_holds, source = run_window(arm, close_row)
        assert actual_steps == steps, (arm, close_row, actual_steps)
        assert actual_holds == holds, (arm, close_row, actual_holds)
        assert abs(source - 11.0) <= 1e-9, (arm, close_row, source)
        print("PASS %s row=%d: %d controls, %d holds, %.12f source steps" %
              (arm, close_row, actual_steps, actual_holds, source))
