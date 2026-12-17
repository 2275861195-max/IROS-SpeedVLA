"""Widen the OSC action range x4 (as FreeSpeed, arXiv 2610.05734, does), so that a merged step is not clipped. Executor B of our runs."""

import numpy as np


EXECUTOR_B_LEVEL = 4.0
_A_INPUT_MIN = np.full(6, -1.0)
_A_INPUT_MAX = np.full(6, 1.0)
_A_OUTPUT_MIN = np.array([-0.05, -0.05, -0.05, -0.5, -0.5, -0.5])
_A_OUTPUT_MAX = -_A_OUTPUT_MIN
_RATE_CONDITIONS = {"rt1p0", "rt1p5", "rt2p0", "rt2p5", "rt3p0"}


def _controller_record(controller, executor, level):
    return {
        "executor": executor,
        "L": level,
        "input_min": np.asarray(controller.input_min, dtype=float).tolist(),
        "input_max": np.asarray(controller.input_max, dtype=float).tolist(),
        "output_min": np.asarray(controller.output_min, dtype=float).tolist(),
        "output_max": np.asarray(controller.output_max, dtype=float).tolist(),
    }


def configure_executor(env, executor, condition):
    """Set and report the effective arm limits after each environment reset."""
    if executor not in {"A", "B"}:
        raise ValueError("Unsupported executor: %s" % executor)
    if condition != "normal" and condition not in _RATE_CONDITIONS:
        raise ValueError("Unsupported rate condition: %s" % condition)
    if not env.robots:
        raise RuntimeError("Executor configuration requires at least one robot controller")

    records = []
    for robot in env.robots:
        controller = robot.controller
        if getattr(controller, "control_dim", None) != 6 or not getattr(
            controller, "use_delta", False
        ):
            raise RuntimeError("Executor B expects a six-dimensional delta OSC controller")

        level = 1.0 if executor == "A" else EXECUTOR_B_LEVEL
        controller.input_min = _A_INPUT_MIN * level
        controller.input_max = _A_INPUT_MAX * level
        controller.output_min = _A_OUTPUT_MIN * level
        controller.output_max = _A_OUTPUT_MAX * level
        controller.action_scale = None
        controller.action_input_transform = None
        controller.action_output_transform = None

        record = _controller_record(controller, executor, level)
        expected = {
            "input_min": (_A_INPUT_MIN * level).tolist(),
            "input_max": (_A_INPUT_MAX * level).tolist(),
            "output_min": (_A_OUTPUT_MIN * level).tolist(),
            "output_max": (_A_OUTPUT_MAX * level).tolist(),
        }
        if any(record[key] != value for key, value in expected.items()):
            raise RuntimeError("Executor B controller limits did not take effect")
        records.append(record)

    return records
