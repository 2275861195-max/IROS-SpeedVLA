"""gripper_speed.py with the multiplier generalised to the round alpha arms; same formatter check and ramp."""

import ast
import hashlib
import inspect
import textwrap
import types

import numpy as np


def verify_formatter(method):
    source = textwrap.dedent(inspect.getsource(method))
    tree = ast.parse(source)
    body = tree.body[0].body
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
        body = body[1:]
    expected = ast.parse('''
def format_action(self, action):
    assert len(action) == self.dof
    self.current_action = np.clip(
        self.current_action + np.array([-1.0, 1.0]) * self.speed * np.sign(action), -1.0, 1.0)
    return self.current_action
''').body[0].body
    if [ast.dump(n) for n in body] != [ast.dump(n) for n in expected]:
        raise RuntimeError("Unrecognized PandaGripper.format_action; do not guess speed semantics")
    return hashlib.sha256(source.encode()).hexdigest()


ALLOWED_MULTIPLIERS = (1.5, 3.0)


def install(gripper, multiplier):
    if "format_action" in vars(gripper):
        raise RuntimeError("Gripper already patched; reset/reinitialization contract violated")
    # Amendment 1: robosuite's GripperModel starts with current_action = zeros(dof) = zeros(1) after reset;
    # the first format_action broadcasts it to the two finger targets. Accept exactly that fresh state or (2,).
    current = np.asarray(gripper.current_action)
    fresh = current.shape == (1,) and not current.any()
    if gripper.dof != 1 or not (fresh or current.shape == (2,)):
        raise RuntimeError("Expected one scalar command and fresh zeros(1) or two Panda finger targets")
    source_hash = verify_formatter(gripper.format_action)
    speed = float(gripper.speed)
    if speed != 0.01 or multiplier not in ALLOWED_MULTIPLIERS:
        raise RuntimeError("Invalid nominal speed or unfrozen multiplier")

    def format_action(self, action):
        assert len(action) == self.dof
        self.current_action = np.clip(
            self.current_action + np.array([-1.0, 1.0]) * speed * multiplier * np.sign(action),
            -1.0, 1.0)
        return self.current_action

    gripper.format_action = types.MethodType(format_action, gripper)
    return {"class": type(gripper).__module__ + "." + type(gripper).__name__,
            "original_formatter_sha256": source_hash, "nominal_increment": speed,
            "effective_increment": speed * multiplier, "multiplier": multiplier}


def configure(env, multiplier):
    records = []
    for robot in env.robots:
        gripper = robot.gripper
        ids = [env.sim.model.actuator_name2id(name) for name in gripper.actuators]
        records.append(dict(install(gripper, multiplier), actuator_names=list(gripper.actuators),
                            actuator_ctrlrange=env.sim.model.actuator_ctrlrange[ids].tolist(),
                            actuator_forcerange=env.sim.model.actuator_forcerange[ids].tolist()))
    return records
