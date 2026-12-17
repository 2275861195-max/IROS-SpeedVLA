"""RoboCasa MuJoCo (PandaOmron 12-DoF) adapter with state rollback and arm+base telemetry."""

from __future__ import annotations

import copy
from typing import Any, Dict, Optional

import numpy as np

from .base import EnvAdapter, RobotProprioState


class RoboCasaEnvAdapter(EnvAdapter):
    """Wraps RoboCasa kitchen environments at 20 Hz with deterministic MuJoCo rollback."""

    control_hz = 20.0
    action_dim = 12
    gripper_index = 6
    pos_unit_m = 0.05
    rot_unit_rad = 0.5

    def __init__(
        self,
        env_name: str,
        robots: str = "PandaOmron",
        camera_heights: int = 256,
        camera_widths: int = 256,
        executor_b_level: float = 4.0,
        seed: int = 0,
    ) -> None:
        import robosuite  # type: ignore
        import robocasa  # noqa: F401  # registers RoboCasa envs

        self.env_name = env_name
        self.seed_base = int(seed)
        self.action_limit = float(executor_b_level)
        self.env = robosuite.make(
            env_name=env_name,
            robots=robots,
            has_renderer=False,
            has_offscreen_renderer=True,
            use_camera_obs=True,
            camera_names=[
                "robot0_agentview_left",
                "robot0_agentview_right",
                "robot0_eye_in_hand",
            ],
            camera_heights=camera_heights,
            camera_widths=camera_widths,
            control_freq=20,
            ignore_done=True,
        )
        self.instruction = ""
        self._last_obs: Optional[Dict[str, Any]] = None

    def _expand_arm_limits(self) -> None:
        """Expand OSC delta clipping proportionally without changing controller gains."""
        if not self.env.robots or self.action_limit <= 1.0:
            return
        robot = self.env.robots[0]
        ctrl = getattr(robot, "composite_controller", None) or getattr(robot, "controller", None)
        arm_ctrl = None
        if hasattr(ctrl, "part_controllers") and "right" in ctrl.part_controllers:
            arm_ctrl = ctrl.part_controllers["right"]
        elif getattr(ctrl, "control_dim", None) == 6:
            arm_ctrl = ctrl
        if arm_ctrl is not None and getattr(arm_ctrl, "use_delta", False):
            scale = self.action_limit
            arm_ctrl.input_min = np.asarray(arm_ctrl.input_min, dtype=np.float64) * scale
            arm_ctrl.input_max = np.asarray(arm_ctrl.input_max, dtype=np.float64) * scale
            arm_ctrl.output_min = np.asarray(arm_ctrl.output_min, dtype=np.float64) * scale
            arm_ctrl.output_max = np.asarray(arm_ctrl.output_max, dtype=np.float64) * scale

    def reset(self, init_id: int = 0) -> Dict[str, Any]:
        np.random.seed(self.seed_base + int(init_id))
        obs = self.env.reset()
        self._expand_arm_limits()
        ep_meta = self.env.get_ep_meta() if hasattr(self.env, "get_ep_meta") else {}
        self.instruction = str(ep_meta.get("lang", self.env_name))
        self._last_obs = obs
        return obs

    def step(self, action: np.ndarray):
        act = np.asarray(action, dtype=np.float64).copy()
        act[:6] = np.clip(act[:6], -self.action_limit, self.action_limit)
        obs, reward, done, info = self.env.step(act)
        self._last_obs = obs
        return obs, float(reward), bool(done), dict(info)

    def get_proprio(self, obs: Optional[Dict[str, Any]] = None) -> RobotProprioState:
        o = obs if obs is not None else self._last_obs
        assert o is not None
        eef_pos = np.asarray(o["robot0_eef_pos"], dtype=np.float64)
        eef_quat = np.asarray(o["robot0_eef_quat"], dtype=np.float64)
        q_grip = np.asarray(o.get("robot0_gripper_qpos", [0.0, 0.0]), dtype=np.float64)
        opening = float(abs(q_grip[0] - q_grip[1])) if len(q_grip) >= 2 else float(q_grip[0])
        base_pos = None
        if "robot0_base_pos" in o:
            base_pos = np.asarray(o["robot0_base_pos"], dtype=np.float64)
        return RobotProprioState(
            eef_pos=eef_pos,
            eef_quat_xyzw=eef_quat,
            gripper_opening=opening,
            base_pos=base_pos,
        )

    def is_success(self) -> bool:
        return bool(self.env._check_success())

    def save_state(self) -> Dict[str, Any]:
        return {
            "mj_state": copy.deepcopy(self.env.sim.get_state()),
            "last_obs": copy.deepcopy(self._last_obs),
        }

    def restore_state(self, state: Dict[str, Any]) -> Dict[str, Any]:
        self.env.sim.set_state(copy.deepcopy(state["mj_state"]))
        self.env.sim.forward()
        obs = self.env._get_observations(force_update=True)
        self._last_obs = obs
        return obs

    def get_render_frame(self, obs: Optional[Dict[str, Any]] = None) -> Optional[np.ndarray]:
        o = obs if obs is not None else self._last_obs
        if o is None:
            return None
        for key in ("robot0_agentview_left_image", "robot0_agentview_right_image"):
            if key in o:
                return np.ascontiguousarray(o[key][::-1])
        return None

    def close(self) -> None:
        self.env.close()
