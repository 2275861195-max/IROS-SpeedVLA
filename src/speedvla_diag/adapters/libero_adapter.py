"""LIBERO MuJoCo environment adapter with Executor-B limits, state rollback, and physics probes."""

from __future__ import annotations

import copy
import os
from typing import Any, Dict, Optional

import numpy as np

from .base import EnvAdapter, RobotProprioState


class LiberoEnvAdapter(EnvAdapter):
    """Wraps LIBERO OffScreenRenderEnv with deterministic save/restore & optional perturbations."""

    control_hz = 20.0
    action_dim = 7
    gripper_index = 6
    pos_unit_m = 0.05
    rot_unit_rad = 0.5

    def __init__(
        self,
        suite_name: str,
        task_id: int,
        resolution: int = 256,
        executor_b_level: float = 4.0,
        wait_steps: int = 10,
        pad_friction: Optional[float] = None,
        mass_scale: Optional[float] = None,
        collision_scale: Optional[float] = None,
    ) -> None:
        from libero.libero import benchmark, get_libero_path  # type: ignore
        from libero.libero.envs import OffScreenRenderEnv  # type: ignore

        bench_dict = benchmark.get_benchmark_dict()
        self.task_suite = bench_dict[suite_name]()
        self.task = self.task_suite.get_task(task_id)
        self.instruction = self.task.language
        self.init_states = self.task_suite.get_task_init_states(task_id)
        bddl_file = os.path.join(
            get_libero_path("bddl_files"), self.task.problem_folder, self.task.bddl_file
        )
        self.env = OffScreenRenderEnv(
            bddl_file_name=bddl_file,
            camera_heights=resolution,
            camera_widths=resolution,
        )
        self.env.seed(7)
        self.action_limit = float(executor_b_level)
        self.wait_steps = int(wait_steps)
        self.pad_friction = pad_friction
        self.mass_scale = mass_scale
        self.collision_scale = collision_scale
        self._last_obs: Optional[Dict[str, Any]] = None

    def _configure_executor_b(self) -> None:
        """Expand OSC input/output clipping proportionally without changing gains."""
        if not self.env.robots:
            return
        level = self.action_limit
        for robot in self.env.robots:
            ctrl = robot.controller
            ctrl.input_min = np.full(6, -1.0) * level
            ctrl.input_max = np.full(6, 1.0) * level
            ctrl.output_min = np.array([-0.05, -0.05, -0.05, -0.5, -0.5, -0.5]) * level
            ctrl.output_max = np.array([0.05, 0.05, 0.05, 0.5, 0.5, 0.5]) * level
            ctrl.action_scale = None
            ctrl.action_input_transform = None
            ctrl.action_output_transform = None

    def _apply_physics_perturbations(self) -> None:
        """Optional boundary perturbations (low friction, heavy object, enlarged clearance)."""
        model = self.env.sim.model
        if self.pad_friction is not None:
            for i in range(model.ngeom):
                name = model.geom_id2name(i) or ""
                if "finger" in name and ("pad" in name or "collision" in name):
                    model.geom_friction[i, 0] = float(self.pad_friction)
        if self.mass_scale is not None and self.mass_scale != 1.0:
            for i in range(model.nbody):
                name = model.body_id2name(i) or ""
                if not any(k in name for k in ("world", "robot", "gripper", "table", "floor", "mount")):
                    if model.body_mass[i] > 0:
                        model.body_mass[i] *= float(self.mass_scale)
                        model.body_inertia[i] *= float(self.mass_scale)
        if self.collision_scale is not None and self.collision_scale != 1.0:
            for i in range(model.ngeom):
                name = model.geom_id2name(i) or ""
                if not any(k in name for k in ("robot", "gripper", "table", "floor", "mount")):
                    if model.geom_contype[i] > 0:
                        model.geom_size[i] *= float(self.collision_scale)

    def reset(self, init_id: int = 0) -> Dict[str, Any]:
        self.env.reset()
        self.env.set_init_state(self.init_states[init_id])
        self._apply_physics_perturbations()
        self._configure_executor_b()
        dummy = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float32)
        obs = None
        for _ in range(self.wait_steps):
            obs, _, _, _ = self.env.step(dummy)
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
        q_grip = np.asarray(o["robot0_gripper_qpos"], dtype=np.float64)
        opening = float(abs(q_grip[0] - q_grip[1])) if len(q_grip) >= 2 else float(q_grip[0])
        goal_pos = None
        if self.env.robots and hasattr(self.env.robots[0].controller, "goal_pos"):
            gp = self.env.robots[0].controller.goal_pos
            if gp is not None:
                goal_pos = np.asarray(gp, dtype=np.float64).copy()
        return RobotProprioState(
            eef_pos=eef_pos,
            eef_quat_xyzw=eef_quat,
            gripper_opening=opening,
            controller_goal_pos=goal_pos,
        )

    def is_success(self) -> bool:
        return bool(self.env.check_success())

    def save_state(self) -> Dict[str, Any]:
        ctrl_state = None
        if self.env.robots:
            ctrl = self.env.robots[0].controller
            ctrl_state = {
                "goal_pos": copy.deepcopy(getattr(ctrl, "goal_pos", None)),
                "goal_ori": copy.deepcopy(getattr(ctrl, "goal_ori", None)),
            }
        return {
            "mj_state": copy.deepcopy(self.env.sim.get_state()),
            "ctrl_state": ctrl_state,
            "last_obs": copy.deepcopy(self._last_obs),
        }

    def restore_state(self, state: Dict[str, Any]) -> Dict[str, Any]:
        self.env.sim.set_state(copy.deepcopy(state["mj_state"]))
        self.env.sim.forward()
        if self.env.robots and state.get("ctrl_state") is not None:
            ctrl = self.env.robots[0].controller
            if state["ctrl_state"]["goal_pos"] is not None:
                ctrl.goal_pos = copy.deepcopy(state["ctrl_state"]["goal_pos"])
            if state["ctrl_state"]["goal_ori"] is not None:
                ctrl.goal_ori = copy.deepcopy(state["ctrl_state"]["goal_ori"])
        obs = self.env._get_observations(force_update=True)
        self._last_obs = obs
        return obs

    def get_render_frame(self, obs: Optional[Dict[str, Any]] = None) -> Optional[np.ndarray]:
        o = obs if obs is not None else self._last_obs
        if o is None or "agentview_image" not in o:
            return None
        return np.ascontiguousarray(o["agentview_image"][::-1, ::-1])

    def close(self) -> None:
        self.env.close()
