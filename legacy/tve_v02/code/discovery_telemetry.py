"""Read-only instrumentation for the installed LIBERO/robosuite control loop."""

import hashlib

import numpy as np


def array(value):
    return np.asarray(value).copy()


def state_hash(env):
    state = np.ascontiguousarray(env.get_sim_state())
    digest = hashlib.sha256()
    digest.update(state.dtype.str.encode())
    digest.update(np.asarray(state.shape, dtype=np.int64).tobytes())
    digest.update(state.tobytes())
    return digest.hexdigest()


class DiscoveryTelemetry:
    def __init__(self, env):
        self.env = env
        self.core = env.env
        self.robot = env.robots[0]
        self.controller = self.robot.controller
        self._pre_action = self.core._pre_action
        self._update_observables = self.core._update_observables
        self._run_controller = self.controller.run_controller
        self._scale_action = self.controller.scale_action
        self._interpolator_pos = self.controller.interpolator_pos
        self._interpolator_ori = self.controller.interpolator_ori
        self._eef_site_name = self.robot.gripper.important_sites["grip_site"]
        self._position_goal = None
        self._orientation_goal = None
        self._raw_torque = None
        self._pending = None
        self._controller_input = None
        self._scaled_action = None
        self._active = False
        self.substeps = []
        self.expected_substeps = int(self.core.control_timestep / self.core.model_timestep)

        def run_controller():
            torque = self._run_controller()
            if self._active:
                self._raw_torque = array(torque)
            return torque

        def scale_action(action):
            scaled = self._scale_action(action)
            if self._active:
                self._controller_input = array(action)
                self._scaled_action = array(scaled)
            return scaled

        def pre_action(action, policy_step=False):
            self._position_goal = None
            self._orientation_goal = None
            self._raw_torque = None
            result = self._pre_action(action, policy_step=policy_step)
            if self._active:
                if self._raw_torque is None:
                    raise RuntimeError("controller torque was not observed")
                c = self.controller
                self._pending = {
                    "policy_step": bool(policy_step),
                    "gripper_current_action": array(self.robot.gripper.current_action),
                    "actuator_ctrl_pre": array(self.env.sim.data.ctrl),
                    "gripper_qpos_pre": array(self.env.sim.data.qpos[self.robot._ref_gripper_joint_pos_indexes]),
                    "gripper_qvel_pre": array(self.env.sim.data.qvel[self.robot._ref_gripper_joint_vel_indexes]),
                    "position_goal": array(self._position_goal if self._position_goal is not None else c.goal_pos),
                    "orientation_goal": array(self._orientation_goal if self._orientation_goal is not None else c.goal_ori),
                    "eef_position_pre": array(c.ee_pos),
                    "eef_orientation_matrix_pre": array(c.ee_ori_mat),
                    "eef_linear_velocity_pre": array(c.ee_pos_vel),
                    "eef_angular_velocity_pre": array(c.ee_ori_vel),
                    "torque_raw": array(self._raw_torque),
                    "torque_applied": array(self.robot.torques),
                    "torque_lower": array(self.robot.torque_limits[0]),
                    "torque_upper": array(self.robot.torque_limits[1]),
                    "controller_input": None if self._controller_input is None else array(self._controller_input),
                    "controller_scaled_action": None if self._scaled_action is None else array(self._scaled_action),
                }
                self._pending["torque_saturated"] = self._pending["torque_raw"] != self._pending["torque_applied"]
            return result

        def update_observables(*args, **kwargs):
            result = self._update_observables(*args, **kwargs)
            if self._active:
                if self._pending is None:
                    raise RuntimeError("substep pre-action was not observed")
                row = self._pending
                data = self.env.sim.data
                row["eef_position_post"] = array(data.site_xpos[self.robot.eef_site_id])
                row["eef_orientation_matrix_post"] = array(data.site_xmat[self.robot.eef_site_id]).reshape(3, 3)
                row["eef_linear_velocity_post"] = array(data.get_site_xvelp(self._eef_site_name))
                row["eef_angular_velocity_post"] = array(data.get_site_xvelr(self._eef_site_name))
                row["sim_time_post"] = float(data.time)
                contacts = []
                for i in range(data.ncon):
                    contact = data.contact[i]
                    address = int(contact.efc_address)
                    dimension = int(contact.dim)
                    contacts.append({
                        "geom1": int(contact.geom1),
                        "geom2": int(contact.geom2),
                        "distance": float(contact.dist),
                        "position": array(contact.pos),
                        "frame": array(contact.frame),
                        "efc_address": address,
                        "constraint_force_components": array(data.efc_force[address:address + dimension])
                        if address >= 0 else None,
                    })
                row["contacts"] = contacts
                self.substeps.append(row)
                self._pending = None
            return result

        self.controller.run_controller = run_controller
        self.controller.scale_action = scale_action
        self.core._pre_action = pre_action
        self.core._update_observables = update_observables

        if self._interpolator_pos is not None:
            self._get_pos_goal = self._interpolator_pos.get_interpolated_goal

            def position_goal(*args, **kwargs):
                goal = self._get_pos_goal(*args, **kwargs)
                if self._active:
                    self._position_goal = array(goal)
                return goal

            self._interpolator_pos.get_interpolated_goal = position_goal

        if self._interpolator_ori is not None:
            self._get_ori_goal = self._interpolator_ori.get_interpolated_goal

            def orientation_goal(*args, **kwargs):
                goal = self._get_ori_goal(*args, **kwargs)
                if self._active:
                    self._orientation_goal = array(goal)
                return goal

            self._interpolator_ori.get_interpolated_goal = orientation_goal

    def step(self, action):
        if self._active:
            raise RuntimeError("nested telemetry step")
        self.expected_substeps = int(self.core.control_timestep / self.core.model_timestep)   # cf arms set it per step
        self.substeps = []
        self._pending = None
        self._controller_input = None
        self._scaled_action = None
        self._active = True
        try:
            result = self.env.step(action)
        finally:
            self._active = False
        if self._pending is not None or len(self.substeps) != self.expected_substeps:
            raise RuntimeError("incomplete controller telemetry: %d/%d" % (len(self.substeps), self.expected_substeps))
        return result

    def close(self):
        self.core._pre_action = self._pre_action
        self.core._update_observables = self._update_observables
        self.controller.run_controller = self._run_controller
        self.controller.scale_action = self._scale_action
        if self._interpolator_pos is not None:
            self._interpolator_pos.get_interpolated_goal = self._get_pos_goal
        if self._interpolator_ori is not None:
            self._interpolator_ori.get_interpolated_goal = self._get_ori_goal
