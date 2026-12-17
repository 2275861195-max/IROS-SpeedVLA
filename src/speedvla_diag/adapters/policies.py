"""Frozen policy adapters for openpi (pi0.5), Fast-WAM, and NVIDIA Isaac-GR00T."""

from __future__ import annotations

import math
from typing import Any, Dict

import numpy as np

from .base import PolicyAdapter


def _quat2axisangle(quat: np.ndarray) -> np.ndarray:
    """Match LIBERO/openpi xyzw quaternion -> axis-angle preprocessing."""
    q = np.asarray(quat, dtype=np.float64).copy()
    q[3] = float(np.clip(q[3], -1.0, 1.0))
    den = math.sqrt(max(1.0 - q[3] * q[3], 0.0))
    if abs(den) < 1e-10:
        return np.zeros(3, dtype=np.float64)
    return (q[:3] * 2.0 * math.acos(q[3])) / den


class OpenPiWebSocketPolicy(PolicyAdapter):
    """Connects to an openpi policy server (pi0.5 on LIBERO or RoboCasa)."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 8000,
        benchmark: str = "libero",
        resize_size: int = 224,
        chunk_horizon: int = 10,
        native_exec_len: int = 5,
    ) -> None:
        from openpi_client import image_tools, websocket_client_policy  # type: ignore

        self._image_tools = image_tools
        self.client = websocket_client_policy.WebsocketClientPolicy(host=host, port=port)
        self.benchmark = benchmark
        self.resize_size = int(resize_size)
        self.chunk_horizon = int(chunk_horizon)
        self.native_exec_len = int(native_exec_len)
        self.action_dim = 7 if benchmark == "libero" else 12
        self._seed = 0
        self._query = 0

    def reset(self, seed: int = 0) -> None:
        self._seed, self._query = int(seed), 0

    def predict_chunk(self, obs: Dict[str, Any], instruction: str) -> np.ndarray:
        if self.benchmark == "libero":
            img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
            wrist = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
            img = self._image_tools.convert_to_uint8(
                self._image_tools.resize_with_pad(img, self.resize_size, self.resize_size)
            )
            wrist = self._image_tools.convert_to_uint8(
                self._image_tools.resize_with_pad(wrist, self.resize_size, self.resize_size)
            )
            state = np.concatenate(
                (
                    obs["robot0_eef_pos"],
                    _quat2axisangle(obs["robot0_eef_quat"]),
                    obs["robot0_gripper_qpos"],
                )
            )
            payload = {
                "observation/image": img,
                "observation/wrist_image": wrist,
                "observation/state": state,
                "prompt": str(instruction),
            }
        else:
            # RoboCasa openpi payload
            left = np.ascontiguousarray(obs["robot0_agentview_left_image"][::-1])
            right = np.ascontiguousarray(obs["robot0_agentview_right_image"][::-1])
            wrist = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1])
            payload = {
                "observation/left_image": self._image_tools.convert_to_uint8(
                    self._image_tools.resize_with_pad(left, self.resize_size, self.resize_size)
                ),
                "observation/right_image": self._image_tools.convert_to_uint8(
                    self._image_tools.resize_with_pad(right, self.resize_size, self.resize_size)
                ),
                "observation/wrist_image": self._image_tools.convert_to_uint8(
                    self._image_tools.resize_with_pad(wrist, self.resize_size, self.resize_size)
                ),
                "observation/state": np.concatenate(
                    (
                        obs["robot0_eef_pos"],
                        _quat2axisangle(obs["robot0_eef_quat"]),
                        obs["robot0_gripper_qpos"],
                    )
                ),
                "prompt": str(instruction),
            }
        if self.benchmark == "libero":
            # Fixes the policy noise of this query when the server is scripts/serve_pi05_seeded.py.
            # openpi's own server ignores the key; two arms then never see the same noise.
            payload["retime_seed"] = np.asarray([self._seed, self._query], dtype=np.int32)
            self._query += 1
        out = self.client.infer(payload)
        chunk = np.asarray(out["actions"], dtype=np.float32)
        return chunk[: self.chunk_horizon]


class GrootClientPolicy(PolicyAdapter):
    """Connects to NVIDIA Isaac-GR00T policy server (`run_gr00t_server.py`) for RoboCasa."""

    chunk_horizon = 16
    native_exec_len = 8
    action_dim = 12

    def __init__(self, host: str = "127.0.0.1", port: int = 5555) -> None:
        from gr00t.eval.service import ExternalRobotInferenceClient  # type: ignore

        self.client = ExternalRobotInferenceClient(host=host, port=port)
        self._seed = 0

    def reset(self, seed: int = 0) -> None:
        self._seed = int(seed)

    def predict_chunk(self, obs: Dict[str, Any], instruction: str) -> np.ndarray:
        payload = {
            "video.left_view": np.ascontiguousarray(obs["robot0_agentview_left_image"][::-1])[None],
            "video.right_view": np.ascontiguousarray(obs["robot0_agentview_right_image"][::-1])[None],
            "video.wrist_view": np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1])[None],
            "state.end_effector_position_relative": np.asarray(obs["robot0_eef_pos"], dtype=np.float32)[None],
            "state.end_effector_rotation_relative": np.asarray(obs["robot0_eef_quat"], dtype=np.float32)[None],
            "state.gripper_qpos": np.asarray(obs["robot0_gripper_qpos"], dtype=np.float32)[None],
            "annotation.human.action.task_description": [str(instruction)],
        }
        resp = self.client.get_action(payload)
        # Assemble standard 12-DoF PandaOmron chunk from GR00T action dict
        if "action" in resp:
            chunk = np.asarray(resp["action"], dtype=np.float32)
        else:
            parts = [
                np.asarray(resp[k], dtype=np.float32)
                for k in (
                    "action.end_effector_position",
                    "action.end_effector_rotation",
                    "action.gripper_close",
                    "action.base_motion",
                    "action.control_mode",
                )
                if k in resp
            ]
            chunk = np.concatenate(
                [p if p.ndim == 2 else p[:, None] for p in parts], axis=-1
            ).astype(np.float32)
        return chunk[: self.chunk_horizon]


class FastWamLocalPolicy(PolicyAdapter):
    """Thin wrapper for yuantianyuan01/FastWAM LIBERO checkpoints (see legacy/fastwam_libero_ref)."""

    chunk_horizon = 10
    native_exec_len = 10
    action_dim = 7

    def __init__(self, runner: Any) -> None:
        """Pass an initialized FastWAM inference runner exposing `predict(obs, instruction)`."""
        self.runner = runner
        self._seed = 0

    def reset(self, seed: int = 0) -> None:
        self._seed = int(seed)
        if hasattr(self.runner, "reset"):
            self.runner.reset()

    def predict_chunk(self, obs: Dict[str, Any], instruction: str) -> np.ndarray:
        chunk = np.asarray(self.runner.predict(obs, instruction), dtype=np.float32)
        return chunk[: self.chunk_horizon]
