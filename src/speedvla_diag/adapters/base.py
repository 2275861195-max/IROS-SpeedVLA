"""Unified EnvAdapter and PolicyAdapter abstractions for Stage-1 diagnostics."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np


@dataclass
class RobotProprioState:
    eef_pos: np.ndarray              # (3,) meters
    eef_quat_xyzw: np.ndarray        # (4,) xyzw quaternion
    gripper_opening: float           # meters (sum/diff of finger joints)
    base_pos: Optional[np.ndarray] = None  # (3,) optional mobile base (x, y, yaw)
    controller_goal_pos: Optional[np.ndarray] = None  # (3,) optional OSC goal


class EnvAdapter(ABC):
    """Benchmark-agnostic simulation interface with deterministic state rollback."""

    control_hz: float = 20.0
    action_dim: int = 7
    gripper_index: int = 6
    pos_unit_m: float = 0.05
    rot_unit_rad: float = 0.5
    action_limit: float = 4.0

    @abstractmethod
    def reset(self, init_id: int = 0) -> Dict[str, Any]:
        """Reset environment to deterministic initial state `init_id`."""

    @abstractmethod
    def step(self, action: np.ndarray) -> tuple[Dict[str, Any], float, bool, Dict[str, Any]]:
        """Execute one control step and return (obs, reward, done, info)."""

    @abstractmethod
    def get_proprio(self, obs: Optional[Dict[str, Any]] = None) -> RobotProprioState:
        """Read current end-effector pose, gripper opening, and optional mobile base."""

    @abstractmethod
    def is_success(self) -> bool:
        """Check current task success flag."""

    @abstractmethod
    def save_state(self) -> Any:
        """Capture full deterministic simulator state for E0/E1-Oracle/E3 rollback."""

    @abstractmethod
    def restore_state(self, state: Any) -> Dict[str, Any]:
        """Restore previously captured simulator state and return refreshed obs."""

    def get_render_frame(self, obs: Optional[Dict[str, Any]] = None) -> Optional[np.ndarray]:
        """Optional RGB frame (H, W, 3) uint8 for failure video export."""
        return None

    def close(self) -> None:
        """Clean up simulator resources."""


class PolicyAdapter(ABC):
    """Frozen VLA policy interface returning (H, D) action chunks."""

    chunk_horizon: int = 10
    native_exec_len: int = 5
    action_dim: int = 7

    @abstractmethod
    def reset(self, seed: int = 0) -> None:
        """Reset any internal policy buffers and fix deterministic sampling seed."""

    @abstractmethod
    def predict_chunk(self, obs: Dict[str, Any], instruction: str) -> np.ndarray:
        """Query frozen policy and return float32 action chunk of shape (H, D)."""
