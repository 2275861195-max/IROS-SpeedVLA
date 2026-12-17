#!/usr/bin/env python3
"""Preflight environment, simulator-rollback, and policy-server checker.

Run this BEFORE launching Stage-1 GPU jobs to catch missing packages, broken
MuJoCo rollback determinism, or mismatched policy server interfaces early.
"""

from __future__ import annotations

import argparse
import importlib
import json
import pathlib
import socket
import sys

import numpy as np


def _check_module(name: str) -> dict:
    try:
        mod = importlib.import_module(name)
        return {"ok": True, "version": getattr(mod, "__version__", "installed")}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


def _check_port(host: str, port: int, timeout: float = 1.5) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _test_libero_rollback() -> dict:
    """Same 12 commands twice from the same state, the second time after a 9-step look-ahead that was rolled back."""
    try:
        from speedvla_diag.adapters.libero_adapter import LiberoEnvAdapter

        env = LiberoEnvAdapter("libero_spatial", task_id=0, resolution=128)
        env.reset(init_id=0)
        # The gripper closes: its own finger target must be rolled back too, not only the MuJoCo state.
        act = np.array([0.5, -0.3, -0.2, 0.0, 0.1, -0.1, 1.0], dtype=np.float32)
        saved = env.save_state()

        def run() -> np.ndarray:
            out = []
            for _ in range(12):
                p = env.get_proprio(env.step(act)[0])
                out.append([*p.eef_pos, p.gripper_opening])
            return np.array(out)

        plain = run()
        env.restore_state(saved)
        for _ in range(9):
            env.step(act)
        env.restore_state(saved)
        diff = np.abs(run() - plain).max(axis=0)
        env.close()
        return {
            "ok": bool(diff.max() < 1e-6),
            "rollback_pos_diff_m": float(diff[:3].max()),
            "rollback_gripper_diff_m": float(diff[3]),
        }
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


def _test_robocasa_rollback(env_name: str = "OpenSingleDoor") -> dict:
    try:
        from speedvla_diag.adapters.robocasa_adapter import RoboCasaEnvAdapter

        env = RoboCasaEnvAdapter(env_name=env_name, camera_heights=128, camera_widths=128)
        env.reset(init_id=0)
        saved = env.save_state()
        act = np.zeros(12, dtype=np.float32)
        act[:3] = [0.4, -0.2, 0.1]
        env.step(act)
        p1 = env.get_proprio().eef_pos.copy()
        env.restore_state(saved)
        env.step(act)
        p2 = env.get_proprio().eef_pos.copy()
        env.close()
        err = float(np.linalg.norm(p1 - p2))
        return {"ok": err < 1e-6, "rollback_pos_diff_m": err, "env_name": env_name}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


def main() -> None:
    parser = argparse.ArgumentParser(description="IROS-SpeedVLA preflight environment check")
    parser.add_argument(
        "--target",
        choices=["core", "libero", "robocasa", "all"],
        default="core",
        help="Which stack to inspect.",
    )
    parser.add_argument("--test-rollback", action="store_true", help="Run live MuJoCo save/restore determinism check.")
    parser.add_argument("--openpi-host", default="127.0.0.1")
    parser.add_argument("--openpi-port", type=int, default=8000)
    parser.add_argument("--groot-host", default="127.0.0.1")
    parser.add_argument("--groot-port", type=int, default=5555)
    args = parser.parse_args()

    report: dict = {
        "python": sys.version.split()[0],
        "core_packages": {
            m: _check_module(m) for m in ("numpy", "yaml", "speedvla_diag", "torch", "mujoco", "imageio")
        },
        "external_repos_present": {},
    }

    root = pathlib.Path(__file__).resolve().parents[1]
    for name in ("LIBERO", "openpi", "FastWAM", "robocasa", "Isaac-GR00T", "robocasa-openpi"):
        report["external_repos_present"][name] = (root / "external" / name).exists()

    if args.target in ("libero", "all"):
        report["libero_packages"] = {
            m: _check_module(m) for m in ("libero", "robosuite", "openpi_client")
        }
        report["openpi_server_reachable"] = _check_port(args.openpi_host, args.openpi_port)
        if args.test_rollback:
            report["libero_rollback_check"] = _test_libero_rollback()

    if args.target in ("robocasa", "all"):
        report["robocasa_packages"] = {
            m: _check_module(m) for m in ("robocasa", "robosuite", "gr00t", "openpi_client")
        }
        report["groot_server_reachable"] = _check_port(args.groot_host, args.groot_port)
        if args.test_rollback:
            report["robocasa_rollback_check"] = _test_robocasa_rollback()

    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
