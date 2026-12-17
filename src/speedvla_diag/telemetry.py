"""Standardized step-level and episode-level physical diagnostics & JSONL logging."""

from __future__ import annotations

import json
import pathlib
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

from .schedules import compute_kinematic_smoothness


@dataclass
class StepRecord:
    step: int
    chunk_idx: int
    source_u: float
    speed_v: float
    action_cmd: List[float]
    eef_pos: List[float]
    eef_quat: List[float]
    gripper_opening: float
    e_total_m: float = 0.0
    e_parallel_m: float = 0.0
    e_perp_m: float = 0.0
    e_ori_rad: float = 0.0
    eta_gain: float = 1.0
    saturated: bool = False
    base_pos: Optional[List[float]] = None
    extra: Dict[str, Any] = field(default_factory=dict)


@dataclass
class EpisodeSummary:
    experiment: str
    condition: str
    benchmark: str
    policy: str
    task_name: str
    init_id: int
    seed: int
    success: bool
    num_steps: int
    num_queries: int
    pos_err_median_m: float
    pos_err_p95_m: float
    perp_err_p95_m: float
    ori_err_p95_rad: float
    sat_rate: float
    peak_vel: float
    peak_acc: float
    peak_jerk: float
    mean_eta_gain: float
    lead_time_steps: Optional[int]
    chunk_boundary_jump_mean: float
    extra: Dict[str, Any] = field(default_factory=dict)


def summarize_step_records(
    records: List[StepRecord],
    *,
    experiment: str,
    condition: str,
    benchmark: str,
    policy: str,
    task_name: str,
    init_id: int,
    seed: int,
    success: bool,
    num_queries: int,
    dt: float = 0.05,
    lead_time_err_thresh_m: float = 0.02,
    extra: Optional[Dict[str, Any]] = None,
) -> EpisodeSummary:
    """Aggregate step records into one standardized episode summary."""
    if not records:
        return EpisodeSummary(
            experiment=experiment,
            condition=condition,
            benchmark=benchmark,
            policy=policy,
            task_name=task_name,
            init_id=init_id,
            seed=seed,
            success=success,
            num_steps=0,
            num_queries=num_queries,
            pos_err_median_m=0.0,
            pos_err_p95_m=0.0,
            perp_err_p95_m=0.0,
            ori_err_p95_rad=0.0,
            sat_rate=0.0,
            peak_vel=0.0,
            peak_acc=0.0,
            peak_jerk=0.0,
            mean_eta_gain=1.0,
            lead_time_steps=None,
            chunk_boundary_jump_mean=0.0,
            extra=extra or {},
        )

    e_tot = np.array([r.e_total_m for r in records], dtype=np.float64)
    e_perp = np.array([r.e_perp_m for r in records], dtype=np.float64)
    e_ori = np.array([r.e_ori_rad for r in records], dtype=np.float64)
    etas = np.array([r.eta_gain for r in records], dtype=np.float64)
    sats = np.array([1.0 if r.saturated else 0.0 for r in records], dtype=np.float64)
    positions = np.array([r.eef_pos for r in records], dtype=np.float64)
    smooth = compute_kinematic_smoothness(positions, dt=dt)

    # Chunk boundary action jump
    jumps = []
    for prev, curr in zip(records[:-1], records[1:]):
        if curr.chunk_idx != prev.chunk_idx:
            a0 = np.asarray(prev.action_cmd[:6], dtype=np.float64)
            a1 = np.asarray(curr.action_cmd[:6], dtype=np.float64)
            jumps.append(float(np.linalg.norm(a1 - a0)))
    jump_mean = float(np.mean(jumps)) if jumps else 0.0

    # Lead time on failed episodes: steps between first error exceedance and episode end
    lead_time: Optional[int] = None
    if not success:
        exceed = np.where(e_tot > lead_time_err_thresh_m)[0]
        if len(exceed) > 0:
            lead_time = int(len(records) - 1 - exceed[0])

    return EpisodeSummary(
        experiment=experiment,
        condition=condition,
        benchmark=benchmark,
        policy=policy,
        task_name=task_name,
        init_id=init_id,
        seed=seed,
        success=bool(success),
        num_steps=len(records),
        num_queries=int(num_queries),
        pos_err_median_m=float(np.median(e_tot)),
        pos_err_p95_m=float(np.percentile(e_tot, 95)),
        perp_err_p95_m=float(np.percentile(e_perp, 95)),
        ori_err_p95_rad=float(np.percentile(e_ori, 95)),
        sat_rate=float(np.mean(sats)),
        peak_vel=smooth["peak_vel"],
        peak_acc=smooth["peak_acc"],
        peak_jerk=smooth["peak_jerk"],
        mean_eta_gain=float(np.mean(etas)),
        lead_time_steps=lead_time,
        chunk_boundary_jump_mean=jump_mean,
        extra=extra or {},
    )


def append_jsonl(path: pathlib.Path, record: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def summary_to_dict(summary: EpisodeSummary) -> Dict[str, Any]:
    return asdict(summary)


def save_video_frames(frames: List[np.ndarray], out_path: pathlib.Path, fps: int = 20) -> bool:
    """Save RGB frames to mp4 if imageio is installed; fail softly otherwise."""
    if not frames:
        return False
    try:
        import imageio.v2 as imageio  # type: ignore
    except Exception:
        return False
    out_path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(str(out_path), frames, fps=fps)
    return True
