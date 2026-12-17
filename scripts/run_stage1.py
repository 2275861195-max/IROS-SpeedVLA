#!/usr/bin/env python3
"""Unified CLI runner for Stage-1 zero-training diagnostics (E0, E1-Oracle, E2, E3, E4, Screen)."""

from __future__ import annotations

import argparse
import json
import pathlib
from typing import List

from pcr.adapters.libero import MAX_STEPS
from speedvla_diag.interventions import (
    compute_action_coverage_audit,
    run_diagnostic_episode,
    run_e3_counterfactual_fork,
)
from speedvla_diag.telemetry import append_jsonl, save_video_frames, summary_to_dict


def _build_env(args: argparse.Namespace):
    if args.benchmark == "libero":
        from speedvla_diag.adapters.libero_adapter import LiberoEnvAdapter

        return LiberoEnvAdapter(
            suite_name=args.suite,
            task_id=args.task_id,
            executor_b_level=args.executor_limit,
            pad_friction=args.pad_friction,
            mass_scale=args.mass_scale,
            collision_scale=args.collision_scale,
        )
    if args.benchmark == "robocasa":
        from speedvla_diag.adapters.robocasa_adapter import RoboCasaEnvAdapter

        return RoboCasaEnvAdapter(
            env_name=args.task_name,
            executor_b_level=args.executor_limit,
            seed=args.seed,
        )
    raise ValueError(f"Unsupported benchmark: {args.benchmark}")


def _build_policy(args: argparse.Namespace):
    if args.policy == "pi05":
        from speedvla_diag.adapters.policies import OpenPiWebSocketPolicy

        return OpenPiWebSocketPolicy(
            host=args.host,
            port=args.port,
            benchmark=args.benchmark,
            chunk_horizon=10 if args.benchmark == "libero" else 16,
            native_exec_len=5 if args.benchmark == "libero" else 8,
        )
    if args.policy == "groot":
        from speedvla_diag.adapters.policies import GrootClientPolicy

        return GrootClientPolicy(host=args.host, port=args.port)
    raise ValueError(
        "For fastwam, wrap your FastWAM runner with FastWamLocalPolicy in Python "
        "(see legacy/fastwam_libero_ref/sim_libero.yaml and docs/PHD_RUNBOOK.md)."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage-1 SpeedVLA zero-training diagnostics")
    parser.add_argument("--benchmark", choices=["libero", "robocasa"], required=True)
    parser.add_argument("--policy", choices=["pi05", "groot"], required=True)
    parser.add_argument("--exp", choices=["screen", "e0", "e1", "e2", "e3", "e4_coverage"], required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    # Task selection
    parser.add_argument("--suite", default="libero_goal")
    parser.add_argument("--task-id", type=int, default=2)
    parser.add_argument("--task-name", default="OpenSingleDoor")
    parser.add_argument("--init-start", type=int, default=0)
    parser.add_argument("--init-end", type=int, default=9)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=None, help="Default: the limit of the LIBERO suite (220/280/300/520); 300 on RoboCasa.")
    # Physics perturbations (LIBERO boundary stress tests)
    parser.add_argument("--executor-limit", type=float, default=4.0)
    parser.add_argument("--pad-friction", type=float, default=None)
    parser.add_argument("--mass-scale", type=float, default=None)
    parser.add_argument("--collision-scale", type=float, default=None)
    # Experiment parameters
    parser.add_argument("--speed", type=float, default=3.0)
    parser.add_argument("--coverage", type=int, default=None)
    parser.add_argument("--no-gripper-window", action="store_true")
    parser.add_argument("--windows", type=int, nargs=2, default=[7, 11], metavar=("CLOSE", "OPEN"),
                        help="Source rows at native speed after a gripper flip. FW-11 is 11 11; the default 7 11 is PCR.")
    parser.add_argument("--oracle-c-candidates", type=int, default=24)
    parser.add_argument("--ramp-steps", type=int, default=4)
    parser.add_argument("--drift-thresh", type=float, default=0.020)
    parser.add_argument("--output-dir", type=pathlib.Path, required=True)
    parser.add_argument("--save-videos", type=int, default=0, help="Save up to N failure videos per condition.")
    args = parser.parse_args()
    if args.max_steps is None:
        args.max_steps = MAX_STEPS[args.suite] if args.benchmark == "libero" else 300
    close_window, open_window = args.windows

    env = _build_env(args)
    policy = _build_policy(args)
    task_label = f"{args.suite}_t{args.task_id}" if args.benchmark == "libero" else args.task_name
    init_ids = list(range(args.init_start, args.init_end + 1))
    use_gw = not args.no_gripper_window

    try:
        if args.exp == "screen":
            out_file = args.output_dir / f"screen_{args.benchmark}_{args.policy}_{task_label}.jsonl"
            for init_id in init_ids:
                summary, _, _ = run_diagnostic_episode(
                    env,
                    policy,
                    instruction=env.instruction,
                    experiment="screen",
                    condition="native_1x",
                    benchmark=args.benchmark,
                    policy_name=args.policy,
                    task_name=task_label,
                    init_id=init_id,
                    seed=args.seed,
                    max_steps=args.max_steps,
                    close_window=close_window,
                    open_window=open_window,
                    speed=1.0,
                    use_gripper_window=False,
                    record_native_reference=False,
                )
                append_jsonl(out_file, summary_to_dict(summary))

        elif args.exp == "e0":
            out_file = args.output_dir / f"e0_{args.benchmark}_{args.policy}_{task_label}.jsonl"
            for spd in (1.0, 2.0, 3.0, 4.0):
                for cov in (None, 5):
                    if spd == 1.0 and cov is not None:
                        continue
                    cond = f"s{spd:g}_cov{cov or 'def'}_{f'gw{close_window}-{open_window}' if use_gw else 'nogw'}"
                    vids_saved = 0
                    for init_id in init_ids:
                        summary, _, frames = run_diagnostic_episode(
                            env,
                            policy,
                            instruction=env.instruction,
                            experiment="e0",
                            condition=cond,
                            benchmark=args.benchmark,
                            policy_name=args.policy,
                            task_name=task_label,
                            init_id=init_id,
                            seed=args.seed,
                            max_steps=args.max_steps,
                            close_window=close_window,
                            open_window=open_window,
                            speed=spd,
                            coverage=cov,
                            use_gripper_window=use_gw and spd > 1.0,
                            record_native_reference=(spd > 1.0),
                            capture_frames=(args.save_videos > 0 and vids_saved < args.save_videos),
                        )
                        append_jsonl(out_file, summary_to_dict(summary))
                        if not summary.success and frames and vids_saved < args.save_videos:
                            if save_video_frames(frames, args.output_dir / "videos" / f"e0_{task_label}_{cond}_init{init_id}.mp4"):
                                vids_saved += 1

        elif args.exp == "e1":
            out_file = args.output_dir / f"e1_{args.benchmark}_{args.policy}_{task_label}.jsonl"
            arms = [
                ("b0_cumulative", "b0_cumulative", 0.0),
                ("e1a_se3", "e1a_se3", 0.0),
                ("e1_oracle_b_raw_0p5", "e1_oracle_b_raw", 0.5),
                ("e1_oracle_b_gated_0p5", "e1_oracle_b_gated", 0.5),
                ("e1_oracle_c_joint", "e1_oracle_c_joint", 0.0),
            ]
            normal_recs = []
            intv_recs = []
            for cond_name, mode, gain in arms:
                vids_saved = 0
                for init_id in init_ids:
                    summary, recs, frames = run_diagnostic_episode(
                        env,
                        policy,
                        instruction=env.instruction,
                        experiment="e1",
                        condition=cond_name,
                        benchmark=args.benchmark,
                        policy_name=args.policy,
                        task_name=task_label,
                        init_id=init_id,
                        seed=args.seed,
                        max_steps=args.max_steps,
                        close_window=close_window,
                        open_window=open_window,
                        speed=args.speed,
                        coverage=args.coverage,
                        e1_mode=mode,  # type: ignore[arg-type]
                        use_gripper_window=use_gw,
                        oracle_b_gain=gain,
                        oracle_c_candidates=args.oracle_c_candidates,
                        record_native_reference=True,
                        capture_frames=(args.save_videos > 0 and vids_saved < args.save_videos),
                    )
                    append_jsonl(out_file, summary_to_dict(summary))
                    if cond_name == "b0_cumulative":
                        normal_recs.extend(recs)
                    elif cond_name == "e1_oracle_c_joint":
                        intv_recs.extend(recs)
                    if not summary.success and frames and vids_saved < args.save_videos:
                        if save_video_frames(frames, args.output_dir / "videos" / f"e1_{task_label}_{cond_name}_init{init_id}.mp4"):
                            vids_saved += 1

            cov_audit = compute_action_coverage_audit(normal_recs, intv_recs)
            (args.output_dir / f"e4_coverage_{task_label}.json").write_text(
                json.dumps(cov_audit, indent=2), encoding="utf-8"
            )

        elif args.exp == "e2":
            out_file = args.output_dir / f"e2_{args.benchmark}_{args.policy}_{task_label}.jsonl"
            e2_arms = [
                ("step_time_matched", args.speed, "step"),
                ("trapezoid_time_matched", args.speed, "trapezoid"),
                ("scurve_time_matched", args.speed, "scurve"),
                ("slow_ceiling_1p5x", 1.5, "step"),
            ]
            for cond_name, spd, skind in e2_arms:
                for init_id in init_ids:
                    summary, _, _ = run_diagnostic_episode(
                        env,
                        policy,
                        instruction=env.instruction,
                        experiment="e2",
                        condition=cond_name,
                        benchmark=args.benchmark,
                        policy_name=args.policy,
                        task_name=task_label,
                        init_id=init_id,
                        seed=args.seed,
                        max_steps=args.max_steps,
                        close_window=close_window,
                        open_window=open_window,
                        speed=spd,
                        coverage=args.coverage,
                        schedule_kind=skind,  # type: ignore[arg-type]
                        ramp_steps=args.ramp_steps,
                        use_gripper_window=use_gw,
                        record_native_reference=True,
                    )
                    append_jsonl(out_file, summary_to_dict(summary))

        elif args.exp == "e3":
            out_file = args.output_dir / f"e3_static_{args.benchmark}_{args.policy}_{task_label}.jsonl"
            fork_file = args.output_dir / f"e3_forks_{args.benchmark}_{args.policy}_{task_label}.jsonl"
            # Part A: static coverage sweep + dynamic drift truncation
            for cond_name, cov_val, d_thresh in [
                ("static_u3", 3, None),
                ("static_u6", 6, None),
                ("static_u9", 9, None),
                (f"dyn_trunc_{args.drift_thresh:.3f}", 9, args.drift_thresh),
            ]:
                for init_id in init_ids:
                    summary, _, _ = run_diagnostic_episode(
                        env,
                        policy,
                        instruction=env.instruction,
                        experiment="e3",
                        condition=cond_name,
                        benchmark=args.benchmark,
                        policy_name=args.policy,
                        task_name=task_label,
                        init_id=init_id,
                        seed=args.seed,
                        max_steps=args.max_steps,
                        close_window=close_window,
                        open_window=open_window,
                        speed=args.speed,
                        coverage=cov_val,
                        use_gripper_window=use_gw,
                        drift_truncate_thresh_m=d_thresh,
                        record_native_reference=True,
                    )
                    append_jsonl(out_file, summary_to_dict(summary))
            # Part B: paired same-state counterfactual forks
            for init_id in init_ids:
                forks = run_e3_counterfactual_fork(
                    env,
                    policy,
                    instruction=env.instruction,
                    init_id=init_id,
                    seed=args.seed,
                    max_steps=args.max_steps,
                    close_window=close_window,
                    open_window=open_window,
                    speed=args.speed,
                    coverage=args.coverage or 9,
                    drift_thresh_m=args.drift_thresh,
                    use_gripper_window=use_gw,
                )
                for rec in forks:
                    rec["task_name"] = task_label
                    rec["benchmark"] = args.benchmark
                    rec["policy"] = args.policy
                    append_jsonl(fork_file, rec)
    finally:
        env.close()


if __name__ == "__main__":
    main()
