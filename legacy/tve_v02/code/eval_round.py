#!/usr/bin/env python3
from contextlib import nullcontext

import argparse
import collections
import datetime
import hashlib
import json
import math
import os
import pathlib
import socket
import sys
import time
import traceback
import uuid

import numpy as np

from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from openpi_client import image_tools
from openpi_client import websocket_client_policy
from executor_b_limits import configure_executor
from gripper_fixes import (DEFER_MAX_HOLDS, FIXED_WAIT_STEPS, STOP_ARM_MAX, GripperLock, gripper_closing,
                           gripper_moving, gripper_width, hold_action, slow_plan, stop_arm)
from freespeed import freespeed, reference, vanilla_2x
from freespeed_ext import freespeed_rho
from provenance import derive_policy_seed, sha256_json
from runtime_retime import runtime_retime
import abl2_rules
import gripper_speed
import gripper_rate
import round_rules
import base_rules
import p1_rules
from goal_hold import hold_osc_goal, hold_action as latency_hold_action


PROTOCOL_VERSION = "PI05-LIBERO-FREESPEED-DAGGER-v1"
POLICY_KEY_ID = int(os.environ.get("SPEEDVLA_POLICY_KEY_ID", "0"))
LATENCY_STEPS = int(os.environ.get("PILOT_LATENCY_STEPS", "0"))
if LATENCY_STEPS not in (0, 3):
    raise ValueError("Unsupported physical latency")

WAIT_STEPS = 10
RESOLUTION = 256
RESIZE = 224
SEED = 7
CONTROL_HZ = 20.0
PRED_H = 10

DUMMY = [0.0] * 6 + [-1.0]

CONDITIONS = {
    "fsref": {"speed": 1.0, "exec_len": 8, "coverage": 8, "retime": False},
    "vanilla2p0": {"speed": 2.0, "exec_len": 4, "coverage": 8, "retime": True},
    "fs2p0": {"speed": 2.0, "exec_len": 4, "coverage": 7, "retime": True},
    "fs3p0": {
        "speed": 3.0,
        "exec_len": 3,
        "coverage": 7,
        "retime": True,
    },
    "normal": {
        "speed": None,
        "exec_len": 5,
        "coverage": 5,
        "retime": False,
    },
    "rt1p0": {
        "speed": 1.0,
        "exec_len": 10,
        "coverage": 10,
        "retime": False,
    },
    "rt1p5": {
        "speed": 1.5,
        "exec_len": 6,
        "coverage": 9,
        "retime": True,
    },
    "rt2p0": {
        "speed": 2.0,
        "exec_len": 5,
        "coverage": 10,
        "retime": True,
    },
    "rt2p5": {
        "speed": 2.5,
        "exec_len": 4,
        "coverage": 10,
        "retime": True,
    },
    "rt3p0": {
        "speed": 3.0,
        "exec_len": 3,
        "coverage": 9,
        "retime": True,
    },
    # INTERVENTION_PREREG.md arms.
    "rt1q3": {"speed": 1.0, "exec_len": 3, "coverage": 3, "retime": False},
    "rt3lock": {"speed": 3.0, "exec_len": 3, "coverage": 9, "retime": True},
    "rt3defer": {"speed": 3.0, "exec_len": 3, "coverage": 9, "retime": True},
    "rt3slow": {"speed": 3.0, "exec_len": 3, "coverage": 9, "retime": True},
    # ABLATION_PREREG.md arms.
    "rt3stoparm": {"speed": 3.0, "exec_len": 3, "coverage": 9, "retime": True},
    "rt3wait7": {"speed": 3.0, "exec_len": 3, "coverage": 9, "retime": True},
    "rt3deferclose": {"speed": 3.0, "exec_len": 3, "coverage": 9, "retime": True},
    "rt1defer": {"speed": 1.0, "exec_len": 10, "coverage": 10, "retime": False},
    # FULLBENCH_PREREG_PART2: final add-on (ablation arm d, fixed wait) at the other speeds.
    "rt1wait7": {"speed": 1.0, "exec_len": 10, "coverage": 10, "retime": False},
    "rt2wait7": {"speed": 2.0, "exec_len": 5, "coverage": 10, "retime": True},
    "rt2p5wait7": {"speed": 2.5, "exec_len": 4, "coverage": 10, "retime": True},
    # FULLBENCH_PREREG_PART2 amendment 1: state-based stop-arm (ablation arm c) at RT2.5 as well.
    "rt2p5stoparm": {"speed": 2.5, "exec_len": 4, "coverage": 10, "retime": True},
    # FULLBENCH_PREREG_PART3: FreeSpeed† with the fixed wait, and FreeSpeed† 4x (freespeed_ext.py).
    "fs3wait7": {"speed": 3.0, "exec_len": 3, "coverage": 7, "retime": True},
    "fs2wait7": {"speed": 2.0, "exec_len": 4, "coverage": 7, "retime": True},
    "fs4p0": {"speed": 4.0, "exec_len": 2, "coverage": 5, "retime": True},
    # ABL2_PREREG (abl2_rules.py).
    "rt2waitclose7": {"speed": 2.0, "exec_len": 5, "coverage": 10, "retime": True},
    "rt2waitopen7": {"speed": 2.0, "exec_len": 5, "coverage": 10, "retime": True},
    "rt2rand7": {"speed": 2.0, "exec_len": 5, "coverage": 10, "retime": True},
    "rt2evslow14": {"speed": 2.0, "exec_len": 5, "coverage": 10, "retime": True},
    "rt2grip2": {"speed": 2.0, "exec_len": 5, "coverage": 10, "retime": True},
    "rt2debounce7": {"speed": 2.0, "exec_len": 5, "coverage": 10, "retime": True},
    "rt3waitclose7": {"speed": 3.0, "exec_len": 3, "coverage": 9, "retime": True},
    "rt3waitopen7": {"speed": 3.0, "exec_len": 3, "coverage": 9, "retime": True},
    "rt3rand7": {"speed": 3.0, "exec_len": 3, "coverage": 9, "retime": True},
}
# ROUND_20261025 arms (round_rules.py). A1 uniform rate frontier: floor(10/s) output rows per query.
CONDITIONS.update({
    "rt1q10": {"speed": 1.0, "exec_len": 10, "coverage": 10, "retime": False},
    "u1p25": {"speed": 1.25, "exec_len": 8, "coverage": 10, "retime": True},
    "u1p5": {"speed": 1.5, "exec_len": 6, "coverage": 9, "retime": True},
    "u1p75": {"speed": 1.75, "exec_len": 5, "coverage": 8.75, "retime": True},
    "u2p5": {"speed": 2.5, "exec_len": 4, "coverage": 10, "retime": True},
})
CONDITIONS.update({arm: dict(CONDITIONS["rt2p0"]) for arm in round_rules.A2_NEW_ARMS + ("rt2grip2wait7",)})
CONDITIONS.update({arm: dict(CONDITIONS["rt3p0"]) for arm in ("rt3grip2", "rt3grip2wait7")})
CONDITIONS.update({arm: {"speed": 4.0, "exec_len": 2, "coverage": 8, "retime": True} for arm in round_rules.A4_ARMS})
for _arg in sys.argv:   # wait-formula week: dynamically named arms (round_rules.register_dynamic)
    if round_rules.is_dynamic(_arg) and _arg not in CONDITIONS:
        CONDITIONS[_arg] = round_rules.register_dynamic(_arg)
# P1 event time allocation (2026-10-29): cursor executor at 3x, one control step at a time (p1_rules.py).
P1_ARMS = set(p1_rules.P1_ARMS) | {"tve2"}
CONDITIONS.update({arm: dict(CONDITIONS["rt3p0"]) for arm in P1_ARMS})
RATE_CONDITION = {"p1e4": "u4p0", "e4p0": "u4p0", "e2p0": "rt2p0", "e2p5": "u2p5", "e3p0": "rt3p0", "epre2p0": "rt2p0", "epre4p0": "u4p0",
                  "fs3e": "rt3p0", "da3": "rt3p0", "da3e": "rt3p0", "cf1": "rt3p0", "cf3": "rt3p0", "cf3e": "rt3p0",
                  "e2w6": "rt2p0", "e2w16": "rt2p0", "e4w6": "u4p0", "e4w16": "u4p0",
                  "e1p25": "u1p25", "e1p5": "u1p5", "e1p75": "u1p75",   # code_v13
                  "pts2p0": "rt2p0", "pts3p0": "rt3p0", "pts4p0": "u4p0"}   # code_v14   # base-rate arm per method arm
RATE_CONDITION.update({arm: "rt2p0" if rate == 2 else "u4p0"
                       for arm, (rate, _) in p1_rules.GRID_ARMS.items()})
CONDITIONS.update({arm: dict(CONDITIONS[RATE_CONDITION[arm]]) for arm in p1_rules.RATE})
ROUND_CONDITIONS = set(round_rules.A1_ARMS) | set(round_rules.A2_NEW_ARMS) | set(round_rules.A3_ARMS) | set(round_rules.A4_ARMS) | round_rules.DYNAMIC_ARMS | P1_ARMS
WAIT7_CONDITIONS = {"rt3wait7", "rt1wait7", "rt2wait7", "rt2p5wait7", "fs3wait7", "fs2wait7",
                    "rt2waitclose7", "rt2waitopen7", "rt3waitclose7", "rt3waitopen7"}
WAIT_DIRECTION = {"rt2waitclose7": abl2_rules.CLOSE, "rt3waitclose7": abl2_rules.CLOSE,
                  "rt2waitopen7": abl2_rules.OPEN, "rt3waitopen7": abl2_rules.OPEN}
R7_CONDITIONS = {"rt2rand7", "rt3rand7"}
EVSLOW_CONDITIONS = {"rt2evslow14"}
DEBOUNCE_CONDITIONS = {"rt2debounce7"}
GRIP2_CONDITIONS = {"rt2grip2"}
ABL2_CONDITIONS = set(WAIT_DIRECTION) | R7_CONDITIONS | EVSLOW_CONDITIONS | DEBOUNCE_CONDITIONS | GRIP2_CONDITIONS
FREESPEED_CONDITIONS = {"fs2p0", "fs3p0", "fs3wait7", "fs2wait7", "fs4p0"}
STOPARM_CONDITIONS = {"rt3stoparm", "rt2p5stoparm"}
DEFER_RULES = {"rt3defer": gripper_moving, "rt3deferclose": gripper_closing, "rt1defer": gripper_moving}
DISCOVERY_CONDITIONS = {"rt1p0", "rt3p0", "rt2p0", "rt2p5", "rt1q3", "rt3lock", "rt3defer", "rt3slow",
                        "rt3stoparm", "rt3wait7", "rt3deferclose", "rt1defer"}
LIMIT_CONDITION = {"fsref": "normal", "vanilla2p0": "rt2p0", "fs2p0": "rt2p0", "fs3p0": "rt3p0",
                   "rt1q3": "rt1p0", "rt3lock": "rt3p0", "rt3defer": "rt3p0", "rt3slow": "rt3p0",
                   "rt3stoparm": "rt3p0", "rt3wait7": "rt3p0", "rt3deferclose": "rt3p0", "rt1defer": "rt1p0",
                   "rt1wait7": "rt1p0", "rt2wait7": "rt2p0", "rt2p5wait7": "rt2p5",
                   "rt2p5stoparm": "rt2p5", "fs3wait7": "rt3p0", "fs2wait7": "rt2p0", "fs4p0": "rt3p0"}
LIMIT_CONDITION.update({arm: "rt3p0" for arm in p1_rules.MATCHED_ARMS})
LIMIT_CONDITION.update({c: ("rt2p0" if c.startswith("rt2") else "rt3p0") for c in ABL2_CONDITIONS})
# Round arms: every rate condition gets the same Executor B L4 limits.
LIMIT_CONDITION.update({c: ("rt1p0" if c == "rt1q10" else "rt2p0" if c.startswith(("rt2", "u")) else "rt3p0")
                        for c in ROUND_CONDITIONS})
ROUND_WAIT = round_rules.WAIT_STEPS            # arm -> hold steps after an executed switch
ROUND_HOLD_MODE = round_rules.HOLD_MODE        # arm -> "zero" | "lock" | "goal"
ROUND_GRIP = round_rules.GRIP_MULTIPLIER       # arm -> internal target-ramp multiplier
ROUND_LEAD = round_rules.CLOSE_LEAD            # arm -> L output rows
ROUND_REQUERY = round_rules.REQUERY_AFTER_HOLD
NATIVE_SPEED_CONDITIONS = {"rt1p0", "rt1defer", "rt1wait7", "rt1q10"}

MAX_STEPS = {
    "libero_spatial": 220,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
}


def quat2axisangle(quat):
    quat = np.asarray(quat).copy()

    if quat[3] > 1.0:
        quat[3] = 1.0
    elif quat[3] < -1.0:
        quat[3] = -1.0

    den = np.sqrt(1.0 - quat[3] * quat[3])

    if math.isclose(den, 0.0):
        return np.zeros(3)

    return (quat[:3] * 2.0 * math.acos(quat[3])) / den


def sha256_array(x):
    a = np.ascontiguousarray(x)
    return hashlib.sha256(a.tobytes()).hexdigest()


def append_jsonl(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)

    # ABLATION_PREREG §6: atomic write (existing lines + new row to a temp file, fsync, rename).
    existing = path.read_text(encoding="utf-8") if path.exists() else ""
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as f:
        f.write(existing + json.dumps(row, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(temporary, path)


def load_done(path):
    done = set()

    if not path.exists():
        return done

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()

            if not line:
                continue

            try:
                row = json.loads(line)
            except Exception:
                continue

            if (
                row.get("termination_reason")
                in ("success", "timeout")
            ):
                done.add(int(row["init_idx"]))

    return done


def main():
    p = argparse.ArgumentParser()

    p.add_argument("--suite", required=True)
    p.add_argument("--task-id", type=int, required=True)
    p.add_argument("--condition", required=True, choices=sorted(CONDITIONS))
    p.add_argument("--executor", required=True, choices=("A", "B"))
    p.add_argument("--init-start", type=int, required=True)
    p.add_argument("--init-end", type=int, required=True)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--checkpoint-hash", required=True)
    p.add_argument("--server-fingerprint", required=True)
    p.add_argument("--git-commit", required=True)
    p.add_argument("--gpu-id", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--discovery-root")
    p.add_argument("--discovery-no-video", action="store_true")
    p.add_argument("--discovery-video", action="store_true",
                   help="FULLBENCH_PREREG_PART3 failure replay: two-view video for any arm")

    args = p.parse_args()

    if args.discovery_root and args.condition not in CONDITIONS:
        p.error("discovery recording is restricted to the Executor-B discovery/intervention arms")
    if (args.condition in {"rt1q3", "rt3lock", "rt3defer", "rt3slow", "rt3stoparm", "rt3wait7", "rt3deferclose",
                           "rt1defer", "rt1wait7", "rt2wait7", "rt2p5wait7", "rt2p5stoparm"} | ABL2_CONDITIONS
            | ROUND_CONDITIONS and args.executor != "B"):
        p.error("intervention arms require Executor B")
    if args.discovery_root:
        from discovery_episode import DiscoveryEpisode

    cond = CONDITIONS[args.condition]
    effective_arm_limit = 4.0 if args.executor == "B" else 1.0
    evaluator_sha256 = hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest()
    retimer_sha256 = hashlib.sha256(pathlib.Path(runtime_retime.__code__.co_filename).read_bytes()).hexdigest()
    freespeed_sha256 = hashlib.sha256(pathlib.Path(freespeed.__code__.co_filename).read_bytes()).hexdigest()
    if args.condition == "fsref" and args.executor != "A":
        p.error("FS-ref-1x requires Executor A")
    if (args.condition == "vanilla2p0" or args.condition in FREESPEED_CONDITIONS) and args.executor != "B":
        p.error("rate-modified FreeSpeed-family arms require Executor B")

    np.random.seed(SEED)

    suite = benchmark.get_benchmark_dict()[args.suite]()
    task = suite.get_task(args.task_id)
    states = suite.get_task_init_states(args.task_id)

    if len(states) < 50:
        raise RuntimeError(
            "%s task%d has only %d initial states"
            % (args.suite, args.task_id, len(states))
        )

    bddl = (
        pathlib.Path(get_libero_path("bddl_files"))
        / task.problem_folder
        / task.bddl_file
    )

    env = OffScreenRenderEnv(
        bddl_file_name=bddl,
        camera_heights=RESOLUTION,
        camera_widths=RESOLUTION,
    )

    env.seed(SEED)

    client = websocket_client_policy.WebsocketClientPolicy(
        args.host,
        args.port,
    )

    out_path = pathlib.Path(args.output)
    done_indices = load_done(out_path)

    print(
        "JOB_START",
        args.suite,
        args.task_id,
        args.condition,
        "%d-%d" % (args.init_start, args.init_end),
        "port",
        args.port,
        flush=True,
    )

    for init_idx in range(args.init_start, args.init_end + 1):

        if init_idx in done_indices:
            print("RESUME_SKIP", init_idx, flush=True)
            continue

        env.reset()
        limit_condition = LIMIT_CONDITION.get(args.condition, args.condition)
        executor_limits = configure_executor(env, args.executor, limit_condition)
        gripper_patch = gripper_speed.configure(env) if args.condition in GRIP2_CONDITIONS else None
        if args.condition in ROUND_GRIP:
            # x2 arms use the frozen grip2 patch itself; other multipliers use the same mechanism, rate generalised.
            multiplier = ROUND_GRIP[args.condition]
            gripper_patch = gripper_speed.configure(env) if multiplier == 2.0 else gripper_rate.configure(env, multiplier)
        print(
            "EXECUTOR_LIMITS",
            args.suite,
            "task=%d" % args.task_id,
            args.condition,
            json.dumps(executor_limits, sort_keys=True),
            flush=True,
        )
        obs = env.set_init_state(states[init_idx])
        if args.condition in base_rules.CF_HZ or LATENCY_STEPS:
            # The evaluator applies active and physical budgets; added wait steps
            # must not trigger robosuite's unrelated internal horizon.
            env.env.horizon = 10 ** 6

        action_plan = collections.deque()
        run_uuid = str(uuid.uuid4())
        timestamp_utc = datetime.datetime.now(datetime.timezone.utc).isoformat().replace("+00:00", "Z")
        policy_seed = derive_policy_seed(args.suite, args.task_id, init_idx, POLICY_KEY_ID)
        discovery = None
        if args.discovery_root:
            discovery = DiscoveryEpisode(
                env,
                pathlib.Path(args.discovery_root) / ("%s_task%d_init%d_%s_B_%s" % (
                    args.suite, args.task_id, init_idx, args.condition, run_uuid)),
                {"run_uuid": run_uuid, "suite": args.suite, "task_id": args.task_id,
                 "init_idx": init_idx, "condition": args.condition, "policy_seed": policy_seed},
                record_video=(args.condition == "rt3p0" or args.discovery_video) and not args.discovery_no_video,
            )
        if discovery is not None:
            np.save(discovery.directory / "init_state.npy", states[init_idx], allow_pickle=False)
            discovery.metadata["init_state_sha256"] = sha256_array(states[init_idx])
            discovery.metadata["bddl_sha256"] = hashlib.sha256(bddl.read_bytes()).hexdigest()
        query_records = []
        step_records = []
        current_query_ordinal = None
        source_cursor = 0.0
        current_raw_chunk_hash = None
        previous_raw = None

        # Gripper-timing intervention state (INTERVENTION_PREREG.md §2).
        lock = GripperLock(last_sign=float(np.sign(DUMMY[6]))) if args.condition == "rt3lock" else None
        last_gripper_value = float(DUMMY[6])
        width_prev, width_now = None, gripper_width(obs["robot0_gripper_qpos"])
        holds_in_row = 0
        lock_override_steps, defer_hold_active_steps, slow_query_ordinals = [], [], []
        stop_run, stoparm_active_steps = 0, []
        wait_remaining, wait_hold_active_steps, last_executed_sign = 0, [], float(np.sign(DUMMY[6]))
        # ABL2 state.
        r7_u = (abl2_rules.r7_uniforms(args.suite, args.task_id, init_idx, MAX_STEPS[args.suite])
                if args.condition in R7_CONDITIONS else None)
        r7_hold_starts, switch_steps, gripper_trace = [], [], []
        evslow_remaining, evslow_windows, evslow_query_ordinals = 0, [], []
        debounce_remaining, debounce_value, debounce_steps, debounce_overrides = 0, None, [], []
        # Round state: hold anchors, CLOSE-lead events, requeries; counters for every arm.
        hold_anchor, hold_events, lead_events, requery_steps = None, [], [], []
        slow_window_steps = 0
        eef_before_step = None
        state_hash_trace = [] if os.environ.get("ROUND_STATE_HASH") == "1" else None
        first_close_seen, switch_records, first_close_record, source_steps_total = False, [], None, 0.0
        last_execute = None
        if args.condition == "tve2":
            from tve2 import SegmentExecutor, physical_state
            p1 = SegmentExecutor.from_env()
        else:
            p1 = base_rules.executor(args.condition, args.suite) if args.condition in P1_ARMS else None
        p1_step, p1_anchor = None, None
        sim_seconds = 0.0
        latency_wait_steps = 0
        latency_records = []
        first_goal_sim_seconds = None

        def finger_speed_now():
            # PTS R3: the larger of the two finger slide-joint speeds (MuJoCo qvel, m/s) in the current state
            robot = env.robots[0]
            return float(np.max(np.abs(env.sim.data.qvel[robot._ref_gripper_joint_vel_indexes])))

        def next_p1_step():
            if args.condition in p1_rules.PTS_ARMS:
                p1.finger_speed = finger_speed_now()
            if args.condition == "tve2" and p1.needs_physical:
                state_now = physical_state(obs["robot0_eef_pos"], obs["robot0_eef_quat"],
                                           env.robots[0].controller.goal_pos, width_now, width_prev)
                return p1.next_step(last_executed_sign, physical=state_now)
            return p1.next_step(last_executed_sign)

        def p1_action(step, gripper_now, eef_now, goal_now):
            # Goal-mode hold (anchor = OSC goal when the hold run starts, as round_rules.anchor) or a motion step.
            nonlocal p1_anchor
            if step.kind == "matched_hold":
                return latency_hold_action(gripper_now), True
            if step.hold:
                if step.new_run:
                    p1_anchor = np.asarray(goal_now, dtype=np.float64).copy()
                if step.gripper is None:
                    step.gripper = gripper_now
                return round_rules.hold("goal", step.gripper, p1_anchor, eef_now), True
            return step.action, False

        t = 0
        execution_steps = 0
        wait_steps_executed = 0
        policy_calls = 0
        done = False

        planned_exec_lens = []
        actual_exec_lens = []

        raw_min = float("inf")
        raw_max = float("-inf")
        exec_min = float("inf")
        exec_max = float("-inf")

        raw_oor_translation = 0
        raw_oor_rotation = 0
        raw_oor_gripper = 0
        raw_values = 0

        exec_oor_translation = 0
        exec_oor_rotation = 0
        exec_oor_gripper = 0
        effective_oor_translation = 0
        effective_oor_rotation = 0
        effective_oor_gripper = 0
        exec_values = 0

        first_action_shape = None

        start_wall = time.time()

        try:
            # cf arms: the same simulated seconds as every other arm (fewer seconds per action), not the same number of actions
            while (sim_seconds < MAX_STEPS[args.suite] * 0.05 if args.condition in base_rules.CF_HZ else t < MAX_STEPS[args.suite] + WAIT_STEPS):

                if t < WAIT_STEPS:
                    if discovery is None:
                        obs, reward, done, info = env.step(DUMMY)
                    else:
                        obs, reward, done, info = discovery.step(obs, DUMMY, t, None, None, None)
                    width_prev, width_now = width_now, gripper_width(obs["robot0_gripper_qpos"])
                    wait_steps_executed += 1
                    t += 1
                    if done:
                        break
                    continue

                img = np.ascontiguousarray(
                    obs["agentview_image"][::-1, ::-1]
                )

                wrist = np.ascontiguousarray(
                    obs["robot0_eye_in_hand_image"][::-1, ::-1]
                )

                img = image_tools.convert_to_uint8(
                    image_tools.resize_with_pad(
                        img,
                        RESIZE,
                        RESIZE,
                    )
                )

                wrist = image_tools.convert_to_uint8(
                    image_tools.resize_with_pad(
                        wrist,
                        RESIZE,
                        RESIZE,
                    )
                )

                wait_hold_now = False
                if args.condition in WAIT7_CONDITIONS | R7_CONDITIONS | set(ROUND_WAIT) and wait_remaining > 0:
                    # Arm d: fixed hold after an executed gripper switch; plan paused, no query.
                    if args.condition in ROUND_WAIT:
                        action_plan.appendleft(round_rules.hold(
                            ROUND_HOLD_MODE[args.condition], last_gripper_value, hold_anchor, obs["robot0_eef_pos"]))
                    else:
                        action_plan.appendleft(hold_action(last_gripper_value))
                    wait_remaining -= 1
                    wait_hold_now = True
                    wait_hold_active_steps.append(execution_steps)

                if (not action_plan and args.condition in DEFER_RULES and policy_calls > 0
                        and holds_in_row < DEFER_MAX_HOLDS and DEFER_RULES[args.condition](width_prev, width_now)):
                    # Defer the query while the fingers move; hold the arm and keep the gripper command.
                    action_plan.append(hold_action(last_gripper_value))
                    holds_in_row += 1
                    defer_hold_active_steps.append(execution_steps)

                if p1 is not None and not p1.needs_query():
                    # P1: next control step of the cursor executor (motion or hold); no query.
                    p1_step = next_p1_step()
                    _p1_action, _p1_hold = p1_action(p1_step, last_gripper_value, obs["robot0_eef_pos"],
                                                     env.robots[0].controller.goal_pos)
                    action_plan.append(_p1_action)
                    if _p1_hold:
                        wait_hold_now = True
                        wait_hold_active_steps.append(execution_steps)

                if not action_plan:
                    holds_in_row = 0

                    state = np.concatenate(
                        (
                            obs["robot0_eef_pos"],
                            quat2axisangle(obs["robot0_eef_quat"]),
                            obs["robot0_gripper_qpos"],
                        )
                    )

                    element = {
                        "observation/image": img,
                        "observation/wrist_image": wrist,
                        "observation/state": state,
                        "prompt": str(task.language),
                        "audit_context": np.asarray(
                            [policy_seed, policy_calls],
                            dtype=np.int32,
                        ),
                    }

                    capture_sim_time = float(env.sim.data.time)
                    capture_active = execution_steps
                    capture_cursor = source_cursor
                    latency_gripper = last_gripper_value
                    wait_record = {"ordinal": policy_calls, "capture_sim_time": capture_sim_time,
                                   "capture_active": capture_active, "cursor_before": capture_cursor,
                                   "gripper": latency_gripper, "wait_steps": 0}
                    if LATENCY_STEPS:
                        controller = env.robots[0].controller
                        with hold_osc_goal(controller) as (position_goal, orientation_goal):
                            wait_record["position_goal"] = position_goal.tolist()
                            wait_record["orientation_goal"] = orientation_goal.tolist()
                            for _ in range(LATENCY_STEPS):
                                hold = latency_hold_action(latency_gripper)
                                if args.condition == "tve2":
                                    width_now = gripper_width(obs["robot0_gripper_qpos"])
                                before_time = float(env.sim.data.time)
                                if discovery is None:
                                    obs, reward, done, info = env.step(hold.tolist())
                                else:
                                    discovery.execution_phase = {"latency_wait": True, "cursor": source_cursor,
                                                                 "query_ordinal": policy_calls}
                                    obs, reward, done, info = discovery.step(
                                        obs, hold, WAIT_STEPS + execution_steps + latency_wait_steps,
                                        None, policy_calls, None)
                                assert abs(float(env.sim.data.time) - before_time - 0.05) < 1e-7
                                assert np.allclose(controller.goal_pos, position_goal, rtol=0, atol=1e-12)
                                assert np.allclose(controller.goal_ori, orientation_goal, rtol=0, atol=1e-12)
                                latency_wait_steps += 1
                                wait_record["wait_steps"] += 1
                                sim_seconds += 0.05
                                if done:
                                    first_goal_sim_seconds = sim_seconds
                                    break
                        width_prev, width_now = width_now, gripper_width(obs["robot0_gripper_qpos"])
                    assert source_cursor == capture_cursor and last_gripper_value == latency_gripper
                    wait_record["activation_sim_time"] = float(env.sim.data.time)
                    latency_records.append(wait_record)
                    if done:
                        break
                    result = client.infer(element)

                    raw = np.asarray(
                        result["actions"],
                        dtype=np.float32,
                    )

                    if raw.shape != (10, 7):
                        raise RuntimeError(
                            "INVALID_ACTION_SHAPE %r" % (raw.shape,)
                        )

                    if not np.isfinite(raw).all():
                        raise RuntimeError("INVALID_ACTION_NONFINITE")

                    query_ordinal = policy_calls
                    current_query_ordinal = query_ordinal
                    source_cursor = 0.0
                    current_raw_chunk_hash = sha256_array(raw)

                    if first_action_shape is None:
                        first_action_shape = list(raw.shape)

                    policy_calls += 1

                    raw_min = min(raw_min, float(raw.min()))
                    raw_max = max(raw_max, float(raw.max()))

                    raw_oor_translation += int(
                        np.sum(np.abs(raw[:, 0:3]) > 1.0)
                    )
                    raw_oor_rotation += int(
                        np.sum(np.abs(raw[:, 3:6]) > 1.0)
                    )
                    raw_oor_gripper += int(
                        np.sum(np.abs(raw[:, 6:7]) > 1.0)
                    )
                    raw_values += raw.size

                    freespeed_score = None
                    freespeed_factor = None
                    selected_indices = None
                    if args.condition in {"fs2p0", "fs3p0", "fs3wait7", "fs2wait7"}:
                        execute, freespeed_score, freespeed_factor, selected_indices = freespeed(raw, int(cond["speed"]))
                    elif args.condition == "fs4p0":
                        execute, freespeed_score, freespeed_factor, selected_indices = freespeed_rho(raw, 4)
                    elif args.condition == "fsref":
                        execute = reference(raw)
                        selected_indices = list(range(8))
                    elif args.condition == "vanilla2p0":
                        execute = vanilla_2x(raw)
                        selected_indices = [0, 2, 4, 6]
                    elif args.condition == "normal":
                        execute = raw[:5].copy()

                    elif args.condition in NATIVE_SPEED_CONDITIONS:
                        # Explicit bypass of numeric retimer.
                        execute = raw.copy()

                    elif args.condition == "rt1q3":
                        # Native speed, re-query every 3 steps.
                        execute = raw[:3].copy()

                    elif args.condition == "rt3slow":
                        execute, slow_switch = slow_plan(raw, float(np.sign(last_gripper_value)))
                        if slow_switch is not None:
                            slow_query_ordinals.append(query_ordinal)

                    elif args.condition in EVSLOW_CONDITIONS and evslow_remaining > 0:
                        # Inside an event-slowdown window: raw source steps at 1x up to the window end.
                        execute = abl2_rules.evslow_query(raw, evslow_remaining)
                        evslow_query_ordinals.append(query_ordinal)

                    else:
                        # rt2p0, rt2p5, rt3p0, rt3lock, rt3defer: frozen runtime retime.
                        execute = runtime_retime(
                            raw,
                            cond["speed"],
                            cond["exec_len"],
                        )

                    slow_chunk = args.condition == "rt3slow" and slow_switch is not None
                    evslow_chunk = bool(evslow_query_ordinals) and evslow_query_ordinals[-1] == query_ordinal
                    if evslow_chunk:
                        if execute.shape[1] != 7 or not 1 <= execute.shape[0] <= 10:
                            raise RuntimeError("INVALID_EVSLOW_EXEC_SHAPE %r" % (execute.shape,))
                    elif slow_chunk:
                        if execute.shape[1] != 7 or not 8 <= execute.shape[0] <= 10:
                            raise RuntimeError("INVALID_SLOW_EXEC_SHAPE %r" % (execute.shape,))
                    elif execute.shape != (cond["exec_len"], 7):
                        raise RuntimeError(
                            "INVALID_EXEC_SHAPE %r"
                            % (execute.shape,)
                        )

                    if not np.isfinite(execute).all():
                        raise RuntimeError("INVALID_EXEC_NONFINITE")

                    if args.condition in ROUND_LEAD:
                        # CLOSE lead: arm rows unchanged, OPEN never advanced, no hold.
                        execute, events = round_rules.close_lead(execute, last_executed_sign, ROUND_LEAD[args.condition])
                        for event in events:
                            event.update(query_ordinal=query_ordinal, active_step=execution_steps)
                        lead_events.extend(events)

                    if discovery is not None:
                        query_speed = 1.0 if args.condition in NATIVE_SPEED_CONDITIONS | {"rt1q3"} or slow_chunk or evslow_chunk else float(cond["speed"] or 1.0)
                        discovery.query(raw, execute, previous_raw, result, img, wrist, state,
                                        query_ordinal, execution_steps, args.condition, speed=query_speed)
                        discovery.queries[-1]["physical_step"] = WAIT_STEPS + execution_steps + latency_wait_steps
                        discovery.queries[-1]["capture_sim_time"] = capture_sim_time
                        discovery.queries[-1]["activation_sim_time"] = float(env.sim.data.time)
                        discovery.queries[-1]["capture_physical_step"] = (WAIT_STEPS + execution_steps + latency_wait_steps
                                                                         - wait_record["wait_steps"])
                    previous_raw = raw.copy()

                    query_records.append(
                        {
                            "query_ordinal": query_ordinal,
                            "physical_step": wait_steps_executed + execution_steps + latency_wait_steps,
                            "active_step": execution_steps,
                            "future_key_id": POLICY_KEY_ID,
                            "policy_seed": policy_seed,
                            "raw_chunk_hash": current_raw_chunk_hash,
                            "generated_actions": raw.tolist(),
                            "observation_input_hash": round_rules.input_hash(img, wrist, state),
                            "executed_chunk_hash": sha256_array(execute),
                            "freespeed_cosine_inconsistency": freespeed_score,
                            "freespeed_scale_factor": freespeed_factor,
                            "selected_source_indices": selected_indices,
                            "server_audit_seed": result.get("audit_seed"),
                            "server_audit_query_ordinal": result.get("audit_query_id"),
                            "server_audit_key": (
                                np.asarray(result["audit_key"]).tolist()
                                if result.get("audit_key") is not None
                                else None
                            ),
                        }
                    )

                    last_execute = np.asarray(execute, dtype=np.float32).copy()
                    planned_exec_lens.append(len(execute))
                    actual_exec_lens.append(0)

                    if p1 is not None:
                        # P1: the resampled chunk above is the nominal 3x record only; steps come from the executor.
                        p1.new_chunk(raw)
                        p1_step = next_p1_step()
                        _p1_action, _p1_hold = p1_action(p1_step, last_gripper_value, obs["robot0_eef_pos"],
                                                         env.robots[0].controller.goal_pos)
                        action_plan.append(_p1_action)
                        if _p1_hold:
                            wait_hold_now = True
                            wait_hold_active_steps.append(execution_steps)
                    else:
                        action_plan.extend(execute)

                action = np.asarray(
                    action_plan.popleft(),
                    dtype=np.float32,
                )

                if args.condition in STOPARM_CONDITIONS:
                    # Arm c: while the fingers move, discard the arm action (keep gripper); query unchanged.
                    if gripper_moving(width_prev, width_now):
                        if stop_run < STOP_ARM_MAX:
                            action = stop_arm(action)
                            stoparm_active_steps.append(execution_steps)
                        stop_run += 1
                    else:
                        stop_run = 0

                if lock is not None:
                    action, overridden = lock.apply(action)
                    if overridden:
                        lock_override_steps.append(execution_steps)

                evslow_step = args.condition in EVSLOW_CONDITIONS and evslow_remaining > 0
                debounce_step = args.condition in DEBOUNCE_CONDITIONS and debounce_remaining > 0
                if debounce_step:
                    # Gripper debounce: keep the post-switch gripper command; arm and query unchanged.
                    if float(np.sign(action[6])) != float(np.sign(debounce_value)):
                        debounce_overrides.append(execution_steps)
                    action = action.copy()
                    action[6] = debounce_value
                    debounce_remaining -= 1
                    debounce_steps.append(execution_steps)

                source_advance = 0.0 if wait_hold_now else (1.0 if evslow_step else float(cond["speed"] or 1.0))
                if p1 is not None:
                    source_cursor = p1_step.u0
                    source_advance = 0.0 if p1_step.hold else p1_step.u1 - p1_step.u0
                phase = {"control_hz": p1_step.hz if p1 is not None else None, "source_cursor_before": source_cursor,
                         "source_cursor_after": source_cursor + source_advance,
                         "source_advance": source_advance, "hold": wait_hold_now,
                         "evslow": evslow_step, "evslow_remaining_before": evslow_remaining,
                         "query_ordinal": current_query_ordinal,
                         "gripper_source_index": None if wait_hold_now else int(source_cursor + source_advance) - 1}
                if p1 is not None:
                    phase.update(gripper_source_index=p1_step.gidx, p1_kind=p1_step.kind, p1_speed=p1_step.speed,
                                 p1_chunk=p1.chunk, hold=bool(p1_step.hold))
                if discovery is not None:
                    discovery.execution_phase = phase
                source_cursor += source_advance
                step_records.append(
                    {
                        "physical_step": wait_steps_executed + execution_steps + latency_wait_steps,
                        "active_step": execution_steps,
                        "query_ordinal": current_query_ordinal,
                        "raw_chunk_hash": current_raw_chunk_hash,
                        "execution_phase": phase,
                        "executed_action_hash": sha256_array(action),
                        "sent_action": action.tolist(),
                    }
                )

                exec_min = min(exec_min, float(action.min()))
                exec_max = max(exec_max, float(action.max()))
                exec_oor_translation += int(np.sum(np.abs(action[0:3]) > 1.0))
                exec_oor_rotation += int(np.sum(np.abs(action[3:6]) > 1.0))
                exec_oor_gripper += int(np.abs(action[6]) > 1.0)
                effective_oor_translation += int(
                    np.sum(np.abs(action[0:3]) > effective_arm_limit)
                )
                effective_oor_rotation += int(
                    np.sum(np.abs(action[3:6]) > effective_arm_limit)
                )
                effective_oor_gripper += int(np.abs(action[6]) > 1.0)
                exec_values += action.size
                if evslow_step:
                    slow_window_steps += 1
                eef_before_step = np.asarray(obs["robot0_eef_pos"], dtype=np.float64).copy()
                source_steps_total += source_advance
                if (args.condition in round_rules.DYNAMIC_ARMS and not first_close_seen and not wait_hold_now
                        and float(np.sign(action[6])) == round_rules.CLOSE and last_executed_sign != round_rules.CLOSE):
                    first_close_record = {"active_step": execution_steps, "state_hash_before": round_rules.sim_state_hash(env),
                                          "query_ordinal": current_query_ordinal, "source_cursor_before": phase["source_cursor_before"],
                                          "raw_chunk": np.asarray(raw).tolist(), "resampled_chunk": last_execute.tolist(),
                                          "remaining_queue": [np.asarray(x).tolist() for x in action_plan]}

                step_hz = (p1_step.hz or base_rules.NOMINAL_HZ) if p1 is not None else base_rules.NOMINAL_HZ
                if step_hz != base_rules.NOMINAL_HZ or args.condition in base_rules.CF_HZ:
                    env.env.control_timestep = 1.0 / step_hz   # SAIL env.step(a, control_freq=...): same action, fewer substeps
                sim_seconds += int(env.env.control_timestep / env.env.model_timestep) * env.env.model_timestep
                hold_goal = p1 is not None and p1_step.kind == "matched_hold"
                with hold_osc_goal(env.robots[0].controller) if hold_goal else nullcontext():
                    if discovery is None:
                        obs, reward, done, info = env.step(action.tolist())
                    else:
                        obs, reward, done, info = discovery.step(
                            obs, action, wait_steps_executed + execution_steps + latency_wait_steps, execution_steps,
                            current_query_ordinal, actual_exec_lens[-1])

                if lock is not None:
                    lock.executed(action[6])
                new_sign = float(np.sign(action[6]))
                switched = new_sign != last_executed_sign
                if switched:
                    switch_steps.append(execution_steps)
                if (args.condition in WAIT7_CONDITIONS and not wait_hold_now and switched
                        and abl2_rules.wait_direction_ok(WAIT_DIRECTION.get(args.condition), new_sign)):
                    wait_remaining = FIXED_WAIT_STEPS
                if p1 is not None:
                    if args.condition == "tve2" or getattr(p1, "value_model", None):
                        p1.history.append(step_records[-1]["sent_action"])
                        p1.history = p1.history[-8:]
                    p1_holds = p1.after_step(p1_step, switched, new_sign)
                    if switched:
                        switch_records.append({"active_step": execution_steps, "type": "close" if new_sign > 0 else "open",
                                               "source_cursor_before": phase["source_cursor_before"], "p1_kind": p1_step.kind,
                                               "p1_chunk": p1.chunk, "holds_scheduled": p1_holds,
                                               "finger_qpos_after": np.asarray(obs["robot0_gripper_qpos"]).tolist()})
                    elif p1_holds:
                        switch_records.append({"active_step": execution_steps, "type": "lead_anchor", "p1_kind": p1_step.kind,
                                               "p1_chunk": p1.chunk, "holds_scheduled": p1_holds})
                if (args.condition in ROUND_WAIT and not wait_hold_now and switched
                        and round_rules.trigger_ok(args.condition, new_sign)):
                    wait_remaining = round_rules.hold_steps_for(args.condition, new_sign, first_close_seen)
                    if args.condition in round_rules.DYNAMIC_ARMS:
                        switch_records.append({"active_step": execution_steps, "type": "close" if new_sign > 0 else "open",
                                               "first_close": bool(new_sign > 0 and not first_close_seen),
                                               "source_cursor_before": phase["source_cursor_before"],
                                               "visible_source_steps_before_event": phase["source_cursor_before"],
                                               "query_ordinal": current_query_ordinal, "hold_assigned": wait_remaining,
                                               "finger_qpos_after": np.asarray(obs["robot0_gripper_qpos"]).tolist()})
                    if new_sign > 0:
                        first_close_seen = True
                    # Read-only anchors: EEF before the switch step (lock) or the OSC position goal now (goal).
                    hold_anchor = round_rules.anchor(ROUND_HOLD_MODE[args.condition], eef_before_step,
                                                     env.robots[0].controller.goal_pos)
                    hold_events.append({"active_step": execution_steps, "sign": new_sign,
                                        "mode": ROUND_HOLD_MODE[args.condition], "steps": wait_remaining,
                                        "anchor": None if hold_anchor is None else hold_anchor.tolist(),
                                        "eef_before_switch": eef_before_step.tolist()})
                if args.condition in ROUND_REQUERY and wait_hold_now and wait_remaining == 0:
                    # Hold over: drop the paused plan so the next step queries a fresh chunk.
                    action_plan.clear()
                    requery_steps.append(execution_steps)
                if state_hash_trace is not None:
                    state_hash_trace.append(round_rules.sim_state_hash(env))
                if (args.condition in R7_CONDITIONS and not wait_hold_now and wait_remaining == 0
                        and r7_u[execution_steps] < abl2_rules.R7_P[cond["speed"]]):
                    # R7: event-independent 7-step hold, pre-drawn uniform per active step.
                    wait_remaining = FIXED_WAIT_STEPS
                    r7_hold_starts.append(execution_steps)
                if evslow_step:
                    evslow_remaining -= 1
                elif args.condition in EVSLOW_CONDITIONS and switched:
                    # Version B: drop the rest of the retimed plan; uncovered source of this chunk at 1x.
                    segment, covered = abl2_rules.evslow_segment(
                        raw, actual_exec_lens[-1] + 1, cond["speed"], abl2_rules.EVSLOW_WINDOW[cond["speed"]])
                    action_plan.clear()
                    action_plan.extend(segment)
                    evslow_remaining = abl2_rules.EVSLOW_WINDOW[cond["speed"]]
                    evslow_windows.append({"active_step": execution_steps, "query_ordinal": current_query_ordinal,
                                           "covered_source": covered, "segment_len": len(segment)})
                if args.condition in DEBOUNCE_CONDITIONS and not debounce_step and switched:
                    debounce_remaining, debounce_value = abl2_rules.DEBOUNCE_STEPS, float(action[6])
                last_executed_sign = float(np.sign(action[6]))
                last_gripper_value = float(action[6])
                width_prev, width_now = width_now, gripper_width(obs["robot0_gripper_qpos"])
                if args.condition in ABL2_CONDITIONS | ROUND_CONDITIONS:
                    gripper_trace.append([float(action[6]), width_now, width_now - width_prev])

                execution_steps += 1
                actual_exec_lens[-1] += 1

                if done:
                    first_goal_sim_seconds = sim_seconds
                    break

                t += 1

        except Exception as exc:
            if discovery is not None:
                discovery.close()
            err = {
                "protocol_version": PROTOCOL_VERSION,
                "suite": args.suite,
                "task_id": args.task_id,
                "condition": args.condition,
                "init_idx": init_idx,
                "error": repr(exc),
                "traceback": traceback.format_exc(),
            }

            err_path = out_path.with_suffix(
                out_path.suffix + ".error"
            )

            err_path.write_text(
                json.dumps(err, indent=2),
                encoding="utf-8",
            )

            print("INFRA_ERROR", json.dumps(err), flush=True)
            raise

        termination_reason = "success" if done else "timeout"
        discovery_report = discovery.finish(done) if discovery is not None else None

        controller_config = {
            "controller_type": "%s.%s"
            % (
                env.robots[0].controller.__class__.__module__,
                env.robots[0].controller.__class__.__name__,
            ),
            "effective_arm_limits": executor_limits,
        }
        controller_config_hash = sha256_json(controller_config)
        row = {
            "protocol_version": PROTOCOL_VERSION,
            "run_uuid": run_uuid,
            "timestamp_utc": timestamp_utc,
            "git_commit": args.git_commit,
            "evaluator_sha256": evaluator_sha256,
            "retimer_sha256": retimer_sha256,
            "freespeed_sha256": freespeed_sha256,
            "controller_config_hash": controller_config_hash,
            "controller_config": controller_config,
            "checkpoint_hash": args.checkpoint_hash,
            "server_fingerprint": args.server_fingerprint,
            "hostname": socket.gethostname(),
            "gpu_id": args.gpu_id,
            "node": args.executor,

            "suite": args.suite,
            "task_id": args.task_id,
            "task_language": str(task.language),
            "init_idx": init_idx,
            "seed": SEED,

            "condition": args.condition,
            "treatment": "%s-%s" % (args.condition, args.executor),
            "executor_limits": executor_limits,
            "requested_speed": None if args.condition == "tve2" else cond["speed"],
            "prediction_horizon": PRED_H,
            "exec_len": None if args.condition == "tve2" else cond["exec_len"],
            "source_coverage": None if args.condition == "tve2" else cond["coverage"],
            "retime": cond["retime"],

            "first_action_shape": first_action_shape,

            "success": bool(done),
            "termination_reason": termination_reason,
            "physical_latency": {"requested_steps_per_query": LATENCY_STEPS, "actual_wait_steps": latency_wait_steps,
                                 "records": latency_records, "goal_sim_seconds": first_goal_sim_seconds,
                                 "success_by_physical_deadline": bool(done and sim_seconds <= MAX_STEPS[args.suite] * 0.05 + 1e-8),
                                 "active_seconds": execution_steps * 0.05, "total_physical_seconds": sim_seconds},

            "execution_steps": execution_steps,
            "wait_steps": wait_steps_executed,
            "active_step_deadline": MAX_STEPS[args.suite],
            "simulated_seconds": execution_steps / CONTROL_HZ,
            "total_simulated_seconds": (
                execution_steps + wait_steps_executed
            ) / CONTROL_HZ,
            "terminal_event_step": execution_steps if done else MAX_STEPS[args.suite],
            "terminal_event_type": None if done else "deadline_timeout",
            "policy_calls": policy_calls,
            "lock_overrides": len(lock_override_steps) if args.condition == "rt3lock" else None,
            "lock_override_active_steps": lock_override_steps if args.condition == "rt3lock" else None,
            "defer_hold_steps": len(defer_hold_active_steps) if args.condition in DEFER_RULES else None,
            "defer_hold_active_steps": defer_hold_active_steps if args.condition in DEFER_RULES else None,
            "stoparm_active_steps": stoparm_active_steps if args.condition in STOPARM_CONDITIONS else None,
            "wait_hold_active_steps": wait_hold_active_steps if args.condition in WAIT7_CONDITIONS | R7_CONDITIONS | set(ROUND_WAIT) else None,
            "round_counters": {
                "query_count": policy_calls,
                "hold_steps": len(wait_hold_active_steps),
                "slow_window_steps": slow_window_steps,
                "requery_count": len(requery_steps),
                "source_steps": source_steps_total,
                "sim_seconds": sim_seconds,
                "switches": len(switch_steps),
            },
            "round": ({
                "hold_events": hold_events,
                "close_lead_events": lead_events,
                "requery_active_steps": requery_steps,
                "switch_records": switch_records,
                "first_close_record": first_close_record,
                "first_close_dose": round_rules.FIRST_CLOSE_DOSE.get(args.condition),
                "executed_switch_steps": switch_steps,
                "gripper_patch": gripper_patch,
                "gripper_trace": gripper_trace,
                "rules_sha256": hashlib.sha256(pathlib.Path(round_rules.__file__).read_bytes()).hexdigest(),
                "p1_events": p1.events if p1 is not None else None,
                "p1_rules_sha256": hashlib.sha256(pathlib.Path(p1_rules.__file__).read_bytes()).hexdigest() if p1 is not None else None,
            } if args.condition in ROUND_CONDITIONS else None),
            "state_hash_trace": state_hash_trace,
            "slow_chunks": len(slow_query_ordinals) if args.condition == "rt3slow" else None,
            "slow_query_ordinals": slow_query_ordinals if args.condition == "rt3slow" else None,
            "abl2": ({
                "executed_switch_steps": switch_steps,
                "r7_hold_starts": r7_hold_starts if args.condition in R7_CONDITIONS else None,
                "r7_p": abl2_rules.R7_P[cond["speed"]] if args.condition in R7_CONDITIONS else None,
                "wait_direction": WAIT_DIRECTION.get(args.condition),
                "evslow_windows": evslow_windows if args.condition in EVSLOW_CONDITIONS else None,
                "evslow_query_ordinals": evslow_query_ordinals if args.condition in EVSLOW_CONDITIONS else None,
                "debounce_steps": debounce_steps if args.condition in DEBOUNCE_CONDITIONS else None,
                "debounce_overrides": debounce_overrides if args.condition in DEBOUNCE_CONDITIONS else None,
                "gripper_patch": gripper_patch,
                "gripper_trace": gripper_trace,
                "rules_sha256": hashlib.sha256(pathlib.Path(abl2_rules.__file__).read_bytes()).hexdigest(),
            } if args.condition in ABL2_CONDITIONS else None),
            "source_trajectory_id": None,
            "branch_state_id": None,
            "future_key": {
                "key_id": POLICY_KEY_ID,
                "policy_seed": policy_seed,
                "derivation": "sha256(protocol,suite,task_id,init_id,key_id)[:31 bits]",
                "query_noise": "SeededPolicy fold_in(policy_seed, relative_query_ordinal)",
            },
            "query_records": query_records,
            "step_records": step_records,
            "discovery_episode_path": str(discovery.directory) if discovery_report is not None else None,

            "planned_exec_lens": planned_exec_lens,
            "actual_exec_lens": actual_exec_lens,

            "raw_action_min": raw_min if math.isfinite(raw_min) else None,
            "raw_action_max": raw_max if math.isfinite(raw_max) else None,
            "executed_action_min": exec_min if math.isfinite(exec_min) else None,
            "executed_action_max": exec_max if math.isfinite(exec_max) else None,

            "raw_oor_translation": raw_oor_translation,
            "raw_oor_rotation": raw_oor_rotation,
            "raw_oor_gripper": raw_oor_gripper,
            "raw_action_values": raw_values,

            "executed_oor_translation": exec_oor_translation,
            "executed_oor_rotation": exec_oor_rotation,
            "executed_oor_gripper": exec_oor_gripper,
            "executed_action_values": exec_values,
            "executed_oor_reference": "Executor-A arm input range [-1,1]",
            "executed_oor_translation_fraction": (
                exec_oor_translation / (execution_steps * 3)
                if execution_steps
                else None
            ),
            "executed_oor_rotation_fraction": (
                exec_oor_rotation / (execution_steps * 3)
                if execution_steps
                else None
            ),
            "executed_oor_gripper_fraction": (
                exec_oor_gripper / execution_steps if execution_steps else None
            ),
            "effective_oor_translation": effective_oor_translation,
            "effective_oor_rotation": effective_oor_rotation,
            "effective_oor_gripper": effective_oor_gripper,
            "effective_oor_arm_limit": effective_arm_limit,
            "effective_oor_translation_fraction": (
                effective_oor_translation / (execution_steps * 3)
                if execution_steps
                else None
            ),
            "effective_oor_rotation_fraction": (
                effective_oor_rotation / (execution_steps * 3)
                if execution_steps
                else None
            ),
            "effective_oor_gripper_fraction": (
                effective_oor_gripper / execution_steps if execution_steps else None
            ),

            "wall_seconds": time.time() - start_wall,

            # Formal jobs do not save thousands of MP4s.
            "video_path": None,
        }

        if sum(actual_exec_lens) != execution_steps:
            raise RuntimeError(
                "execution accounting mismatch: %d != %d"
                % (sum(actual_exec_lens), execution_steps)
            )
        if exec_values != execution_steps * 7:
            raise RuntimeError(
                "executed-action accounting mismatch: %d != %d"
                % (exec_values, execution_steps * 7)
            )

        append_jsonl(out_path, row)

        print(
            "EPISODE_DONE",
            args.suite,
            "task=%d" % args.task_id,
            args.condition,
            "init=%d" % init_idx,
            "success=%s" % bool(done),
            "steps=%d" % execution_steps,
            "calls=%d" % policy_calls,
            "wall=%.1f" % row["wall_seconds"],
            flush=True,
        )

    print("JOB_COMPLETE", str(out_path), flush=True)

    # Important:
    # OSMesa/PyOpenGL on this leased node raises free(): invalid pointer
    # during C-extension teardown after otherwise valid rollout completion.
    # All JSONL data have already been flushed + fsync'd.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
