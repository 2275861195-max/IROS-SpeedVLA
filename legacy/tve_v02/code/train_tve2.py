"""Train from matched 3x reference / single-segment forks. One episode per file."""

import argparse
import json
from pathlib import Path
from collections import Counter

import numpy as np

from tve2 import CANDIDATES, MODES, REFERENCE, inputs
from p1_rules import DT
from provenance import sha256_json


def decisions(row):
    events = row["round"]["p1_events"]
    cfg = events[0]
    if (
        row["condition"] != "tve2"
        or cfg["kind"] != "tve_config"
        or cfg["model_sha256"] is not None
        or cfg["rates"] != [REFERENCE] * 2
        or row["physical_latency"]["requested_steps_per_query"] != 0
        or row["termination_reason"] != ("success" if row["success"] else "timeout")
        or not row["state_hash_trace"]
        or len(row["state_hash_trace"]) != row["execution_steps"]
        or len(row["step_records"]) != row["execution_steps"]
        or not np.isclose(row["simulated_seconds"], DT * row["execution_steps"])
    ):
        raise ValueError(
            "expected complete TVE2 episode with state hashes, no model or latency"
        )
    return cfg, [e for e in events if e["kind"] == "tve_decision"]


def pair(ref, alt, index, rate, mode="action"):
    cfg, a = decisions(ref)
    other, b = decisions(alt)
    if cfg["force"] is not None or other != dict(cfg, force=[index, rate]):
        raise ValueError("wrong forced branch")
    for key in (
        "suite",
        "task_id",
        "init_idx",
        "seed",
        "future_key",
        "active_step_deadline",
        "checkpoint_hash",
        "controller_config_hash",
        "evaluator_sha256",
        "server_fingerprint",
    ):
        if ref[key] != alt[key]:
            raise ValueError("pair mismatch: " + key)
    if (
        index < 0
        or index >= min(len(a), len(b))
        or a[:index] != b[:index]
        or b[index] != dict(a[index], rate=rate)
    ):
        raise ValueError("branch did not match or reach the target segment")
    t, q = a[index]["step"], a[index]["chunk"]
    if ref["state_hash_trace"][:t] != alt["state_hash_trace"][:t]:
        raise ValueError("state mismatch")
    for x, y in zip(ref["step_records"][:t], alt["step_records"][:t]):
        if x["executed_action_hash"] != y["executed_action_hash"]:
            raise ValueError("action mismatch")
    for i in range(q + 1):
        x, y = ref["query_records"][i], alt["query_records"][i]
        if any(
            x[k] != y[k]
            for k in ("observation_input_hash", "raw_chunk_hash", "policy_seed")
        ):
            raise ValueError("query mismatch")
    joint = bool(ref["success"] and alt["success"])
    seconds = (alt["execution_steps"] - ref["execution_steps"]) * DT if joint else None
    x = inputs(a[index]["x"], a[index].get("physical"), mode)
    return x, int(alt["success"]) - int(ref["success"]), joint, seconds


def ridge(x, y, w):
    if not len(y):
        raise ValueError("no joint successes for conditional time")
    mean = np.average(x, axis=0, weights=w)
    scale = np.sqrt(np.average((x - mean) ** 2, axis=0, weights=w))
    scale[scale < 1e-7] = 1
    z = (x - mean) / scale
    bias = float(np.average(y, weights=w))
    xt = z.T * w
    coef = np.linalg.solve(xt @ z + 10 * np.eye(z.shape[1]), xt @ (y - bias))
    return dict(mean=mean.tolist(), scale=scale.tolist(), bias=bias, coef=coef.tolist())


def records(path):
    files = sorted(path.rglob("pairs.jsonl")) if path.is_dir() else [path]
    for manifest in files:
        for line in manifest.read_text().splitlines():
            yield manifest.parent, json.loads(line)


def fit(manifest, mode="action"):
    samples = {rate: [] for rate in CANDIDATES}
    groups = []
    labels = {}
    protocol = None
    source = None
    ref_path = None
    for root, item in records(manifest):
        if ref_path != root / item["ref"]:
            ref_path = root / item["ref"]
            ref = json.loads(ref_path.read_text())
        cfg, _ = decisions(ref)
        identity = [
            ref[k]
            for k in ("checkpoint_hash", "server_fingerprint", "evaluator_sha256")
        ]
        if protocol is not None and (protocol != cfg or source != identity):
            raise ValueError("mixed protocols")
        protocol, source = cfg, identity
        group = (ref["suite"], ref["task_id"], ref["init_idx"])
        key = (group, ref["future_key"]["key_id"], item["index"])
        if key in labels:
            raise ValueError("duplicate branch")
        labels[key] = []
        groups.append(group)
        for rate in CANDIDATES:
            alt = json.loads((root / item[str(rate)]).read_text())
            sample = pair(ref, alt, item["index"], rate, mode)
            samples[rate].append(sample)
            labels[key].append(sample[1:])
    if not groups:
        raise ValueError("empty manifest")
    counts = Counter(groups)
    w = np.array([1 / counts[g] for g in groups])
    heads = {}
    for rate, data in samples.items():
        x, gain, joint, seconds = map(np.array, zip(*data))
        heads[str(rate)] = dict(
            success=ridge(x, gain, w),
            joint=ridge(x, joint, w),
            seconds=ridge(x[joint], seconds[joint].astype(float), w[joint]),
            joint_count=int(joint.sum()),
        )
    return dict(
        version="tve-0.2",
        mode=mode,
        coverage=protocol["coverage"],
        training_windows=protocol["windows"],
        source_hashes=source,
        paired_labels_sha256=sha256_json(sorted(labels.items())),
        train_tasks=sorted(set(g[:2] for g in groups)),
        starts=len(counts),
        pairs_per_rate=len(groups),
        heads=heads,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mode", choices=MODES, default="action")
    args = parser.parse_args()
    model = fit(args.manifest, args.mode)
    with args.output.open("x") as f:
        json.dump(model, f, allow_nan=False)
