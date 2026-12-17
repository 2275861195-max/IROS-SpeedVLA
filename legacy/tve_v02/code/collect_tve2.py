"""Run a matched family of rollouts against one already-running LIBERO policy server."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from train_tve2 import decisions, pair
from tve2 import CANDIDATES


def collect(root, cfg, evaluator_args):
    cfg = {"record_physical": True, **cfg}
    root.mkdir(parents=True, exist_ok=False)

    def run(name, config):
        config_path = root / (name + ".json")
        config_path.write_text(json.dumps(config))
        output = root / (name + ".jsonl")
        command = [
            sys.executable,
            str(Path(__file__).with_name("eval_round.py")),
            "--condition",
            "tve2",
            "--executor",
            "B",
            "--output",
            str(output),
            *evaluator_args,
        ]
        env = dict(
            os.environ,
            ROUND_STATE_HASH="1",
            TVE_CONFIG=str(config_path),
            PILOT_LATENCY_STEPS="0",
        )
        subprocess.run(command, env=env, check=True)
        return json.loads(output.read_text())

    ref = run("ref", cfg)
    _, events = decisions(ref)
    records = []
    for e in events:
        index = e["index"]
        item = {"ref": "ref.jsonl", "index": index}
        for rate in CANDIDATES:
            name = f"fork_{index}_{rate}"
            alt = run(name, dict(cfg, force=[index, rate]))
            pair(ref, alt, index, rate)
            item[str(rate)] = name + ".jsonl"
        records.append(json.dumps(item))
    if not records:
        raise ValueError("no eligible segments")
    (root / "pairs.jsonl").write_text("\n".join(records) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--init", type=int, required=True)
    args, extra = parser.parse_known_args()
    if any(
        arg.split("=")[0]
        in {"--init-start", "--init-end", "--condition", "--executor", "--output"}
        for arg in extra
    ):
        parser.error(
            "collector controls the condition, executor, init range and output"
        )
    cfg = json.loads(args.config.read_text())
    if set(cfg) - {
        "record_physical",
        "open_window",
        "close_window",
        "coverage",
        "open_rate",
        "closed_rate",
    } or any(cfg.get(k, 3) != 3 for k in ("open_rate", "closed_rate")):
        parser.error("expected a fixed 3x reference")
    collect(
        args.root,
        cfg,
        ["--init-start", str(args.init), "--init-end", str(args.init), *extra],
    )
