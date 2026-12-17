#!/usr/bin/env python3
"""Aggregate Stage-1 JSONL logs into CSV and ready-to-paste Markdown tables."""

from __future__ import annotations

import argparse
import collections
import csv
import json
import pathlib
from typing import Dict, List, Tuple

import numpy as np


def _load_jsonl(paths: List[pathlib.Path]) -> List[dict]:
    rows = []
    for p in paths:
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
    return rows


def summarize_episodes(rows: List[dict]) -> List[dict]:
    # Index native_1x or s1_covdef_nogw baseline by (benchmark, policy, task, init, seed)
    native_steps: Dict[Tuple, int] = {}
    for r in rows:
        cond = r.get("condition", "")
        if r.get("success") and (cond == "native_1x" or cond.startswith("s1_")):
            key = (r["benchmark"], r["policy"], r["task_name"], r["init_id"], r["seed"])
            native_steps[key] = int(r["num_steps"])

    groups: Dict[Tuple[str, str, str, str], List[dict]] = collections.defaultdict(list)
    for r in rows:
        if "experiment" not in r:
            continue
        groups[(r["experiment"], r["benchmark"], r["policy"], r["condition"])].append(r)

    table = []
    for (exp, bench, pol, cond), items in sorted(groups.items()):
        n = len(items)
        sr = 100.0 * sum(1 for x in items if x["success"]) / max(n, 1)
        succ_steps = [x["num_steps"] for x in items if x["success"]]
        mean_steps = float(np.mean(succ_steps)) if succ_steps else float("nan")
        mean_queries = float(np.mean([x["num_queries"] for x in items]))

        # Paired realized speedup on jointly successful episodes
        num_nat = 0.0
        num_eval = 0.0
        paired_cnt = 0
        for x in items:
            if not x["success"]:
                continue
            key = (x["benchmark"], x["policy"], x["task_name"], x["init_id"], x["seed"])
            if key in native_steps and x["num_steps"] > 0:
                num_nat += native_steps[key]
                num_eval += x["num_steps"]
                paired_cnt += 1
        realized_speedup = (num_nat / num_eval) if paired_cnt > 0 and num_eval > 0 else float("nan")

        pos_p95 = float(np.mean([x["pos_err_p95_m"] for x in items])) * 1000.0  # mm
        perp_p95 = float(np.mean([x["perp_err_p95_m"] for x in items])) * 1000.0  # mm
        sat_pct = 100.0 * float(np.mean([x["sat_rate"] for x in items]))
        peak_acc = float(np.mean([x["peak_acc"] for x in items]))
        peak_jerk = float(np.mean([x["peak_jerk"] for x in items]))
        leads = [x["lead_time_steps"] for x in items if x.get("lead_time_steps") is not None]
        lead_med = float(np.median(leads)) if leads else float("nan")

        table.append(
            {
                "experiment": exp,
                "benchmark": bench,
                "policy": pol,
                "condition": cond,
                "episodes": n,
                "sr_pct": round(sr, 2),
                "realized_speedup": round(realized_speedup, 3) if not np.isnan(realized_speedup) else None,
                "mean_succ_steps": round(mean_steps, 1) if not np.isnan(mean_steps) else None,
                "mean_queries": round(mean_queries, 1),
                "pos_err_p95_mm": round(pos_p95, 2),
                "perp_err_p95_mm": round(perp_p95, 2),
                "sat_pct": round(sat_pct, 2),
                "peak_acc": round(peak_acc, 3),
                "peak_jerk": round(peak_jerk, 1),
                "lead_time_med": round(lead_med, 1) if not np.isnan(lead_med) else None,
            }
        )
    return table


def summarize_forks(rows: List[dict]) -> List[dict]:
    groups: Dict[Tuple[str, str], List[dict]] = collections.defaultdict(list)
    for r in rows:
        if "delta_success" not in r:
            continue
        groups[(r.get("benchmark", ""), r.get("policy", ""))].append(r)

    out = []
    for (bench, pol), items in sorted(groups.items()):
        n = len(items)
        sr_cont = 100.0 * sum(1 for x in items if x["continue_success"]) / max(n, 1)
        sr_req = 100.0 * sum(1 for x in items if x["requery_success"]) / max(n, 1)
        out.append(
            {
                "benchmark": bench,
                "policy": pol,
                "num_forks": n,
                "continue_sr_pct": round(sr_cont, 2),
                "requery_sr_pct": round(sr_req, 2),
                "delta_sr_pp": round(sr_req - sr_cont, 2),
                "mean_extra_steps": round(
                    float(np.mean([x["requery_steps"] - x["continue_steps"] for x in items])), 2
                ),
                "mean_extra_queries": round(
                    float(np.mean([x["requery_queries"] - x["continue_queries"] for x in items])), 2
                ),
            }
        )
    return out


def _to_markdown(rows: List[dict]) -> str:
    if not rows:
        return "_No records found._\n"
    cols = list(rows[0].keys())
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for r in rows:
        vals = ["-" if r[c] is None else str(r[c]) for c in cols]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize Stage-1 diagnostic JSONL outputs")
    parser.add_argument("--input-dir", type=pathlib.Path, required=True)
    parser.add_argument("--output-md", type=pathlib.Path, required=True)
    parser.add_argument("--output-csv", type=pathlib.Path, default=None)
    args = parser.parse_args()

    jsonl_files = sorted(args.input_dir.rglob("*.jsonl"))
    rows = _load_jsonl(jsonl_files)
    ep_table = summarize_episodes(rows)
    fork_table = summarize_forks(rows)

    md = ["# Stage-1 Diagnostic Summary\n", "## Episode Metrics (Screen / E0 / E1 / E2 / E3-Static)\n"]
    md.append(_to_markdown(ep_table))
    if fork_table:
        md.append("\n## E3 Counterfactual Fork Summary\n")
        md.append(_to_markdown(fork_table))

    cov_files = sorted(args.input_dir.rglob("e4_coverage_*.json"))
    if cov_files:
        md.append("\n## E4 Action Coverage Audit (Intervention vs. Normal Logs)\n")
        cov_rows = []
        for cf in cov_files:
            d = json.loads(cf.read_text(encoding="utf-8"))
            d["file"] = cf.name
            cov_rows.append(d)
        md.append(_to_markdown(cov_rows))

    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.write_text("\n".join(md), encoding="utf-8")
    print(f"Wrote Markdown summary to {args.output_md}")

    if args.output_csv and ep_table:
        args.output_csv.parent.mkdir(parents=True, exist_ok=True)
        with args.output_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(ep_table[0].keys()))
            writer.writeheader()
            writer.writerows(ep_table)
        print(f"Wrote CSV summary to {args.output_csv}")


if __name__ == "__main__":
    main()
