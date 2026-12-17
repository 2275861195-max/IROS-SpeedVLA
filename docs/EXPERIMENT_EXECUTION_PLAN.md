# Experiment Execution Plan — Benchmarks, Policies, Rollout Counts, Training Policy & Required Results

> **Zero-Training Policy:** **NO model training is required in any batch below.** All base policies (`pi0.5`, `Fast-WAM`, `GR00T-N1.5`) remain strictly **frozen** with unchanged checkpoints, controller gains, and hardware. `M1` (`FW-11/PCR`), `M2` (`ARX(1,2)` online identification + 4-regime telemetry), and `M3` (causal native-pace reference + scale-invariant convex QP) are **100% training-free** at deployment. Learned `TVE` training is **NOT** assigned.
>
> **Scope & Priority:**
> - **Main benchmark:** `LIBERO` + frozen `pi0.5` (`A0 → A1` is a hard stop-and-review gate).
> - **Cross-policy transfer:** `LIBERO` + frozen `Fast-WAM` (`B0 → B1`, gated on `A1/A2`).
> - **Cross-environment / heterogeneous-actuator transfer:** `RoboCasa365` + frozen `pi0.5` (and optionally `GR00T-N1.5`, gated on `A1/A2` and adapter readiness).
> - **Not assigned:** `CALVIN` and `BiGym`.
> - **Archive-first:** Reuse compatible per-start historical records (`native`, `uniform`, `fw11@3`, `fw11@4`, `tve`) whenever checkpoint, seed key, controller limits (`±4`), and init states match; rerun only missing or unpaired controls.
> - **Privacy:** Do **not** commit private formulas, private weights, or unpublished numbers to this public repository.

---

## 0. Execution Environments (Where to Run)

| Work | Location | Environment / Entrypoint |
|---|---|---|
| CPU tests & command generation | Local machine or GPU server | `bash scripts/setup_env.sh core` (no GPU) |
| `LIBERO` + `pi0.5` policy server | GPU server (1 process per GPU/port) | pinned `openpi` Python 3.11 env; `scripts/serve_pi05_seeded.py` |
| `LIBERO` + `pi0.5` simulation & traces | Same server or CPU client | isolated `LIBERO` Python 3.8, MuJoCo 3.2.3 / robosuite 1.4.1; `scripts/run_libero.py` |
| `LIBERO` + `Fast-WAM` transfer | Existing `Fast-WAM` GPU env | pinned `Fast-WAM` evaluator integrated with `src/pcr/methods.py` + post-step `observe()` |
| `RoboCasa365` transfer | Separate Linux GPU env | official `RoboCasa365` sim + official `pi0.5` / `GR00T-N1.5` policy env (after adapter port) |
| Paired reporting & trace audit | CPU machine or server | `scripts/report_paired_results.py`, `scripts/report_module_traces.py` |

See [README.md](../README.md) and [ENVIRONMENT_SETUP.md](ENVIRONMENT_SETUP.md) for installation. Never mix dependency stacks across `LIBERO`, `Fast-WAM`, and `RoboCasa365`. Use distinct CSV and trace directories per parallel worker.

---

## 1. Master Rollout & Deliverable Matrix

> **Rollout count definition:** 1 rollout = 1 episode evaluated under 1 `(method, speed, suite, task, init, key)` cell (failed episodes count once). **Do NOT launch all batches upfront — stop at every Gate.**

| Batch | Benchmark | Policy (Frozen) | Need Training? | Tasks × Starts × Methods | New Rollouts | Required Results & Stop Gate |
|---|---|---|---:|---|---:|---|
| **A0** | LIBERO (`OSC_POSE`, `±4`) | `pi0.5` | **No** | Parity: `goal:2` × 2 starts × (`native`, `fw11@3`) = 4;<br>Smoke: `goal:0,2` × 2 starts × (`predictive1@3`, `predictive@3`, `predictive@4`) = 12 | **16** | Verify parity with archive, cursor/window invariants, 0 NaNs, latency `< 1 ms`, valid `ARX(1,2)` & `rot_model` traces |
| **A1** *(Hard Gate)* | LIBERO (4 suites balanced) | `pi0.5` | **No** | 4 tasks (`spatial:0`, `object:0`, `goal:2`, `libero_10:3`) × 10 dev starts (`0–9`, `key=0`) × 3 public (`predictive1@3`, `predictive@3`, `predictive@4`) | **120** *(+missing `fw11@3/4`)* | **Core Go/No-Go:** Real-VLA SR & RS vs `fw11@3/4`; `K=4` vs `K=1`; jump & saturation reduction; 4-regime rates; passive `rot_model` ID |
| **A1-LM** *(Hard Gate)* | LIBERO (same 40 dev starts) | `pi0.5` | **No** | Same 4 tasks × 10 dev starts (`0–9`) × 2 private fixed Lag Matching (`LM@3`, `LM@4`) | **80** | Paired real-VLA benchmark comparing private `LM@3/@4` vs public `predictive@3/@4` vs `fw11@3/@4` |
| **A2** | LIBERO (10 rep. tasks) | `pi0.5` | **No** | 10 tasks (`configs/representative_tasks.yaml`) × 20 held-out starts (`10–29`) × 3 frozen public arms (`predictive1@3`, `predictive@3`, `predictive_gated@3` or `predictive6d@3`) + private `LM@3` | **600–800** | Held-out paired SR (with 95% task-cluster CI), per-suite breakdown, RS, queries, wall time, jump/sat, trace RMSE |
| **A2-Stress** | LIBERO (low stiffness `Kp/2`) | `pi0.5` *(un-retrained)* | **No** | 4 tasks (`spatial:0`, `object:0`, `goal:2`, `libero_10:3`) × 10 held-out starts (`10–19`) × 4 methods (`fw11@3`, `LM@3`, `predictive@3`, `predictive_gated@3`) | **160** | Test dynamics-mismatch robustness: verify whether M2 online ID + opt-in gating prevents mismatch collapse while matching/beating `fw11@3` |
| **A3** | LIBERO (same 200 held-out starts) | `pi0.5` | **No** | Same 10 tasks × 20 starts × 3 extra speeds (`2x`, `2.5x`, `4x`) × 2 frozen winners (`predictive`, `LM`) *(+optional 1–2 external baselines at `3x`)* | **1,200** *(+200–400 ext.)* | Complete SR–RS Pareto frontier (`1x`, `2x`, `2.5x`, `3x`, `4x`) with matched `native`, `uniform`, `fw11` archives |
| **A4** *(Optional)* | LIBERO-40 (remaining 30 tasks) | `pi0.5` | **No** | 30 remaining tasks × 20 starts (`10–29`) × 1 frozen operating point (`@3`) | **600** *(optional)* | Full 40-task × 20-start = 800-start headline table (only if A2/A3 pass & budget permits) |
| **B0 → B1** | LIBERO (10 rep. tasks) | `Fast-WAM` *(chunk=32)* | **No** | B0 smoke: 2 tasks × 2 starts × 2 speeds = 8;<br>B1: 10 tasks × 20 held-out starts × 2 speeds (`2x`, `3x`) × 2 frozen winners (`predictive`, `LM`) | **8 + 800** | Cross-policy transfer on long-horizon chunks (`H=32`); reuse native/uniform/fw11 archives |
| **C0** | RoboCasa365 (`atomic_seen`, 7 tasks) | `pi0.5` *(first)* | **No** | 7 tasks × 20 screening starts × `native` (`1x`) | **140** | Native screening (`SR >= 65%` qualifies task); log action schema, units, controller bounds, calibrated gripper window |
| **C1** | RoboCasa365 (eligible `T <= 5` tasks) | `pi0.5` | **No** | `T` qualified tasks × 20 fresh test starts × 4 core methods at `2x` & `3x` (`Native`, `Uniform`, `Calibrated-FW`, `Frozen-Full` [+`LM` if portable]) | **~400–600** | Cross-environment & 12-DoF heterogeneous-actuator (base + arm + gripper) generalization; **no TVE sweep** |
| **C2** *(Optional)* | RoboCasa365 (same `T` tasks) | `GR00T-N1.5` | **No** | Same protocol as `C0 + C1` only if `C1` succeeds and `GR00T` adapter passes parity | **~540–740** *(optional)* | Second policy confirmation on RoboCasa365 |

- **Immediate first handoff (A0 + A1 + A1-LM):** Only **216 rollouts** total (`16 + 120 + 80`, plus any missing paired `fw11@3/4` archive rows).
- **Realistic full-paper budget (A0–A3 + A2-Stress + B1 + C0/C1, excluding optional A4/C2):** **~2,800–3,300 rollouts** (down from ~7,920 by removing unvalidated fixed-TVE sweeps and staging RoboCasa one policy at a time).

---

## 2. What Each Module Must Prove (Required Results & Acceptance Criteria)

For every batch, return the immutable episode CSVs, detailed step trace JSONs (`--trace-dir`), manifest/scope CSVs, and the two summary reports (`report_paired_results.py` and `report_module_traces.py`). Every claim must be backed by the exact metrics below:

| Module / Ablation | Comparison Pair | Primary Results Required | Pass / Keep Criterion |
|---|---|---|---|
| **M1 (`FW-11 / PCR`)** | `fw11@s` vs `uniform@s` | Paired SR, realized speedup (RS), gripper flip count | Already confirmed on LIBERO `pi0.5` (`+31 pp` at `3x`); verify parity on `Fast-WAM` and calibrated window on `RoboCasa365` |
| **M2 (`ARX(1,2)` Online ID + Regime Telemetry)** | Online `ARX(1,2)` vs nominal command-only; `A2-Stress` soft arm | 1–4 step conditional `forecast_rmse_mm`, `model_available_pct`, 4-regime rates (`saturated_pct`, `contact_suspected_pct`, `residual_spike_pct`, `dynamics_shift_pct`), passive `rot_theta_last` | `forecast_rmse_mm` substantially below direct command-only; zero saturation-induced buffer wipes (`model_available_pct ~ 100%`); clean adaptation on `A2-Stress` |
| **M3 (Scale-Invariant QP & Horizon)** | `predictive1@3` vs `fw11@3`; `predictive@3` (`K=4`) vs `predictive1@3` (`K=1`); `predictive@3/@4` vs private `LM@3/@4` | Paired SR (95% CI), per-suite SR, realized control speedup (RS), wall time, queries, `cmd_jump_mean/p95`, `saturated_pct`, `model_compute_p50_ms` | `predictive@3/@4` improves SR and/or RS over `fw11@3/@4`; compute P50 `< 1 ms`; lower command jump and/or 4× saturation than unconstrained `LM`; clearly report whether `K=4` beats `K=1` (drop multi-step if no gain) |
| **Opt-in Residual Gate (`predictive_gated`)** | `predictive_gated@3` vs `predictive@3` (on standard `A2` & soft-arm `A2-Stress`) | Paired SR, `gate_mean/min`, `contact_suspected_pct`, `cmd_jump_p95` | Zero degradation on standard `Kp=150`; measurable recovery on `A2-Stress` soft-arm / contact cases (keep opt-in if no gain on standard arm) |
| **Opt-in Decoupled $SO(3)$ (`predictive6d`)** | `predictive6d@3` (after calibrating `rot_prior_theta` from A1 passive traces) vs `predictive@3` | Paired SR on rotation-heavy tasks (`goal` knob/drawer, `libero_10`, `TurnOffStove`), `rot_model` RMSE | Only enable in main table if calibrated rotational ID improves rotation-heavy tasks without hurting translation tasks |
| **External Baselines (A2/A3)** | Frozen candidate vs `SuP`-style speed-only modulation (same `ARX(1,2)` predictor, adjusts speed only) and/or `FreeSpeed`-style retiming | Paired SR vs RS frontier on identical 200 held-out starts | Demonstrates active command-domain reconstruction strictly dominates speed-only retiming at matched RS |

**Mandatory Reporting Rules:**
- **Never hide per-suite differences:** `configs/representative_tasks.yaml` has 4 tasks in `libero_goal` and 2 tasks each in `libero_spatial`, `libero_object`, and `libero_10`. Always report **per-suite SR & RS** alongside the 10-task average.
- **Never confuse nominal rate with realized speedup:** Always report both nominal cap (`2x/2.5x/3x/4x`) and realized control speedup (`RS = native_steps / method_steps` on common-success and pair-joint episodes) plus wall-clock seconds.
- **No cherry-picking:** Report negative results (e.g., if `K=4` does not beat `K=1`, or if `predictive6d` does not help) faithfully and simplify the frozen method accordingly before A2/B1/C1.

---

## 3. Exact Commands — Phase A0 & A1 (Immediate First Handoff)

### A0 — Environment & Smoke Check (16 rollouts, LIBERO + `pi0.5`, Zero Training)
Run on GPU server (`openpi` server on port `8000` in Terminal A; `LIBERO` client in Terminal B):

```bash
# Terminal B, from repository root, LIBERO client activated
python -m pytest tests/modules/test_predictive_response.py -q
python scripts/check_sim.py
python scripts/check_env.py --target libero --test-rollback --openpi-port 8000

# 4 archive-parity rollouts (compare against historical native / fw11@3)
python scripts/run_libero.py --methods native fw11@3 \
  --suites libero_goal --tasks 2 --inits 0-1 --key 0 --seeded \
  --out runs/A0/parity.csv --trace-dir runs/A0/parity_traces

# 12 public new-module smoke rollouts
python scripts/run_libero.py \
  --methods predictive1@3 predictive@3 predictive@4 \
  --suites libero_goal --tasks 0,2 --inits 0-1 --key 0 --seeded \
  --out runs/A0/smoke.csv --trace-dir runs/A0/smoke_traces

python scripts/report_module_traces.py --trace-dir runs/A0/smoke_traces \
  --out runs/A0/module_metrics.csv
```
**Stop & inspect A0 before A1:** Confirm 0 crashes, parity with historical `native`/`fw11@3`, `model_compute_p50_ms < 1.0`, `optimized_pct > 95%`, and valid `rot_theta_last` / regime columns in `runs/A0/module_metrics.csv`.

### A1 — Balanced 4-Suite Pilot on Frozen `pi0.5` (120 public + 80 private LM, Zero Training)
Tasks: `libero_spatial:0`, `libero_object:0`, `libero_goal:2`, `libero_10:3` × `inits 0-9`, `key=0` (40 unique dev starts):

```bash
mkdir -p runs/A1
# Generates 120 public rollouts: predictive1@3, predictive@3, predictive@4
# Add --include-controls ONLY if compatible native / fw11@3 / fw11@4 archives are missing.
python scripts/plan_response_runs.py --phase module-pilot \
  --out runs/A1/raw --scope-out runs/A1/scope.csv > runs/A1/run.sh
cat runs/A1/run.sh   # inspect before running
bash runs/A1/run.sh

python scripts/report_module_traces.py --trace-dir runs/A1/raw/traces \
  --out runs/A1/reports/module_metrics.csv
```
In parallel (privately, outside this public repo), run private fixed `LM@3` and `LM@4` on the **exact same 40 dev starts** (`80` rollouts) and pair with historical `native`, `uniform@3`, `fw11@3`, `fw11@4` via `scripts/report_paired_results.py`.

**A1 Hard Gate Review:** Return `runs/A1/` CSVs, `module_metrics.csv`, and paired comparison summary before launching A2. Use A1 dev results to:
1. Verify real-`pi0.5` SR & RS gains of `predictive@3/@4` and `LM@3/@4` over `fw11@3/@4`;
2. Check `K=4` (`predictive`) vs `K=1` (`predictive1`) and `cmd_jump_p95` / `saturated_pct`;
3. Inspect `contact_suspected_pct`, `dynamics_shift_pct`, and passive `rot_theta_last` to decide whether `predictive_gated` and/or calibrated `predictive6d` enter A2.

---

## 4. Exact Commands — Phase A2, A2-Stress, A3 & Optional A4 (After A1 Gate Passes)

### A2 — Held-Out Confirmation at `3x` (600–800 rollouts, `pi0.5`, Zero Training)
10 representative tasks (`configs/representative_tasks.yaml`) × 20 held-out starts (`inits 10-29`, `key=0` if archive-matched; disjoint from A1 `0-9`):

```bash
mkdir -p runs/A2
# Freeze exact --methods list after A1 review (example below: 3 public arms = 600 rollouts)
python scripts/plan_response_runs.py --phase module-confirm \
  --methods predictive1@3 predictive@3 predictive_gated@3 \
  --out runs/A2/raw --scope-out runs/A2/scope.csv > runs/A2/run.sh
bash runs/A2/run.sh
python scripts/report_module_traces.py --trace-dir runs/A2/raw/traces \
  --out runs/A2/reports/module_metrics.csv
```
Run private `LM@3` on the exact same 200 held-out starts (`+200` rollouts) and reuse compatible `native`, `uniform@3`, `fw11@3` archives.

### A2-Stress — Dynamics-Mismatch Pressure Test (160 rollouts, `pi0.5`, Zero Training)
- **Setup:** 4 balanced tasks (`spatial:0`, `object:0`, `goal:2`, `libero_10:3`) × 10 held-out starts (`10-19`) with robot OSC stiffness reduced to `0.5 × Kp` (keeping frozen `pi0.5` un-retrained and `Kp=150` prior / fixed `LM` un-recalibrated).
- **Methods (4 × 40 = 160 rollouts):** `fw11@3`, private fixed `LM@3`, `predictive@3`, `predictive_gated@3`.
- **Goal:** Directly evaluate whether online `ARX(1,2)` adaptation + opt-in residual gating avoids the mismatch degradation of fixed open-loop compensation.

### A3 — Speed–Success Pareto Frontier (1,200 rollouts, `pi0.5`, Zero Training)
Same 200 held-out starts as A2 (`inits 10-29`), evaluating the frozen public winner and private `LM` at `2x`, `2.5x`, and `4x` (`A2` already supplies `3x`):

```bash
mkdir -p runs/A3
python scripts/plan_response_runs.py --phase module-confirm \
  --methods predictive@2 predictive@2.5 predictive@4 \
  --out runs/A3/raw --scope-out runs/A3/scope.csv > runs/A3/run.sh
bash runs/A3/run.sh
```
Pair with private `LM@2`, `LM@2.5`, `LM@4` (`600` rollouts) and compatible `native`/`uniform`/`fw11` archives. Optionally add 1–2 fair external pure-execution baselines (`SuP`-style speed-only or `FreeSpeed`-style retiming) on the same 200 starts at `3x` (`+200–400` rollouts).

### A4 (Optional) — Remaining 30 Tasks for Full LIBERO-40 Table (600 rollouts)
Only after A2/A3 confirm the frozen operating point and GPU budget permits:

```bash
mkdir -p runs/A4
python scripts/plan_response_runs.py --phase module-full40-extra \
  --methods predictive@3 --out runs/A4/raw \
  --scope-out runs/A4/scope_extra.csv > runs/A4/run_extra.sh
bash runs/A4/run_extra.sh
```

---

## 5. Phase B — Cross-Policy Transfer (`LIBERO` + Frozen `Fast-WAM`, Zero Training)

- **Gate:** Launch only after A1/A2 freeze the method. Do **not** retune hyperparameters or re-run full ablations.
- **Setup:** Use the existing pinned `Fast-WAM` GPU environment and checkpoint (`H=32`, native `N=10`). Integrate `src/pcr/methods.py` (`Retimer`) + post-step `observe()` in the `Fast-WAM` evaluator; verify 7D delta units, gripper sign, and common clipping limits first.
- **B0 (8 smoke rollouts + parity):** 2 tasks × 2 starts × frozen winner at `2x` and `3x`.
- **B1 (800 rollouts):** Same 10 representative tasks × 20 held-out starts (`10-29`) × 2 speeds (`2x`, `3x`) × 2 methods (frozen public winner + private `LM` if available). Reuse historical `native`, `uniform@2/3`, `fw11@2/3` archives.
- **Required Results:** Paired SR (per-suite + 10-task mean), RS, wall time, queries, and horizon usage (testing whether longer `H=32` chunks unlock larger multi-step QP benefits).

---

## 6. Phase C — Cross-Environment & Heterogeneous-Actuator Transfer (`RoboCasa365`, Zero Training)

- **Gate:** Launch only after A1/A2 freeze the method and the official `RoboCasa365` adapter passes native parity + gripper-window physical calibration. **Do NOT copy LIBERO's `±4`, `0.05 m`, or `11` rows blindly.** Apply response-aware reconstruction only to validated continuous arm/base channels and preserve all discrete/mode semantics.
- **C0 — Native Screening (`140` rollouts, `pi0.5` first):** Run all 7 predeclared `atomic_seen` tasks (`PickPlaceCounterToStove`, `PickPlaceSinkToCounter`, `PickPlaceCounterToCabinet`, `OpenDrawer`, `SlideDishwasherRack`, `CloseFridge`, `TurnOffStove`) × 20 screening starts at `1x`. Tasks with native `SR >= 65%` (`>= 13/20`) qualify; select up to `T <= 5` diverse qualified tasks and freeze 20 fresh test starts/task before any acceleration.
- **C1 — Streamlined Core Matrix (`~400–600` rollouts, `pi0.5`, NO TVE sweep):** On `T <= 5` qualified tasks × 20 fresh test starts (`100` starts max), evaluate:
  1. `Native` (`1x`, `20T` rollouts),
  2. `Uniform` (`2x`, `3x`, `40T` rollouts),
  3. `Calibrated-FW` (`2x`, `3x`, `40T` rollouts),
  4. `Frozen-Full` (`Calibrated-FW + M2 + M3`, `2x`, `3x`, `40T` rollouts; plus private `LM` if portable).
- **C2 (Optional, `GR00T-N1.5`):** Repeat `C0 + C1` on `GR00T-N1.5` **only after** `C1` succeeds and the `GR00T` adapter is verified.

---

## 7. Handoff Deliverables Checklist

At every gate (`A0`, `A1`, `A2`, `A2-Stress`, `A3`, `B1`, `C0/C1`), archive and return:
1. Exact `run.sh`, `scope.csv`, checkpoint/git commit SHA, and environment freeze;
2. Raw immutable per-episode CSVs (`method, suite, task, init, key, success, steps, limit, rows, queries, flips, speeds, seconds`);
3. Per-episode trace JSONs + aggregated `module_metrics.csv` (`report_module_traces.py`);
4. Paired report CSV (`report_paired_results.py`) including per-suite SR/RS, 95% task-cluster CIs, pair-joint & common-success RS, wall time, and failure list;
5. Targeted paired videos (e.g., 5–10 representative wins/losses at `3x`/`4x`, not all episodes).
