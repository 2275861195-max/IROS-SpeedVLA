# Experiment execution plan — exact batches, rates, and deliverables

**Current agreed scope:** LIBERO/pi0.5 is the main experiment. Fast-WAM on LIBERO is cross-policy transfer, and RoboCasa365 is cross-environment/controller transfer. CALVIN and BiGym are NOT assigned. Existing Native, Uniform, FW-11 and TVE results are archive-first: reuse compatible per-start records; fill only missing or incompatible controls. Do not rediscover the already studied FW-11/TVE problem. No offline VLA training or learned TVE training is assigned. This plan supersedes older batch counts and rates.

## 0. Where to run

| Work | Execution location | Environment / code |
|---|---|---|
| CPU tests and command generation | Local machine or Hanyi's Linux server | `bash scripts/setup_env.sh core`; no GPU required |
| LIBERO/pi0.5 model inference | Hanyi's GPU server, separate terminal/process per GPU/port | pinned openpi Python 3.11 environment; `scripts/serve_pi05_seeded.py` |
| LIBERO/pi0.5 simulation, evaluation and trace collection | Same server or network-accessible CPU client | isolated LIBERO Python 3.8, MuJoCo 3.2.3/robosuite 1.4.1; `scripts/run_libero.py` |
| Fast-WAM transfer | Existing historical Fast-WAM GPU environment | original pinned runner/checkpoint; add Retimer and after-step response observation |
| RoboCasa transfer | Separate Linux GPU server environments | official RoboCasa365 simulator plus respective pi0.5/GR00T policy environment; use official adapters after integration |
| Reporting | CPU machine or server | `scripts/report_paired_results.py`, `scripts/report_module_traces.py` |

Start from [README](../README.md) and [ENVIRONMENT_SETUP](ENVIRONMENT_SETUP.md). Do not mix the LIBERO/Fast-WAM/RoboCasa dependency stacks. Do not assume a particular GPU count: start one policy server/one client, measure peak memory, episode duration and throughput, then increase parallelism only if safe. Distinct workers use distinct CSVs and trace directories; no shared append. Do not change driver or overwrite existing working environments. The code and benchmark ports are NOT all verified on a target GPU host.

**What Bowen provides privately before formal comparison:** original per-episode archives (Native, Uniform, FW-11, TVE for available policy/configuration), provenance including controller limits/checkpoint/seed conventions, exact TVE configuration/weights if applicable, private fixed Lag Matching implementation and golden trace. Do not publish private formulas, weights or scores in this public repository. Missing private LM or historical data is a blocker for comparative claims, not for raw smoke/predictive collection.

## 1. Experiment matrix at a glance

Counts below are *episode-method-configuration evaluations*, not action steps or successful episodes. They are planned, not completed. A valid failed episode counts once. Counts exclude extra missing controls and any explicitly approved external-method runs.

| Batch | Where | Scope | New episodes |
|---|---|---|---:|
| A0 | LIBERO/pi0.5 | 1 task x 2 starts x 2 parity controls, then 2 tasks x 2 starts x 3 public methods (`predictive1@3`, `predictive@3`, `predictive@4`) | 4 + 12 = 16 |
| A1 | LIBERO/pi0.5 | 4 tasks x 10 dev starts x 3 public methods (`predictive1@3`, `predictive@3`, `predictive@4`) | 120 |
| A1-LM | LIBERO/pi0.5 | Same 40 dev starts x 2 speeds, private `LM@3` and `LM@4` (priority real-VLA check) | 80 |
| A2 | LIBERO/pi0.5 | 10 tasks x 20 independent starts x 3–4 frozen methods (only after A1 gate passes) | 600–800 |
| A3 | LIBERO/pi0.5 | Same 200 starts x extra speed conditions (2x, 2.5x, 4x) x frozen winners | 800–1,200 |
| A4 | LIBERO/pi0.5 | Optional remaining 30 tasks x 20 starts x 1 or 2 frozen operating points | 600 or 1,200; optional |
| B0 | LIBERO/Fast-WAM | two tasks x two starts x frozen candidate (only after A2) | 8, plus parity |
| B1 | LIBERO/Fast-WAM | same 10 tasks x 20 starts x 2 speeds x frozen winners | 800 |
| C0 | RoboCasa365 | native screen 7 tasks x 20 starts x 2 policies (only after A1/A2 freeze) | 280 |
| C1 | RoboCasa/pi0.5 | independent 30 starts x eligible tasks T_pi x frozen methods (gated on C0) | up to 2,310 |
| C2 | RoboCasa/GR00T | independent 30 starts x eligible tasks T_g x frozen methods (gated on C1) | up to 2,310 |

**Hard Gate Rule & Decoupling from Fixed TVE:**
1. **A1 is a mandatory stop-and-review gate (120 public + 80 private LM = 200 episodes).** Do NOT launch A2, A3, B, or C until A1 real-policy $\pi_{0.5}$ results verify whether response compensation recovers SR and improves realized speed at 3× and 4×.
2. **Decouple fixed TVE from the main candidate:** Because fixed-rate TVE (`tve@2/3` / `@3/2`) has small marginal headroom (~1.1–2.4 pp at matched speed), keep `tve@*` and `tve_predictive@*` as optional standalone ablations rather than binding them into the default `Full` method.
3. **Per-suite reporting required:** `configs/representative_tasks.yaml` allocates 4 tasks to `libero_goal` and 2 tasks each to `libero_spatial`, `libero_object`, and `libero_10`. Always report per-suite SR/RS alongside the 10-task mean so `libero_goal` does not silently dominate aggregate scores.

## 2. Freeze the speed settings on development data

The nominal fixed-speed cap s is NOT achieved speedup. The pilot tests both TVE directions at cap 3:
- open slow: open=2, closed=3;
- closed slow: open=3, closed=2.

After pilot review, choose one direction on dev only and keep it unchanged for all confirmation and transfer; if existing TVE evidence supports a different predeclared configuration, document it before confirmation and implement the matching combined controller first. Current public combination supports **fixed TVE only**, not learned TVE. The following simple schedule family is a proposed explicit starting configuration, not an experimentally proven optimum:

| nominal cap s | Uniform/FW/LM fixed rate | Full and matched TVE-only, if open slow | Full and matched TVE-only, if closed slow |
|---:|---:|---|---|
| 2 | 2 | 1/2 | 2/1 |
| 2.5 | 2.5 | 1.5/2.5 | 2.5/1.5 |
| 3 | 3 | 2/3 | 3/2 |
| 4 | 4 | 3/4 | 4/3 |

Use `tve_predictive@OPEN/CLOSED` for Full (FW-11 + TVE + M2 + M3), `tve@OPEN/CLOSED` for exactly matched schedule without prediction, `predictive@3` for fixed FW+M2/M3, and `predictive1@3` for the single-step ablation. On RoboCasa use physically calibrated FW windows, not a literal 11 rows; CLI is not ready there. The fixed LM baseline is private, separate from Full; do not assume the public code is an LM upgrade.

Freeze the family, thresholds, effective horizon, model/optimizer config, limit and selected task/start list **before** independent testing. Main frontier uses caps 2,2.5,3,4. Transfer uses only caps 2 and 3. For direct same-TVЕ incremental comparison, hold schedule rule identical (closed-loop trajectories can diverge). For overall comparisons, plot actual realized speed and compare points within predeclared +/-5% relative speed tolerance, or report neighboring frontier points without claiming a matched-speed win. Native runs once per start. Never call cap 3 a realized 3x speedup.

## 3. A0 — Environment and smoke, first assignment

On GPU server terminal A, install and start pi0.5 as in README. On LIBERO client terminal B, run CPU tests, golden simulator replay, preflight, and two historical parity starts. Verify historical seed/key, controller limits and checkpoint. The default key0 is only valid if it matches the archive.

```bash
# Terminal B, from repository root, LIBERO client activated
python -m pytest tests/modules/test_predictive_response.py -q
python scripts/check_sim.py
python scripts/check_env.py --target libero --test-rollback --openpi-port 8000
python scripts/run_libero.py --methods native fw11@3 \
  --suites libero_goal --tasks 2 --inits 0-1 --key 0 --seeded \
  --out runs/A0/parity.csv --trace-dir runs/A0/parity_traces
python scripts/run_libero.py \
  --methods predictive1@3 predictive@3 tve_predictive@2/3 tve_predictive@3/2 \
  --suites libero_goal --tasks 0,2 --inits 0-1 --key 0 --seeded \
  --out runs/A0/smoke.csv --trace-dir runs/A0/smoke_traces
```

4 parity + 16 smoke. If historical starts differ, change canaries to actual matched starts. Do not compare unpaired archives. Check CPU tests, simulator replay, step/query parity, correct gripper window, optimizer activation, horizon distribution, no future state usage, valid numerical residual and latency. Report exact error and stop if fails. Return logs and raw traces before scaling.

## 4. A1 — New-module pilot on pi0.5 (200 planned)

Tasks: Spatial 0, Goal 0, Goal 2, Goal 9. Init 0–9, 40 starts. Run four public methods: predictive1@3, predictive@3, tve_predictive@2/3, tve_predictive@3/2 (160). Run private fixed LM@3 on the same starts after private integration/golden parity (40). Reuse compatible native, uniform, FW-11 and TVE-only archives. Only fill missing same-schedule controls; if historical learned TVE differs, report separately.

```bash
mkdir -p runs/A1
python scripts/plan_response_runs.py --phase module-pilot \
  --out runs/A1/raw --scope-out runs/A1/scope.csv > runs/A1/run.sh
# Inspect exact commands and scope before running.
bash runs/A1/run.sh
python scripts/report_module_traces.py --trace-dir runs/A1/raw/traces \
  --out runs/A1/reports/module_metrics.csv
```

Use the private LM runner only after it is supplied (no public CLI yet). To fill missing TVE-only controls, use same suite/task/init/key on `run_libero.py --methods tve@2/3` or `tve@3/2`, targeting only absent rows; if whole arm absent, use generator --methods with that exact arm. Use [DATA_DELIVERY](DATA_DELIVERY.md) for paired analysis. Select the Full candidate and TVE direction only on development data. Review response prediction accuracy, actual horizon>1 usage, fallback, solver time, SR and speed. If Full or prediction does not support the hypothesis, pause and revise rather than expanding. Do not drop unfavorable pilot results.

## 5. A2 — Independent pi0.5 confirmation at high cap (800 planned)

Ten representative tasks in configs/representative_tasks.yaml: Spatial 0/4; Object 0/7; Goal 0/2/7/9; Long 3/5. Use init 10–29, key0 if archive matched: 200 independent starts. Confirm 3 public arms (single-step, multi-step, selected Full at cap3) + private LM@3 (200 each; 800). Include matching historical native, uniform@3, fw11@3 and selected TVE-only as controls; missing control rows are extra. Keep the reverse schedule as a dev result unless explicitly predeclared for confirmation. For example, if the development decision is open-slow:

```bash
mkdir -p runs/A2
python scripts/plan_response_runs.py --phase module-confirm \
  --methods predictive1@3 predictive@3 tve_predictive@2/3 \
  --out runs/A2/raw --scope-out runs/A2/scope.csv > runs/A2/run.sh
# Only after method/config freeze:
bash runs/A2/run.sh
```

If closed-slow is chosen on dev, replace only the last method with tve_predictive@3/2 before running. Private LM separately. Main paired comparison: Full vs identical-rate TVE-only; Full vs FW/LM at comparable realized speed; horizon1 vs horizon4 at fixed 3x. Report CIs, all joint-success counts and per-task results. M2 model quality and M3 constraints/latency require trace evidence. Additional fixed vs online and first vs second-order ablation are controlled follow-ups, not silently claimed by this batch (public CLI for those is incomplete).

## 6. A3 — Main speed-success frontier on pi0.5 (1,200 additional)

Same 200 starts as A2; do not repeat A2's cap3. Evaluate Full and private LM at caps 2,2.5,4 (3x2x200=1,200); A2 supplies cap3. Reuse compatible native, uniform and FW at each fixed cap and exactly matched TVE-only controls. If a cap's TVE-only data is missing, collect it on the same starts (+200/cap if entirely missing). Uniform and FW missing rows likewise extra. Example open-slow command:

```bash
mkdir -p runs/A3
python scripts/plan_response_runs.py --phase module-confirm \
  --methods tve_predictive@1/2 tve_predictive@1.5/2.5 tve_predictive@3/4 \
  --out runs/A3/raw --scope-out runs/A3/scope.csv > runs/A3/run.sh
bash runs/A3/run.sh
```

For closed-slow use 2/1, 2.5/1.5, 4/3. Run private LM@2, @2.5, @4 on same scope. Do not run every ablation at every speed. Produce frontier, paired main results, computation cost, and limitations including cases with no gains. If needed reproduce compatible external acceleration methods (e.g. FreeSpeed) with audited code and identical starts/protocol; external method budgets are not in the above counts and exact adapters are not yet validated. Do not copy published scores as paired data.

### A4 — Optional full-task LIBERO-40 table (20 starts/task)

After A2/A3 support the frozen method and budget permits, expand one high and optionally one moderate Full operating point to the remaining 30 tasks x 20 starts (600 or 1,200 new Full episodes). Reuse A2/A3 10-task data and matching archived controls; additional control/LM cells only as agreed and necessary for the headline. Do not merge dev episodes into held-out results. Example for open-slow cap3:

```bash
mkdir -p runs/A4
python scripts/plan_response_runs.py --phase module-full40-extra \
  --methods tve_predictive@2/3 --out runs/A4/raw \
  --scope-out runs/A4/scope_extra.csv > runs/A4/run_extra.sh
# Generate full-scope manifest only; do NOT execute the all-task command file.
python scripts/plan_response_runs.py --phase module-full40 \
  --methods tve_predictive@2/3 --out runs/A4/unused_full \
  --scope-out runs/A4/scope_full.csv > runs/A4/DO_NOT_RUN_full.sh
bash runs/A4/run_extra.sh
```

Combine exact A2/A3 held-out and A4 records for each selected point, audit all 800 starts per method. A restricted task subset must be called a subset, not a full LIBERO-40 result. Even the all-40-task table uses 20 starts/task; disclose this and do not imply equivalence to a published evaluation with a different episode protocol. Do not postpone all transfer until optional A4 is finished; method freeze is sufficient.

## 7. B — Fast-WAM: transfer the frozen full algorithm only

**No repeat of pi0.5 module discovery or full ablation.** Reuse original Fast-WAM environment, checkpoint, native N/H, seed and historical per-start controls. Current pi0.5 CLI cannot run Fast-WAM. Hanyi should use the historical Fast-WAM evaluator (or provide its exact path/revision) and integrate `src/pcr/methods.py` / `Retimer` + post-step physical observation, not invent a command for an unimplemented port. Validate actual 7D delta mapping, gripper sign and limits. Keep model and optimizer hyperparameters frozen except physical unit/controller calibration. Do not train or choose a new schedule direction from held-out transfer outcomes.

B0: two tasks x two starts x two selected Full schedules = 8 smoke episodes, plus native/FW parity as needed.

B1: same ten tasks and 20 held-out starts each (200 per method/configuration), matched to audited Fast-WAM archive. Run Full at moderate/high caps 2/3, and private fixed LM@2/@3 if available: 4 cells x 200 = 800 new rollouts. Reuse Native once, Uniform@2/@3, FW-11@2/@3, and compatible TVE-only at the exact selected schedules. Missing same-schedule controls only are extra. Report SR/actual speed/time/query and targeted telemetry; no full horizon/parameter sweep. If adapter is blocked, report that fact, not a pi0.5 result under the Fast-WAM name.

## 8. C — RoboCasa365: establish base acceleration before testing Full

Follow official environment/checkpoint instructions in ENVIRONMENT_SETUP.md. Use official trained pi0.5 weights first, then GR00T-N1.5 (if its environment and adapter are accepted). Neither full adapter is verified yet. Native controller must remain identical across methods; verify action units, arm/gripper/base/torso/mode semantics, official success and horizon. Calibrate protected-window time for the new gripper. Any controller-bound widening is a separately disclosed, common protocol for all methods including native, not an advantage granted only to Full. Do not copy LIBERO's +/-4, 0.05m, 11 rows, H/N or clipping blindly. Adapt nominal and response-aware retiming only to validated continuous action channels; preserve all other action semantics.

### C0: native screen (both policies)

Run **all seven predeclared Atomic-Seen tasks**, 20 screening starts each, no acceleration: 140/policy, 280 total. Tasks:
- PickPlaceCounterToStove, PickPlaceSinkToCounter (ordinary transport controls)
- PickPlaceCounterToCabinet (confined placement)
- OpenDrawer, SlideDishwasherRack (constrained sliding/contact)
- CloseFridge (hinged motion)
- TurnOffStove (precision/rotation limitation)

Threshold is native SR >=65% (13/20). Record every screen and exclusion; no task replacement by accelerated outcome. Freeze eligible task sets and 30 fresh independent evaluation starts/task before acceleration. Direct cross-policy comparison uses common eligible tasks; disclose each policy-specific subset. On OpenDrawer plus ordinary transport, run one/two native and accelerated canaries before any bulk run; log units, bounds, controller and action schema. Canaries/calibration are separate from formal counts.

### C1: pi0.5 independent test; C2: GR00T independent test after pi0.5 transfer review

For each eligible task T and 30 fresh starts, execute this sequence in each policy's official simulator/runner:

| Order | Method/configuration | Number per policy |
|---|---|---:|
| Cx-a | Native (1x, fresh test starts; screen cannot substitute) | 30T |
| Cx-b | Uniform direct acceleration at 2x,3x (no modules) | 60T |
| Cx-c | Calibrated FW at 2x,3x | 60T |
| Cx-d | Calibrated FW+TVE, selected moderate/high schedules | 60T |
| Cx-e | Calibrated FW+private fixed LM at 2x,3x | 60T |
| Cx-f | Full = calibrated FW+TVE+M2+M3, same schedules as Cx-d | 60T |
| Total | 11 method/config cells per start | 330T |

First complete Native and Uniform on all frozen test starts and report their degradation curve. Do not change the task subset based on Uniform or Full outcomes. Then add calibrated FW, TVE, LM and Full in that order, using the same starts. Start at cap2 on smoke cases, then 3; no default 4x or 2.5x sweeps in transfer. If private LM is not portable, record the missing arm as blocked; do not fill with invented scores. No separate M2/M3 architecture tuning on RoboCasa. If evidence requires it, discuss targeted ablation later. Maximum if T=7: 2,310 formal + 140 screen per policy, 4,900 total across both policies. Do not run all RoboCasa tasks. A screened subset is not a full-benchmark score.

## 9. Data and acceptance at each handoff

For every batch keep manifest.json, scope.csv, planned method/config, exact commands, immutable episode CSVs, step traces, checkpoint/environment identity and error logs. Report paired SR with 95% task-cluster CI, pair-joint and common-success realized control speed, wall time on comparable hardware, queries, cost per success, response accuracy (same anchors), effective horizon, saturation, fallback and plan/fit latency. Report all failures and missing pairs. See DATA_DELIVERY.md for schemas, report commands and video review. Videos are targeted paired examples (not a requirement to record all episodes).

| Gate | Review before proceeding |
|---|---|
| A0 | Tests, model server, golden replay, gripper/cursor invariants and smoke |
| A1 | 160 public + 40 LM if ready; matched controls, trace metrics, decide whether Full is supported and freeze direction |
| A2/A3 | Independent CIs, strong baseline and same-schedule comparisons, main frontier; no tuning on held-out starts |
| B | Native adapter parity and frozen Full transfer, no repeat full ablation |
| C0/C1/C2 | Native screen/eligibility, direct speed baselines first, calibrated port, same-start module results |

Current immediate request to Hanyi: **A0 then A1 only**. Report A1 artifacts and blockers before committing compute to the later batches. You may prepare Fast-WAM/RoboCasa environments in parallel but no bulk transfer before A1/A2 evidence.

## Command generation check

CPU-only verification of the exact generator Git blob `4b6ef74bf1bbd16f693f6a186897cbbe14c5c145` with the corresponding LIBERO task/split config: pilot 40 unique starts × 4 public methods = 160; A2 200 × 3 = 600; A3 200 × 3 = 600; A4 extra 600 × 1 = 600; full scope 800 × 1 = 800. Generated shell files passed `bash -n`. A2 and A3 scopes were equal; pilot and A2 disjoint; A2 and A4-extra disjoint with union equal to full scope. These checks validate command generation and counts only. No simulator, real model or GPU rollout was launched in this check.
