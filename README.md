# SpeedVLA — collaborator quick start and experiment checklist

**Start here.** This README is the current experiment protocol. Older runbooks are background, not additional tasks to run. Our goal is to improve the execution-speed / success-rate trade-off of a **frozen** robot policy, without retraining the policy. We already have historical LIBERO FW-11 results for pi0.5 and Fast-WAM and prior TVE experiments. First validate the **new M2/M3 modules and their combination with TVE**, then transfer the supported method to RoboCasa365. CALVIN is optional, not an assigned experiment. Reuse compatible historical FW-11/TVE data; do not repeat problem-discovery experiments. **[EXPERIMENT_EXECUTION_PLAN.md](docs/EXPERIMENT_EXECUTION_PLAN.md) is the authoritative detailed batch plan** (where to run, exact methods, speed settings, episode counts, commands and review gates). [Benchmark scope](docs/BENCHMARK_SCOPE.md) explains task selection.

## Module overview — what each component does and whether it needs training

Think of the frozen policy as the planner that decides **what motion to perform**. Our execution layer decides **how fast to execute it**, protects physically time-sensitive events, and compensates for imperfect robot response. The policy and low-level controller are not retrained.

```text
Frozen VLA / WAM -> raw action chunk
                         |
                         v
              TVE: select segment speed (optional)
                         |
                         v
              FW-11: protect gripper transitions
                     + integrate source actions
                         |
                         v
              M3: reconstruct translational commands <--- M2: response model
                         |                                      ^
                         v                                      |
                 existing controller -> robot -> measured motion
```

| Component | Purpose | Input -> Output | Training / fitting | Evidence status |
|---|---|---|---|---|
| FW-11 (M1) | Allow enough time for the gripper to open or close; accelerate other steps | Raw chunk, selected rate, executed gripper sign -> retimed command and cursor | No training; fixed 11-source-row window on LIBERO, calibrate for a new platform | Historical LIBERO baseline |
| TVE (optional) | Decide which movement segments should be faster or slower | Executed gripper state, optionally action/state features -> segment rate | Fixed version: no training. Learned version: offline regression on paired rollout outcomes; no trained weights supplied | Prior TVE experiments exist; exact archived variant/coverage to verify; new combinations unverified |
| M2: online response identification | Estimate how the actual end effector reacts to commands, including lag | Previously applied translation commands and measured displacements -> three fitted response coefficients | No offline training; causal online ridge fitting on recent execution data | Candidate; numerical toy checks only |
| M3: predictive reconstruction | Use the estimated response to choose better commands within the existing time budget | Retimed commands, M2 model, already generated suffix and constraints -> corrected current translation command | No training; solve a small constrained optimization problem at execution time | Candidate; real-policy benefit unverified |

### FW-11: protect the gripper, not the entire trajectory

For example, at nominal 3x, three source action rows can be integrated into one control step. Immediately after a gripper sign change that is actually executed, FW-11 returns to 1x for the next 11 source rows, then resumes the selected rate. This avoids rushing the fingers through a grasp/release. The window is counted in source rows, persists across chunks, and is not 11 extra idle steps. FW-11 is 11/11 for closing/opening; the separate PCR default is 7/11. No new weights or training data. Code: [retimer.py](src/pcr/retimer.py).

### TVE: choose the speed between protected windows

The current experiment uses two fixed schedules: open=2x/closed=3x and open=3x/closed=2x. Neither is assumed to be better; both are hypotheses. TVE selects a rate once at a segment boundary, outside protection, not at every control step. It does not compensate motion errors or shorten the FW-11 window.

A separate learned version can estimate whether slowing from a 3x reference to 2x or 2.5x improves success enough to justify extra execution time. This requires paired rollout collection and offline fitting (see [TVE.md](docs/TVE.md)); we do not train it in the initial pilot. Only fixed-rate TVE can currently be combined with the predictive controller. Code: [tve.py](src/pcr/tve.py).

### M2: learn the local physical response during execution

Sending a large displacement command does not guarantee that the end effector moves by that amount within one control tick. We measure the before/after position and fit a small second-order response model:

```text
y[t] = a1*y[t-1] + a2*y[t-2] + b*c[t] + residual
```

Here c is the normalized applied translation command and y is measured displacement in calibrated command units. The current implementation shares three scalar coefficients across the translation axes, fits from a rolling window of up to 48 eligible regression samples (minimum 12, plus two history observations), and updates only after executing each step. No offline model, labels, neural-network training or simulator lookahead is needed. It is online system identification, not a claim of zero fitting. If the fit is not identifiable, unstable, or too inaccurate, the candidate falls back to the unmodified retimed command. Saturated samples reset identification. Code: [predictive_response.py](src/pcr/predictive_response.py).

### M3: reconstruct the commands, rather than simply slowing down

Using the M2 model and the already available suffix of the current chunk, M3 predicts the response to several candidate commands and jointly optimizes the translation sequence. The objective balances cumulative motion tracking, terminal error, closeness to the baseline proposal and smoothness. It uses a box-constrained convex quadratic solver with a trust region, not a trained network. The target is a steady-state response proxy, not the actual counterfactual native trajectory.

The maximum preview is four control steps, limited by the current chunk and predicted gripper transition. Only the first optimized command is executed; the next observation is used to repeat the calculation. At 3x with nine covered source rows, there may be at most three fast steps in a chunk. The actual horizon therefore matters. Protected and unaccelerated steps bypass correction. Rotation, gripper, source cursor and scheduled time budget are unchanged by the correction; closed-loop trajectories and termination can still differ. Current implementation is limited to calibrated LIBERO 7D delta actions. Code: [predictive_controller.py](src/pcr/predictive_controller.py), [predictive_response.py](src/pcr/predictive_response.py).

### What we need to establish experimentally

- FW-11 is the existing control, not a new training task.
- Reuse prior TVE evidence; compare the new combined method to an archive-matched TVE-only control, not just FW-11.
- M2 must improve held-out response prediction relative to simpler models, with sufficient availability; report causal prediction errors and fallback rates.
- M3 must improve over the fixed Lag Matching reference and single-step optimization under a comparable execution budget; report effective horizon, solver time and tracking evidence.
- The combined candidate must add value over its individual components. No positive outcome is assumed. Private fixed Lag Matching is a strong separate baseline, not a fifth mandatory module, and its exact implementation is not part of this public branch.

**For the initial experiment: no offline training is required.** Download the frozen policy checkpoint, run the four new predictive/combined methods, and collect the requested data. M2 fits its small model online, and M3 solves an optimization at runtime. Learned TVE training is deferred pending evidence.

## 1. What you need to do, in order

| Stage | Assignment | Deliverable |
|---|---|---|
| 0 | Set up LIBERO and pi0.5; run CPU tests and small historical parity checks | environment versions, test logs, two reproducibility canaries |
| 1 | Run new-module smoke and four-task pilot on real pi0.5 | 160 new pilot episodes, raw CSVs, step traces, paired statistics |
| 2 | Review pilot with Bowen; freeze method/configuration; run 200 held-out starts per method | A2 high-cap confirmation (800 including private LM), A3 frontier (1,200 additional) |
| 3 | Transfer the frozen Full method to Fast-WAM at two speed conditions; no full ablation | 400 Full + 400 private LM rollouts, compatible controls reused |
| 4 | RoboCasa365: native screen, then Native/Uniform@2,3 before adding calibrated modules and Full at two conditions | 280 screen episodes; up to 2,310 test episodes/policy |

Stages 0 and 1 are the immediate assignment. You can prepare the new benchmark in parallel, but **do not launch all tasks, train VLA weights or train TVE now**. If an adapter or dependency is blocked, report it rather than invent results. The predictive candidates have not yet been validated end-to-end on real model weights.

## 2. Environment setup (Linux GPU server)

Prerequisites: git, git-lfs, uv, NVIDIA driver, EGL/OpenGL libraries and adequate disk. Run `nvidia-smi`, `df -h`, `uv --version`. Use isolated environments; do not modify the shared server driver or overwrite an existing working environment. See [ENVIRONMENT_SETUP.md](docs/ENVIRONMENT_SETUP.md) for system packages, pinned revisions, troubleshooting and official checkpoints.

### Terminal A: install and start the pi0.5 model server

```bash
git clone --branch response-experiments-20261217 https://github.com/2275861195-max/IROS-SpeedVLA.git
cd IROS-SpeedVLA
export REPO="$PWD"
git rev-parse HEAD
bash scripts/setup_env.sh core
bash scripts/setup_env.sh libero-pi05
cd "$REPO/external/openpi"
export XLA_FLAGS=--xla_gpu_deterministic_ops=true
export XLA_PYTHON_CLIENT_PREALLOCATE=false
CUDA_VISIBLE_DEVICES=0 uv run python "$REPO/scripts/serve_pi05_seeded.py" --port 8000
```

Keep Terminal A running. The official JAX checkpoint is gs://openpi-assets/checkpoints/pi05_libero, automatically downloaded on first load. Use our seeded server for paired comparisons. If an existing historical environment is available, prefer it after recording versions. No demonstration dataset or model training is required for this experiment.

### Terminal B: install LIBERO and run the simulator

Set REPO to the absolute clone path in this new shell.

```bash
export REPO=/absolute/path/to/IROS-SpeedVLA
cd "$REPO"
bash scripts/setup_env.sh libero-client
source "${SPEEDVLA_ENVS:-$REPO/.venvs}/libero-client/bin/activate"
export PYTHONPATH="$REPO/external/LIBERO"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
python -c 'import libero.libero'
python -m pytest tests/modules/test_predictive_response.py -q
python scripts/check_sim.py
python scripts/check_env.py --target libero --test-rollback --openpi-port 8000
```

Answer n if LIBERO asks to download demonstration data. The client uses Python 3.8, MuJoCo 3.2.3 and robosuite 1.4.1; the model server uses a separate Python 3.11 openpi environment. The fresh-install Numba pin differs from the historical freeze; require all six replay canaries and matched historical rollouts before treating the environments as equivalent. Check the JSON preflight result fields, not only the exit status. Installation and actual model-server acceptance still require testing on the GPU host. If running on a different server, set the runner's --host / --port appropriately.

## 3. Existing data — what Bowen will provide

The historical Native / Uniform / FW-11 per-episode CSVs for pi0.5 and Fast-WAM, plus existing TVE results are **not included in this public repository**. Bowen should supply the original CSVs and matching checkpoint/environment/seed/limit metadata and exact TVE schedule/model identity through a private channel, plus the private fixed Lag Matching implementation and golden trace. Until received, new-module smoke and raw data collection can proceed, but historical comparisons are provisional. Do not spend GPU time rerunning the whole archive. Verify task, init, key, simulator, controller, H/N, gripper sign, clipping, seed protocol and success definition. Re-run only missing or incompatible pairs, after discussion.

Use a fresh run directory per policy, benchmark, revision and configuration. Copy [configs/run_manifest.template.json](configs/run_manifest.template.json) to manifest.json and fill all applicable values. Default seed key=0 must be checked against the archive. Keep raw unpublished logs and checkpoints private.

## 4. Which code / methods to run

The frozen model emits action chunks. TVE chooses a speed per gripper segment, FW-11 protects 11 source rows after each executed gripper transition, M2 estimates the physical response online, and M3 performs constrained multi-step translation reconstruction. Only the arm translation is corrected in the current predictive candidate; rotation and gripper remain unchanged. No new policy training.

| CLI method | What it tests | Data |
|---|---|---|
| native | original policy | reuse archived paired starts |
| fw11@2, fw11@2.5, fw11@3 | fixed-speed FW-11 | reuse archive where compatible |
| tve@2/3 | FW-11 + TVE, open=2x / closed=3x | reuse compatible TVE data; only fill missing pairs |
| tve@3/2 | FW-11 + TVE, reverse rates | same |
| predictive@3 | FW-11 + M2/M3, TVE off | new |
| tve_predictive@2/3 | FW-11 + TVE + M2/M3 | new |
| tve_predictive@3/2 | same with reverse rates | new |
| predictive1@3 | single-step response ablation | new, included in pilot |
| tve_predictive1@2/3 | single-step with TVE | targeted follow-up |
| private fixed Lag Matching | strong simple compensation reference | private implementation required; no public CLI yet |

Code entry points: [scripts/run_libero.py](scripts/run_libero.py) (pi0.5 evaluation), [src/pcr/methods.py](src/pcr/methods.py) (method factory), [src/pcr/retimer.py](src/pcr/retimer.py) (FW-11 and retiming), [src/pcr/tve.py](src/pcr/tve.py) (TVE), [src/pcr/predictive_response.py](src/pcr/predictive_response.py) (M2/M3), [src/pcr/predictive_controller.py](src/pcr/predictive_controller.py) (preview integration). See [PREDICTIVE_ALGORITHM.md](docs/PREDICTIVE_ALGORITHM.md) for math and limitations. TVE is fixed-rate only for this round.

### 4.1 Smoke test — start with these commands

In Terminal B, after the server is available:

```bash
python scripts/run_libero.py --methods native fw11@3 \
  --suites libero_goal --tasks 2 --inits 0-1 --key 0 --seeded \
  --out runs/parity.csv --trace-dir runs/parity_traces

python scripts/run_libero.py \
  --methods predictive1@3 predictive@3 tve_predictive@2/3 tve_predictive@3/2 \
  --suites libero_goal --tasks 0,2 --inits 0-1 --key 0 --seeded \
  --out runs/smoke.csv --trace-dir runs/smoke_traces
```

Use the archive-matching seed protocol if different. The second command runs 16 new episodes (2 tasks x 2 starts x 4 methods). Confirm that the new methods run, the gripper protection is preserved, optimization activates, and fallback/latency are sensible. Send parity/smoke CSVs, traces and test output. If the model never activates or errors, stop and report the trace.

### 4.2 Module pilot — 160 new episodes, not the full benchmark

Four representative tasks: LIBERO-Spatial 0 (ordinary placement), LIBERO-Goal 0 (drawer), Goal 2 (transport), Goal 9 (precise placement). Ten starts each, init 0–9, archive-matched key. Four new methods. Do not add old controls by default. Only fill missing same-schedule TVE-only pairs; historical learned TVE is not equivalent to fixed TVE.

```bash
mkdir -p runs/module_pilot
python scripts/plan_response_runs.py --phase module-pilot \
  --out runs/module_pilot/raw --scope-out runs/module_pilot/scope.csv \
  > runs/module_pilot/run.sh
bash runs/module_pilot/run.sh
python scripts/report_module_traces.py \
  --trace-dir runs/module_pilot/raw/traces \
  --out runs/module_pilot/reports/module_metrics.csv
```

Check the generated scope and command file before launching. Each worker writes a separate CSV; never append from several processes to the same file. Use a fresh directory if changing code or config. Run the private Lag Matching on these same starts once available; predictive1@3 is already in the pilot. Do not report the private baseline as implemented until golden parity is confirmed.

### 4.3 Paired analysis — after receiving the historical archive

Place audited historical CSVs in a private directory. Example assumes separate native and FW-11 files; change these paths to the actual files. Avoid duplicate records.

```bash
python scripts/report_paired_results.py \
  --csv /private/archive/pi05_native.csv /private/archive/pi05_fw11.csv /private/archive/pi05_tve.csv runs/module_pilot/raw/*.csv \
  --scope runs/module_pilot/scope.csv \
  --methods native fw11@3 tve@2/3 tve@3/2 predictive1@3 predictive@3 tve_predictive@2/3 tve_predictive@3/2 \
  --reference native --out runs/module_pilot/reports
```

This produces summary.csv, paired_episodes.csv, missing_pairs.csv and audit.json. Missing pairs or incompatible metadata block final comparative claims, not raw data collection. Repeat with selected TVE as the reference and its matching combined method in a separate report directory. Include compatible FW-11@2 and @2.5 in the speed frontier. Use actual speed, not nominal speed.

### 4.4 Confirmation — only after reviewing the pilot

Freeze the method and tuning on development data. Use ten preselected LIBERO tasks and independent init 10–29 (200 starts per method). See [configs/representative_tasks.yaml](configs/representative_tasks.yaml). Use explicit --methods to run predictive1@3, predictive@3 and the selected Full cap3 schedule (600 public episodes), plus 200 private LM@3 separately. Run A3 frontier only after review; see EXPERIMENT_EXECUTION_PLAN.md. Use a new scope and output directory.

```bash
mkdir -p runs/module_confirm
python scripts/plan_response_runs.py --phase module-confirm \
  --methods predictive1@3 predictive@3 tve_predictive@2/3 \
  --out runs/module_confirm/raw --scope-out runs/module_confirm/scope.csv \
  > runs/module_confirm/run.sh
# After review and method freeze:
bash runs/module_confirm/run.sh
```

The command above illustrates open-slow TVE; replace its last arm with tve_predictive@3/2 if the opposite direction was frozen on dev. Compare FW-11 vs TVE; FW-11 vs predictive; TVE vs same-rate TVE+predictive; predictive vs combined at matched realized speed; and private fixed LM vs candidate. For M2/M3 claims, compare prediction accuracy and horizon 1 vs multi-step separately. A simple baseline may win; retain negative results.

## 5. Exactly what data to send back

Please send the **raw files**, not screenshots or only an average SR. Detailed field definitions and example analysis commands: [DATA_DELIVERY.md](docs/DATA_DELIVERY.md).

| Output | Required contents |
|---|---|
| manifest.json + scope.csv | git/weight SHA, Python/CUDA/GPU, simulator versions, controller and action mapping, exact task/init/key, rates, H/N, window, seed protocol |
| raw/*.csv | every attempted valid episode: method, task, init, key, official success, steps, limit, consumed rows, queries, gripper flips, selected rates, elapsed seconds |
| raw/traces/**/*.json | raw policy chunks, before/after position, gripper opening, cursor, nominal/sent/expected-clipped actions, pre-step model parameters and history, effective horizon, optimizer status, fallback, timing |
| reports/summary.csv | SR, paired SR difference and CI, joint-success speedup, common-start counts, steps, queries, wall time and cost per success |
| reports/audit.json + missing_pairs.csv + paired_episodes.csv | exact pairing and completeness audit |
| reports/module_metrics.csv | model availability, optimization/fallback rates, horizon distribution, saturation, conditional forecast RMSE at K=1–4, matched direct-command RMSE, plan/fit time |
| videos/ + failure_review.csv | 5–10 informative matched examples and failure evidence; include unsuccessful cases, not only good examples |
| status.md | completed/missing/invalid episodes, environment and blockers, interpretation, next recommended test |

For example, an episode-level row has columns `method,suite,task,init,key,success,steps,limit,rows,queries,flips,speeds,seconds`. Preserve the actual values and use NA for unavailable measurements; no invented metrics. Record runtime errors separately. Archive provenance is essential.

Main success metric is unconditional success over the common planned starts. Realized speedup is the ratio of summed control steps among jointly successful starts; also report the all-method joint-success intersection. Report wall-clock separately and profile on comparable hardware. Compare SR at matched realized speeds; no conclusion from slower execution alone. Forecast error is conditional on logged future commands and uses no future observed response; it is not oracle accuracy. Check whether multi-step optimization actually uses horizons >1. The current summary scripts automate the main paired and trace tables; per-task tables, full model ablations, video review and benchmark ports still need explicit completion.

## 6. Fast-WAM, RoboCasa365 and CALVIN — subsequent tasks

| Benchmark | Policy | Work |
|---|---|---|
| LIBERO | pi0.5 | first validate new modules with commands above |
| LIBERO | Fast-WAM | reuse existing environment, checkpoints, old FW-11 data; port the same retimer + after-step feedback to historical runner |
| RoboCasa365 | pi0.5 | official RoboCasa checkpoint and isolated environment |
| RoboCasa365 | GR00T-N1.5 | official RoboCasa checkpoint and isolated environment |
| CALVIN (optional, do not launch yet) | pi0.5 | frozen RLinf ABC→D SFT checkpoint; long-horizon chain transfer only if needed |

Fast-WAM: evaluate only the frozen Full at caps 2 and 3, and private LM at 2 and 3 if ready; no full module ablation. `bash scripts/setup_env.sh fastwam` pins source only. The original runner/environment is preferable. The current run_libero.py is pi0.5-only; do not run it pretending to use Fast-WAM. Confirm action representation, H/N and position scale before adding feedback.

RoboCasa: follow [ENVIRONMENT_SETUP.md](docs/ENVIRONMENT_SETUP.md) for source checkout, simulator/assets, official checkpoint downloads and model forks. GR00T dependency resolution and both policy adapters remain unverified. Use official native parity first. Seven tasks: PickPlaceCounterToStove, PickPlaceCounterToCabinet, OpenDrawer, CloseFridge, SlideDishwasherRack, TurnOffStove, PickPlaceSinkToCounter. Screen all seven at native speed, 20 starts/task/policy, retain all results; SR >=65% qualifies for the primary independent test (30 new starts per eligible task). Calibrate the gripper window and map arm channels separately from base/torso/mode. Do not copy 11 rows or 0.05m scaling blindly. First evaluate Native and Uniform@2/@3, then calibrated FW, TVE, verified LM and frozen Full at two conditions on identical starts. Do not repeat full M2/M3 ablation on transfer. Do not start all 365 tasks. Compare relative improvements within each benchmark/policy, not absolute SR across different benchmarks.

CALVIN is **not required for the current assignment**. Only if a specific long-horizon research question remains after LIBERO/RoboCasa review, use the frozen RLinf/RLinf-Pi05-CALVIN-ABC-D-SFT checkpoint, scene D, and up to 100 preselected official five-instruction sequences, stratified by first task (grasp, drawer, slider, push, button/light). Preserve the full chain and report success@1–5 and average completed length, not an official all-1000-chain score. The existing CALVIN wrapper is baseline-only and not validated with M2/M3; follow [BENCHMARK_SCOPE.md](docs/BENCHMARK_SCOPE.md) for task selection, official environment references and port acceptance. No full suite by default. BiGym remains optional. LIBERO may expand to all 40 only after method freeze if a full-suite main result is needed and paired controls/resources permit.

## 7. Handoff and status

Before scaling, send the environment and pilot artifacts listed above, preferably as a private archive or secure storage path. We will review the results together and decide whether to retain TVE/M2/M3, revise the method or stop an unhelpful variant. No full E0–E4 diagnostic sweep or TVE-only value rediscovery is required unless it answers a specific observed failure.

**Known blockers:** actual real-weight end-to-end testing and full CPU suite on target host; private LM parity; historical archive access; Fast-WAM/RoboCasa/CALVIN integration. All current methods are candidates, not validated research findings.

Supporting documents: [Environment](docs/ENVIRONMENT_SETUP.md) · [Data contract](docs/DATA_DELIVERY.md) · [Algorithm](docs/PREDICTIVE_ALGORITHM.md) · [Task selection](docs/REPRESENTATIVE_TASKS.md) · [Previous Chinese README (historical only)](docs/LEGACY_README_CN.md).
