# Handoff: required results, files and acceptance criteria

This document defines **what to return**, not expected positive results. Follow EXPERIMENT_EXECUTION_PLAN.md for authoritative batch counts/rates, BENCHMARK_SCOPE.md and the root README for archive-first order and ENVIRONMENT_SETUP.md for installation. Report negative findings and blocked items. Do not publish raw unpublished results or private LM implementation on this public GitHub repository.

## A. Execution order and exact scope

1. Environment preflight, full CPU tests, two-task/two-start smoke. Historical Native/Uniform/FW-11 and TVE archives for both pi0.5 and Fast-WAM: audit and reuse; only fill genuinely missing/mismatched cells. Do not rerun a whole baseline sweep.
2. Module pilot on pi0.5: Spatial 0 and Goal 0/2/9, starts 0–9, key matching history (default 0). First run predictive1@3, predictive@3, and combined tve_predictive@2/3 and @3/2. 160 new episodes (4x10x4); reuse compatible prior TVE data and fill only missing same-schedule controls; separately run private fixed LM for the same starts if integrated; record blocker if not. Check results before scaling.
3. Confirm on the ten frozen representative LIBERO tasks (see configs/representative_tasks.yaml), starts 10–29, default key0. 200 starts per method; freeze after pilot. A2 high-cap ablations; A3 Full/LM frontier at additional caps. Fast-WAM uses same scope after its interface/native parity, only frozen Full/LM at caps 2 and 3; existing Fast-WAM controls reused. Do not pretend pi0.5 CLI evaluates Fast-WAM.
4. After real LIBERO evidence, transfer selected candidate to RoboCasa365 pi0.5 and GR00T-N1.5. Seven predeclared task IDs; native-only screen 20 starts/task/policy at threshold 65%; report all screens and exclusions. Separate test starts (30/task) for each eligible task with Native, Uniform@2/@3 first, then calibrated FW, TVE, fixed LM (once verified), and frozen Full at two conditions. Core algorithm frozen; only controller/action-unit and gripper-window calibration per new platform. Compare 2x/3x with matched actual speed. RoboCasa adapter is not yet implementation-complete; resolve before launch. Do not run all 365 tasks. CALVIN is an optional extension, not part of the current assignment; see BENCHMARK_SCOPE.md for frozen π0.5 ABC→D, up to 100 selected official chains, and additional success@1–5, completed-length and subtask data. Report the restricted scope explicitly.

## B. Run directory layout (one policy + benchmark per directory)

    runs/<stage>/<benchmark>/<policy>/<run_id>/
      manifest.json                 # copy configs/run_manifest.template.json, fill values
      scope.csv                     # exact expected suite,task,init,key rows
      planned_methods.txt           # one method name/config per line, hash private LM code
      environment/                  # pip freeze, GPU/driver, git revs, preflight JSON, pytest log
      raw/                          # immutable CSV shards (one writer per file)
      archive/                      # matching historical CSV or references/checksums; private
      traces/                       # one JSON per new episode, all starts incl failures
      videos/                       # selected paired examples with task/init/seed/method names
      reports/
        summary.csv                 # common-start main table
        paired_episodes.csv         # rows used for all-method comparisons
        missing_pairs.csv           # expected but absent
        audit.json                  # complete or provisional
        module_metrics.csv          # per-episode diagnostic summary
        table_by_task.csv            # same metrics per task, include low/negative results
        ablations.csv               # focused horizon/response/baseline comparisons
        failure_review.csv          # human-reviewed labels, not invented automatically
        status.md                   # completed/blocked, conclusions, next decision

Keep historical archive and raw new data separate. Copy data privately or share paths + checksums; do not check into git. Record the exact command and stderr for each failed attempt. Resume only within the same immutable manifest; new code/config means new run ID. Never use identical filename for different seed, checkpoint or controller.

## C. Minimal raw episode CSV contract (all policy/benchmark adapters)

Current LIBERO runner already emits: method,suite,task,init,key,success,steps,limit,rows,queries,flips,speeds,seconds.
- suite/task: stable benchmark task identity (RoboCasa: suite atomic_seen, task official string ID).
- init: exact initial-state index or reproducible seed/start ID; key: policy noise seed group. Record actual seed protocol in manifest. IDs must be consistent across methods. One directory per policy/checkpoint/benchmark; do not mix.
- success: official task-success predicate 0/1 (not merely terminated); steps: active physical control ticks, same settle and timeout convention; limit: official/common budget. Include all attempts, not just native successes. Runtime exceptions are recorded separately as blocked/invalid, not fabricated success/failure.
- rows: consumed source rows (fractional allowed); queries: actual policy calls; flips: executed gripper transitions; speeds: selected segment rates; seconds: measured host elapsed time incl policy inference and simulation, excluding trace serialization. Same instrumentation for all timed controls. Missing historical wall time -> NA, not zero. Do not compare wall time across different GPU hosts unless separately profiled.
- For each benchmark record measured control_hz and conversion; control time=steps/control_hz. Simulated-time speedup is not real-world wall-clock speedup.

## D. Per-step/Query trace contract

Current LIBERO --trace-dir writes raw action chunk + query index, query latency and chunk hash; state hashes; for each step:
- chunk, step, u0, u1, rate, source row, query_started, window_before, nominal, sent, applied_arm (expected normalized post-clip command, not measured motor action).
- pre/post position, gripper opening, model coefficients and last two measured responses **before** issuing action; post-update fit diagnostics; optimizer convergence, effective horizon, fallback reason and KKT residual; plan/fit/environment timing.
- TVE decisions and counts. Save the actual position scale and controller limit. Rotation/base channels and gripper remain unmodified in current translation-only candidate.
- For Fast-WAM/RoboCasa port equivalent fields; if unsupported, explicitly mark missing field in manifest. Never label an unsupported cross-track metric as zero.

Metrics derive only from logged data. Conditional K-step RMSE in report_module_traces uses the frozen pre-step model and logged subsequent applied commands, recursively predicts without future observations. This measures system identification conditional on known inputs, NOT a deployable counterfactual or proof of native trajectory reconstruction. Report valid forecast sample counts and coverage; compare with command-only on identical anchors. For fixed vs first-order vs second-order response comparisons, replay identical held-out logged command/response data, fit/calibrate only dev; update online strictly after observation. The exact multi-model replay and true native-reference trajectory oracle are follow-up tools, not implemented in current summary. If needed, run fixed-anchor E1 only on selected cases with verified rollback and identical source/time budget.

## E. Tables we need

| Table | Required columns and comparison |
|---|---|
| T1 module pilot and confirm (per policy) | method, planned/recorded/matched, successes, SR%, paired delta SR pp (95% task-cluster bootstrap CI), wins/losses, native joint-success count, realized control-step speedup, all-method success-intersection speedup, mean steps/queries/wall seconds, cost per success |
| T2 speed frontier | method, nominal rates, actual speedup, SR with same scope; match realized speed within predeclared +/-5% relative tolerance or report neighboring frontier points; no cherry-picked rates |
| T3 response/optimization | model-valid%, optimized%, fallback% among accelerated steps, horizon 1–4 counts, saturation%, plan+fit p50/p95 ms, forecast RMSE K=1..4 with counts, direct-command RMSE on same anchors |
| T4 ablation | FW, TVE, fixed LM, predictive1, predictive4, TVE+predictive4; compare TVE+predictive vs same TVE schedule; compare 1 vs 4 with same model; fixed vs online, first vs second order and no-response regularizer only if corresponding controlled interface implemented |
| T5 generalization | policy/benchmark/split/controller protocol, screen eligibility, same T1 metrics within group, relative improvement vs that group's FW/native; not absolute cross-benchmark SR difference |
| T6 failure review | task/start/method, official success, reviewed failure category, relevant step, trace/video reference, reviewer note (uncertain allowed) |

T1: SR over all predeclared common starts, including native failures. Also report native-success-conditioned SR separately if needed; do not replace unconditional table. Realized speedup = sum reference steps / sum method steps among starts both succeeded. Main RS reference is native; additional paired comparison vs FW or same TVE via --reference. Report both pair-specific and all-method joint-success intersection; if no common success -> NA. Cost per success = total active steps or total wall seconds over all attempts divided by successes. Paired bootstrap resamples tasks (few tasks means wide/unstable CI). No universal claim from pilot. Per-task table, matched-speed curve and external method reproduction are required final analysis, not automatically complete via current script.

T3: report effective horizon especially because H=10, 3x often leaves only 3 physical steps. If most steps are fallback or horizon1, no evidence for long-horizon optimization. At 20Hz the nominal control period is 50ms; compare p95 added compute against remaining controller budget (including inference scheduling). Saturation uses sent normalized command outside +/-4 in LIBERO; other platforms use actual calibrated limits. Do not describe expected clip as ground truth tracking.

Videos: 5–10 informative matched failures or successes per key comparison (not only best examples), especially drawer/contact, transport, alignment. Do not automatically assert contact causes; use observed evidence, label unknown when necessary.

## F. Commands

After env acceptance and historical metadata audit, choose a fresh run path:
```bash
mkdir -p runs/module_pilot
python scripts/plan_response_runs.py --phase module-pilot --out runs/module_pilot/raw --scope-out runs/module_pilot/scope.csv > runs/module_pilot/run.sh
bash runs/module_pilot/run.sh
# Add private fixed LM and single-step ablation runs separately once verified.
# One policy only; replace paths with audited historical CSV files:
python scripts/report_paired_results.py --csv /private/archive/pi05_native.csv /private/archive/pi05_fw11.csv /private/archive/pi05_tve.csv runs/module_pilot/raw/*.csv --scope runs/module_pilot/scope.csv --methods native fw11@3 tve@2/3 tve@3/2 predictive1@3 predictive@3 tve_predictive@2/3 tve_predictive@3/2 --reference native --out runs/module_pilot/reports
python scripts/report_module_traces.py --trace-dir runs/module_pilot/raw/traces --out runs/module_pilot/reports/module_metrics.csv
```
Run report_paired_results again with the selected TVE as reference and only the matched comparison methods; separate report folder. Include historical FW-11@2 and @2.5 for the speed frontier after audit. A missing-pairs audit is a blocker for final conclusions, not justification to discard starts. For RoboCasa create scope.csv from independently chosen eligible tasks and official seeds; use same normalized CSV contract but never merge different policies. If older archives use other names, create a documented immutable conversion with original hash.

Confirm command: change module-pilot to module-confirm, use new output directory and scope.csv. This selects 10 tasks x 20 starts. Do not launch before reviewing pilot. If using --inits/--key overrides, declare before running and match archive exactly.

## G. Milestone handoff / gates

| Gate | What to send back before proceeding |
|---|---|
| Environment | git/checkpoint SHA, freeze, pytest log, simulator replay + canaries, unresolved errors |
| Pilot | scope, raw logs, audit, T1/T3, 5 matched videos, which modules actually activate, private LM status |
| Confirm | frozen manifest, T1–T4, confidence intervals and evidence for/against each component |
| New benchmark | official native parity and action mapping, screen table for all seven tasks, held-out data/T5/T6 |

Stop large sweeps if code mismatch, missing historical pairs, no model excitation, persistent fallback, numerical instability, excessive latency or unverified benchmark adapter. Do not assume a new module is useful simply because it has higher complexity. Report failures honestly and decide the next modification jointly.

### Short status.md template
- Branch/commit and run ID:
- Environment/weights and preflight:
- Expected / complete / missing / invalid episodes by method:
- Archive source / matching evidence:
- Key numerical results and CI:
- Which module/assumption is supported or contradicted:
- Blockers and reproducible commands:
- Next recommended run (scope, methods, estimated GPU resources from measured throughput):
