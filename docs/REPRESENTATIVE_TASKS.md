# Literature-grounded representative experiments (supersedes full-suite P3/P4 expansion)

Goal: test mechanism-specific generalization, not maximize a benchmark-wide score. Selection is based on task semantics and original benchmark membership, not our method's observed gain. Freeze this list before running any accelerated confirmation; report the entire list including negative results and native-screen exclusions. Call it a **representative subset** in the paper.

## References and what they justify

- [LIBERO official task map at pinned revision](https://raw.githubusercontent.com/Lifelong-Robot-Learning/LIBERO/f78abd68ee283de9f9be3c8f7e2a9ad60246e95c/libero/libero/benchmark/libero_suite_task_map.py) — exact zero-based task IDs.
- [Fast-WAM](https://arxiv.org/abs/2603.16666) evaluates LIBERO/RoboTwin; use the same LIBERO subset across π0.5 and Fast-WAM rather than confound policy and task.
- [RoboCasa365, ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/a05003fdb1e9562ab0c0a9719ea4de10-Abstract-Conference.html), [official Atomic tasks](https://robocasa.ai/docs/build/html/tasks/atomic_tasks.html), [official target list mirrored by OpenWAM](https://github.com/OpenWAM-Official/OpenWAM/blob/main/benchmarks/robocasa365/target_tasks.txt): select existing Atomic-Seen tasks representing different mechanical interactions.
- [GR00T N1.5 official submission](https://github.com/robocasa-benchmark/leaderboard/blob/main/submissions/gr00t_n1.5_2026_05_19.json): Atomic-Seen 50.7% on v1.0.1; [π0.5 official submission](https://github.com/robocasa-benchmark/leaderboard/blob/main/submissions_md/pi05_2026-04-02.md): 39.6% on v1.0.0. These are split averages, not task-level success rates and not directly comparable versions. Native screening is essential; never infer that a selected task will reach 65%.
- [FreeSpeed](https://arxiv.org/abs/2610.05734), [PTS](https://arxiv.org/abs/2611.01390), [RoboPace](https://arxiv.org/abs/2610.09696): relevant frozen-policy acceleration comparators. Reproduce official methods under matched action semantics and report mismatches; don't treat a different paper's reported speed as a paired baseline.
- [CRISP](https://arxiv.org/abs/2612.13380) motivates using already generated suffix actions for controller-conditioned prediction and joint optimization, but its target is collision avoidance; ours is response tracking under a fixed time budget.
- [Diffusion Policy](https://journals.sagepub.com/doi/10.1177/02783649241273668) uses robomimic manipulation tasks including ToolHang. Square/ToolHang are optional precision stress tests, not required until frozen compatible checkpoints are available.

## LIBERO representative subset: 10 tasks

| Suite / ID | Task | Hypothesized mechanism (not established result) |
|---|---|---|
| spatial 0 | Bowl between plate and ramekin to plate | ordinary grasp/placement control |
| spatial 4 | Bowl from top drawer to plate | confined extraction, clearance |
| object 0 | Alphabet soup to basket | ordinary transport control |
| object 7 | Milk to basket | object geometry and orientation change |
| goal 0 | Open middle drawer | sustained constrained motion |
| goal 2 | Wine bottle to cabinet top | elevated placement, grip/transport |
| goal 7 | Turn on stove | small articulated contact |
| goal 9 | Wine bottle onto rack | precise alignment / terminal state |
| long 3 | Bowl into bottom drawer and close it | multiple interaction transitions |
| long 5 | Book into back caddy compartment | narrow insertion-like placement |

Use exact pinned task language at runtime and log BDDL hash. π0.5 historical pilot may still be 8 tasks for continuity; use the above ten tasks for prospective development and independent confirmation of new modules. Fast-WAM uses the same ten only. Do not launch all 40 unless explicitly extending the study. 20 held-out starts per task = 200 episodes per method per policy (rather than 800). Use init 0–9 key0 for calibration/dev; init 10–29 key1 for held-out confirm. If insufficient init count, freeze common available IDs before testing. Default confirm speeds 3×; 2×/2.5×/4× follow only as frontiers. Keep old full results separately; do not combine unmatched task sets.

## RoboCasa365 representative subset: 7 tasks

| Official Atomic-Seen ID | Mechanism |
|---|---|
| PickPlaceCounterToStove | ordinary transport / placement |
| PickPlaceCounterToCabinet | confined placement / clearance |
| OpenDrawer | sustained linear constraint |
| CloseFridge | hinge / direction change |
| SlideDishwasherRack | sustained contact, sliding |
| TurnOffStove | small rotational contact |
| PickPlaceSinkToCounter | transfer/control task |

These replace old alias names (PnPCounterToCab, OpenSingleDoor, etc.). Verify task ID and split in the official runner, version 1.0.1, horizon convention and checkpoint revision. Screen **all seven** with native only, 20 episodes/task/policy, fixed independent starts; require >=65% for primary acceleration table. Keep excluded tasks and native results visible; do not replace them based on accelerated scores. If few pass, report blocker; optionally report low-native tasks separately with native-conditional diagnosis. Do not tune thresholds after seeing accelerated results. Test 30 independent starts per eligible task per policy, with native re-run on those starts. Use the common eligible set for direct cross-policy comparisons, and disclose per-policy eligible sets. GR00T and π0.5 must use their corresponding official trained weights, never base or LIBERO weights. Maximum 210 episodes/method/policy after screening. Start with native, uniform, calibrated FW, private fixed LM, winner predictive arm at 3× (2× if native protocol requires), then expand speed points if useful. Current 12D adapter is not yet validated; no blind reuse of LIBERO 7D hook.

## What the new code can actually run

**Current priority:** see [NEW_MODULE_FIRST.md](NEW_MODULE_FIRST.md) for module-dev/module-confirm, historical data reuse, and the combined fixed TVE + predictive methods. The older commands below are fallback/ablation recipes, not the default batch.

LIBERO only (7D delta, fixed FW-11, TVE off): `predictive1@3` (horizon 1) and `predictive@3` (horizon <=4). Both use online second-order response fit; the latter sees existing compressed suffix in current chunk only, stops at executed gripper change, executes first optimized action then replans. They are independent predictive alternatives built on FW-11, **not yet private-LM upgrades**. The private LM is a required separate strong baseline; exact nested comparison needs a private proposal adapter and parity before claims of improvement over LM. Model/solver parameters in code are initial dev settings, not validated values.
 
```bash
python -m pytest tests/modules/test_predictive_response.py -q
python scripts/run_libero.py --methods native fw11@3 predictive1@3 predictive@3 --suites libero_goal --tasks 2 --inits 0-1 --key 0 --seeded --out runs/predictive_smoke.csv --trace-dir runs/predictive_smoke_trace
mkdir -p runs
python scripts/plan_response_runs.py --phase predictive-dev --out runs/predictive_dev > runs/predictive_dev.sh
bash runs/predictive_dev.sh
python scripts/plan_response_runs.py --phase predictive-confirm --out runs/predictive_confirm > runs/predictive_confirm.sh
```
Only run confirm after dev config freeze, CPU parity, real-weight canary and module telemetry review. The commands do not include the private LM or external baselines; add those separately once their official/private adapters are validated. Keep raw per-start comparisons, including all failed starts and wall time. No GPU run has been verified here.

The predictive command generator enables per-episode JSON traces under the output directory. Keep these and the manifest private. The trace's applied_arm is the expected normalized command after the configured +/-4 input clip, not an independently sensed motor command; verify the controller mapping during P0.
