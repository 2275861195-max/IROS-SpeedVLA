# Current benchmark scope and archive-first protocol

[EXPERIMENT_EXECUTION_PLAN.md](EXPERIMENT_EXECUTION_PLAN.md) defines exact batches and takes precedence on counts and rates. This scope decision and supersedes older instructions to repeat TVE-only runs or use all tasks. Historical FW-11 and TVE experiments already exist according to the project owner; their exact raw files, TVE variant (fixed or learned), seed/configuration and coverage must be provided privately before matched claims. This is not evidence that every fixed TVE arm or new combination was already tested. Reuse compatible cells, fill only missing ones. Do not repeat problem-discovery experiments by default or train TVE in this round.

## 1. First assignment: LIBERO (primary)

pi0.5 first, then Fast-WAM using its historical evaluator. Start with 2 tasks x 2 starts and the four new methods below; small native/FW parity check only. Then Spatial 0, Goal 0, Goal 2, Goal 9 x 10 starts (init 0–9) x 4 new methods = 160 new episodes on pi0.5 only, before any missing controls or private LM. Key defaults to 0 only if matching archive.

| Method | Role |
|---|---|
| predictive1@3 | FW-11 + online response model + one-step optimization |
| predictive@3 | FW-11 + online response model + multi-step optimization |
| tve_predictive@2/3 | complete candidate with fixed TVE open2/closed3 |
| tve_predictive@3/2 | reverse-rate combined control |
| native, FW-11, TVE-only | historical controls; rerun only missing compatible pairs |
| private fixed LM | required strong baseline, separately supplied and verified |

If the archived TVE uses another schedule or learned weights, retain it as a separate result; the current combination implements only fixed TVE. Do not call the two fixed-rate schedules equivalent to learned TVE. Obtain same-schedule TVE-only controls for the chosen combination if absent. The main question is whether prediction/reconstruction improves over existing FW-11/TVE and fixed LM at comparable time budget; isolate horizon 1 vs multi-step. First collect raw traces and review prediction error, effective horizon, activation, saturation, latency, paired success and realized speed. The four-arm pilot is a screening stage, not final evidence. Private LM is not part of this public code.

Confirm with ten fixed representative tasks x 20 independent starts (10–29) = 200 starts per method; freeze methods/config after dev. The generator supports --methods for agreed subsets. Full and LM frontier at caps 2,2.5,3,4 on pi0.5; ablations only at cap3. Fast-WAM uses frozen Full/LM at caps 2 and 3 only, with compatible archived controls. Do not expand to all 40 until the selected algorithm is stable. For the final paper LIBERO is the main benchmark: if archive coverage, resources and evidence permit, extend the frozen winning method to all 40 (with corresponding archived/paired controls), otherwise explicitly report the representative subset rather than a full-suite score. Main external comparator: FreeSpeed, reproduce compatible official method on matched starts rather than comparing unrelated reported means.

## 2. RoboCasa365 (cross-controller / articulation and contact)

Seven tasks from the official Atomic-Seen list, not all 365:
- PickPlaceCounterToStove and PickPlaceSinkToCounter: ordinary transport controls.
- PickPlaceCounterToCabinet: confined placement.
- OpenDrawer and SlideDishwasherRack: sustained linear contact.
- CloseFridge: articulated hinge, changing motion direction.
- TurnOffStove: precision rotation, including a limitation test of the translation-only candidate.

Use official frozen pi0.5 and GR00T-N1.5 trained weights. Native screen all seven (20 starts/task/policy, predeclared 65% gate); retain and report exclusions. Independent test 30 starts/task on eligible tasks, matched starts across methods. No post-hoc selection based on the new algorithm's gain. Calibrate gripper time, action channel mapping and controller units before transfer. Start with one policy and two tasks; only scale after native and accelerated interface acceptance. See ENVIRONMENT_SETUP.md. Official IDs: https://robocasa.ai/docs/build/html/tasks/atomic_tasks.html

## 3. CALVIN (optional long-horizon accumulation; not assigned)

Optional extension only. Do not install or launch CALVIN as part of the current assignment. LIBERO + RoboCasa365 are the two priority benchmarks; review whether another environment answers a distinct unresolved research question before authorizing CALVIN. Not yet a runnable predictive adapter. Motivation: FreeSpeed evaluates frozen pi0.5 on CALVIN ABC→D (1000 five-instruction sequences, Appendix A7); the same frozen SFT checkpoint is publicly available from RLinf. Our restricted experiment is a mechanism/generalization test, **not the official full CALVIN score**. Sources:
- https://arxiv.org/abs/2610.05734
- https://github.com/mees/calvin
- https://rlinf.readthedocs.io/en/latest/rst_source/examples/embodied/calvin.html
- https://huggingface.co/RLinf/RLinf-Pi05-CALVIN-ABC-D-SFT

Use scene D and official ABC→D sequence evaluator, preserving official initial states, language, success predicates and continuous state across subtasks. Choose up to 100 official five-instruction chains before any accelerated result: 20 per first-subtask stratum (lift_red_block_table, open_drawer, move_slider_left, push_red_block_right, turn_on_lightbulb), deterministic selection of unique sequence IDs from the official list; if a stratum is short, record actual count and freeze before testing. Preserve entire five-instruction chain, including later placement/stacking tasks when present; record their coverage, do not create impossible isolated tasks. Report first-subtask SR, success@1–5, mean completed length, full-chain SR, per-subtask and chain steps, jointly successful speedup and wall time. Do not equate this selected-chain result with published all-1000-chain numbers.

Installation entry points: official CALVIN repository with submodules and upstream install instructions; RLinf CALVIN docs for matching frozen pi0.5 SFT inference environment, evaluation config and validation data. Pin versions/checkpoint revisions after native acceptance. Avoid downloading entire training datasets unless the official evaluator actually requires them. Existing src/pcr/adapters/calvin.py supports baseline relative-action retiming only and was tested with a fake environment, not real predictive evaluation. It does not update M2 with post-step response. Its 30Hz, 0.02m relative action mapping, reversed gripper sign, target-relative controller and subtask reset conventions must be checked against the selected runner; do not copy LIBERO 0.05m or +/-4 clipping. Port after-step observation, calibrate M2/M3 and protect non-translation channels; fail closed until validated. Use native, uniform, calibrated FW, compatible fixed TVE, private LM if adapted, and the selected predictive combination at matched rates. Full 1000 sequences only if needed for a headline official score later.

BiGym/ACT/DP and Robomimic remain optional, not a fourth/fifth required benchmark. New environment preparation can overlap but GPU sweeps follow real LIBERO evidence.
