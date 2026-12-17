#!/usr/bin/env bash
# Copy-paste batch command templates for the GPU server (Stage-1 Zero-Training Diagnostics).
# Edit HOST/PORT and run one block at a time; inspect outputs before scaling up.
set -euo pipefail

OUT="runs/stage1_$(date +%Y%m%d)"
mkdir -p "$OUT"

echo "=== [1] LIBERO + pi0.5 (requires openpi server running on 127.0.0.1:8000) ==="
# 1a. Preflight check (incl. MuJoCo deterministic rollback test)
python scripts/check_env.py --target libero --test-rollback --openpi-port 8000

# 1b. E0: Same-state physical divergence (standard pilot: libero_goal task 2)
python scripts/run_stage1.py --benchmark libero --policy pi05 --exp e0 \
  --suite libero_goal --task-id 2 --init-start 0 --init-end 9 \
  --port 8000 --output-dir "$OUT/libero_e0" --save-videos 3

# 1c. E1-Oracle: Strictly time-matched B0 vs SE3 vs Oracle-B vs Oracle-C (at 3x)
python scripts/run_stage1.py --benchmark libero --policy pi05 --exp e1 \
  --suite libero_goal --task-id 2 --init-start 0 --init-end 9 \
  --speed 3.0 --port 8000 --output-dir "$OUT/libero_e1" --save-videos 3

# 1d. E2: Strictly time-matched transition curves on low-friction wine bottle (mu=0.5, 40x mass)
python scripts/run_stage1.py --benchmark libero --policy pi05 --exp e2 \
  --suite libero_goal --task-id 2 --init-start 0 --init-end 19 \
  --speed 3.0 --pad-friction 0.5 --mass-scale 40.0 \
  --port 8000 --output-dir "$OUT/libero_e2_mu0p5"

# 1e. E3: Static coverage sweep + paired same-state counterfactual requery forks
python scripts/run_stage1.py --benchmark libero --policy pi05 --exp e3 \
  --suite libero_goal --task-id 2 --init-start 0 --init-end 9 \
  --speed 3.0 --drift-thresh 0.020 --port 8000 --output-dir "$OUT/libero_e3"

echo "=== [2] RoboCasa + GR00T (requires Isaac-GR00T server on 127.0.0.1:5555) ==="
# 2a. Preflight check
# python scripts/check_env.py --target robocasa --test-rollback --groot-port 5555

# 2b. Step 0: Screen Atomic-Seen tasks at Native 1x (keep only SR >= 65%)
# for task in PickPlaceCounterToStove PickPlaceCounterToCabinet OpenDrawer CloseFridge SlideDishwasherRack TurnOffStove PickPlaceSinkToCounter; do
#   python scripts/run_stage1.py --benchmark robocasa --policy groot --exp screen \
#     --task-name "$task" --init-start 0 --init-end 19 --port 5555 --output-dir "$OUT/robocasa_screen"
# done

# 2c. Run E0/E1/E2/E3 on the screened high-baseline RoboCasa tasks
# python scripts/run_stage1.py --benchmark robocasa --policy groot --exp e1 \
#   --task-name OpenDrawer --init-start 20 --init-end 49 --speed 3.0 --port 5555 --output-dir "$OUT/robocasa_e1"

echo "=== [3] Generate Markdown & CSV summary tables ==="
python scripts/summarize_results.py --input-dir "$OUT" --output-md "$OUT/SUMMARY.md" --output-csv "$OUT/SUMMARY.csv"
