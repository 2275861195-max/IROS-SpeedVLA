#!/usr/bin/env bash
# Clone verified upstream benchmark & policy repositories into external/.
# Usage:
#   bash scripts/setup_repos.sh --all
#   bash scripts/setup_repos.sh --libero
#   bash scripts/setup_repos.sh --robocasa
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
EXT="$ROOT/external"
mkdir -p "$EXT"

MODE="${1:---all}"

clone_if_missing() {
  local name="$1"
  local url="$2"
  local dest="$EXT/$name"
  local commit="${3:-}"
  if [ -d "$dest/.git" ]; then
    echo "[SKIP] $name already exists at $dest"
  else
    echo "[CLONE] $name <- $url"
    git clone "$url" "$dest"
  fi
  if [ -n "$commit" ]; then
    echo "[CHECKOUT] $name -> $commit"
    git -C "$dest" checkout "$commit"
  fi
}

if [[ "$MODE" == "--libero" || "$MODE" == "--all" ]]; then
  # The versions behind our recorded runs; scripts/check_sim.py reproduces them step by step.
  clone_if_missing "LIBERO" "https://github.com/Lifelong-Robot-Learning/LIBERO.git" "f78abd68ee283de9f9be3c8f7e2a9ad60246e95c"
  clone_if_missing "openpi" "https://github.com/Physical-Intelligence/openpi.git" "15a9616a00943ada6c20a0f158e3adb39df2ccac"
  clone_if_missing "FastWAM" "https://github.com/yuantianyuan01/FastWAM.git" "7faa71108368fbb3b6885649f112af607427a2d4"
fi

if [[ "$MODE" == "--robocasa" || "$MODE" == "--all" ]]; then
  clone_if_missing "robocasa" "https://github.com/robocasa/robocasa.git" "f970a0aac4675a7e97ed5771cade4ade7044b2af"
  clone_if_missing "robocasa-leaderboard" "https://github.com/robocasa-benchmark/leaderboard.git"
  clone_if_missing "robocasa-groot" "https://github.com/robocasa-benchmark/Isaac-GR00T.git" "9d7d7a9eb7ad30bd8ce30448d9ab53a918b45b10"
  clone_if_missing "robocasa-openpi" "https://github.com/robocasa-benchmark/openpi.git" "ca4c6d710db75e276bc7c866a57bd7e4aee5b6e8"
fi

echo ""
echo "Done. Next steps:"
echo "  1. Install this diagnostic package: pip install -e ."
echo "  2. Install benchmark/policy environments in their dedicated venvs (see docs/ENVIRONMENT_SETUP.md)."
echo "  3. Run preflight check: python scripts/check_env.py --target all"
