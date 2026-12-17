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
  clone_if_missing "LIBERO" "https://github.com/Lifelong-Robot-Learning/LIBERO.git"
  clone_if_missing "openpi" "https://github.com/Physical-Intelligence/openpi.git"
  clone_if_missing "FastWAM" "https://github.com/yuantianyuan01/FastWAM.git" "7faa71108368fbb3b6885649f112af607427a2d4"
fi

if [[ "$MODE" == "--robocasa" || "$MODE" == "--all" ]]; then
  clone_if_missing "robocasa" "https://github.com/robocasa/robocasa.git"
  clone_if_missing "robocasa-leaderboard" "https://github.com/robocasa-benchmark/leaderboard.git"
  clone_if_missing "Isaac-GR00T" "https://github.com/NVIDIA/Isaac-GR00T.git"
  clone_if_missing "robocasa-openpi" "https://github.com/robocasa-benchmark/openpi.git"
fi

echo ""
echo "Done. Next steps:"
echo "  1. Install this diagnostic package: pip install -e ."
echo "  2. Install benchmark/policy environments in their dedicated venvs (see docs/PHD_RUNBOOK.md)."
echo "  3. Run preflight check: python scripts/check_env.py --target all"
