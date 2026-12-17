#!/usr/bin/env bash
# Isolated installation; no training, no experiment launches. Linux GPU host.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
EXT="$ROOT/external"
VENV="${SPEEDVLA_ENVS:-$ROOT/.venvs}"
mkdir -p "$EXT" "$VENV"
command -v uv >/dev/null || { echo 'Install uv first: https://docs.astral.sh/uv/getting-started/installation/'; exit 1; }
clone_pin() {
  local url="$1" dest="$2" rev="$3"
  if [[ ! -d "$dest/.git" ]]; then git clone --no-checkout "$url" "$dest"; fi
  if [[ -n "$(git -C "$dest" status --porcelain --untracked-files=no)" && "$(git -C "$dest" rev-parse HEAD)" != "$rev" ]]; then
    echo "Refusing to change dirty checkout $dest"; exit 1
  fi
  git -C "$dest" checkout --detach "$rev"
  git -C "$dest" rev-parse HEAD
}
make_env() {
  local name="$1" ver="$2"
  if [[ ! -x "$VENV/$name/bin/python" ]]; then uv venv --python "$ver" "$VENV/$name"; fi
  PY="$VENV/$name/bin/python"
}
install() { uv pip install --python "$PY" "$@"; }
report() {
  uv pip check --python "$PY"
  mkdir -p "$ROOT/runs/env"
  uv pip freeze --python "$PY" > "$ROOT/runs/env/$1.freeze.txt"
  "$PY" --version
}
case "${1:-}" in
 core)
  make_env core 3.11
  install -e "$ROOT[dev]"
  report core
  "$PY" -m pytest "$ROOT/tests"
  ;;
 libero-client)
  clone_pin https://github.com/Lifelong-Robot-Learning/LIBERO.git "$EXT/LIBERO" f78abd68ee283de9f9be3c8f7e2a9ad60246e95c
  clone_pin https://github.com/Physical-Intelligence/openpi.git "$EXT/openpi" 15a9616a00943ada6c20a0f158e3adb39df2ccac
  make_env libero-client 3.8
  install -r "$ROOT/envs/libero_client_install.txt"
  install --no-deps "$EXT/openpi/packages/openpi-client" -e "$ROOT"
  report libero-client
  echo "Activate: source $VENV/libero-client/bin/activate"
  echo "export PYTHONPATH=$EXT/LIBERO; export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl"
  echo "First import LIBERO interactively, then run scripts/check_sim.py"
  ;;
 libero-pi05)
  clone_pin https://github.com/Physical-Intelligence/openpi.git "$EXT/openpi" 15a9616a00943ada6c20a0f158e3adb39df2ccac
  (cd "$EXT/openpi"; git submodule update --init --recursive; GIT_LFS_SKIP_SMUDGE=1 uv sync --locked)
  echo "Use openpi's own .venv; start the seeded server as in ENVIRONMENT_SETUP.md."
  ;;
 fastwam)
  clone_pin https://github.com/yuantianyuan01/FastWAM.git "$EXT/FastWAM" 7faa71108368fbb3b6885649f112af607427a2d4
  echo "Reuse historical Fast-WAM environment if available. For clean install follow pinned README and ENVIRONMENT_SETUP.md; do not replace the pi05 LIBERO client."
  ;;
 robocasa-source)
  : "${ROBOCASA_REF:?Set audited RoboCasa 1.0.1 commit; see ENVIRONMENT_SETUP.md}"
  : "${ROBOSUITE_REF:?Set audited matching robosuite commit; see ENVIRONMENT_SETUP.md}"
  clone_pin https://github.com/robocasa/robocasa.git "$EXT/robocasa" "$ROBOCASA_REF"
  clone_pin https://github.com/ARISE-Initiative/robosuite.git "$EXT/robosuite" "$ROBOSUITE_REF"
  clone_pin https://github.com/robocasa-benchmark/openpi.git "$EXT/robocasa-openpi" ca4c6d710db75e276bc7c866a57bd7e4aee5b6e8
  clone_pin https://github.com/robocasa-benchmark/Isaac-GR00T.git "$EXT/robocasa-groot" 9d7d7a9eb7ad30bd8ce30448d9ab53a918b45b10
  make_env robocasa-sim 3.11
  install -e "$EXT/robosuite" -e "$EXT/robocasa" -e "$ROOT"
  report robocasa-sim
  echo "Activate $VENV/robocasa-sim and download assets explicitly; see ENVIRONMENT_SETUP.md."
  ;;
 *)
  echo "Usage: bash scripts/setup_env.sh {core|libero-client|libero-pi05|fastwam|robocasa-source}"
  exit 2
  ;;
esac
