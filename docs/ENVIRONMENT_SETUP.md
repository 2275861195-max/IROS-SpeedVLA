# Environment setup for Hanyi / SpeedVLA collaborators

Follow NEW_MODULE_FIRST.md for experiments. Set up LIBERO first, prepare RoboCasa only for the next phase. These instructions are source-audited, not a claim of successful clean installation on your server. No training, no entire demonstration dataset required for ordinary frozen-policy evaluation. Reuse the original Fast-WAM and pi0.5 environments if available.

## 0. Common Linux prerequisites

Ubuntu/Linux x86_64, git, git-lfs, uv, working NVIDIA driver, EGL libraries, sufficient storage. Check nvidia-smi, df -h, and uv --version. For Ubuntu with administrator approval install libegl1 libgl1 libosmesa6 libglfw3 ffmpeg build-essential git-lfs. Never upgrade a shared NVIDIA driver to fix a Python dependency without consulting the server administrator.

```bash
git clone https://github.com/2275861195-max/IROS-SpeedVLA.git
cd IROS-SpeedVLA
git checkout response-experiments-20261217
export REPO="$PWD"
bash scripts/setup_env.sh core
```

The script creates local .venvs (or SPEEDVLA_ENVS) and external checkouts, never changes your existing conda environments. Each step is opt-in. Save the printed revision, Python and pip freeze. Do not commit checkpoints, assets, results, tokens or environment folders.

## 1. LIBERO / pi0.5 (first priority)

### Terminal A: frozen model GPU server
```bash
cd "$REPO"
bash scripts/setup_env.sh libero-pi05
cd "$REPO/external/openpi"
export XLA_FLAGS=--xla_gpu_deterministic_ops=true
export XLA_PYTHON_CLIENT_PREALLOCATE=false
CUDA_VISIBLE_DEVICES=0 uv run python "$REPO/scripts/serve_pi05_seeded.py" --port 8000
```
Official JAX checkpoint gs://openpi-assets/checkpoints/pi05_libero (downloaded on first load). Openpi revision 15a9616a00943ada6c20a0f158e3adb39df2ccac. Use the seeded server only for matching historical seeded experiments, and keep it on an access-controlled host/network. Check checkpoint hash/identity with archived runs.

### Terminal B: simulator CPU/client
```bash
cd "$REPO"
bash scripts/setup_env.sh libero-client
source "${SPEEDVLA_ENVS:-$REPO/.venvs}/libero-client/bin/activate"
export PYTHONPATH="$REPO/external/LIBERO"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
python -c 'import libero.libero'
python scripts/check_sim.py
python scripts/check_env.py --target libero --test-rollback --openpi-port 8000
```
Answer n if LIBERO asks for a demonstration dataset during first import. If EGL fails, use OSMesa for CPU smoke only, record renderer change and repeat parity. LIBERO revision f78abd68ee283de9f9be3c8f7e2a9ad60246e95c, MuJoCo 3.2.3, robosuite 1.4.1, Python 3.8. Historical requirements/freeze contain Numba 0.53.1 with NumPy 1.22.4, outside official Numba compatibility range. New install candidate uses Numba 0.56.4/llvmlite 0.39.1, retaining NumPy and simulator versions. This is a proposed resolver fix, not an identical environment. If pip check or golden replay fails, use the original archived environment; do not silently adjust more pins. See https://numba.readthedocs.io/en/stable/user/installing.html.

Check all six golden trajectories, then run two historical paired start canaries with matching seed protocol. Check JSON ok fields, not just exit code (check_env.py reports failures in JSON). Run new modules only after passing:
```bash
python scripts/run_libero.py --methods tve@2/3 tve@3/2 predictive@3 tve_predictive@2/3 tve_predictive@3/2 --suites libero_goal --tasks 2 --inits 0-1 --key 0 --seeded --out runs/new_module_smoke.csv --trace-dir runs/new_module_smoke_trace
```
Then use NEW_MODULE_FIRST.md; no default historical baseline rerun.

## 2. LIBERO / Fast-WAM

Reuse prior runner/conda environment and weights where possible; this is more reliable than recreating a different simulator. If a fresh installation is required:
```bash
cd "$REPO"
bash scripts/setup_env.sh fastwam
cd "$REPO/external/FastWAM"
uv venv --python 3.10 .venv
source .venv/bin/activate
uv pip install torch==2.7.1+cu128 torchvision==0.22.1+cu128 --extra-index-url https://download.pytorch.org/whl/cu128
uv pip install -e .
```
Use pinned README at 7faa71108368fbb3b6885649f112af607427a2d4. It requires official LIBERO setup and MuJoCo 3.3.2 for its published evaluation, distinct from our pi0.5 3.2.3 stack. Match the historical Fast-WAM manifest if different; do not combine LIBERO environments. Install its official LIBERO dependencies in this env and verify torch/CUDA, then apply the pinned MuJoCo version only if matching historical protocol. Set DIFFSYNTH_MODEL_BASE_PATH to local model cache. Download only released checkpoint and normalization statistics from yuanty/fastwam:
```bash
uv pip install huggingface_hub
hf download yuanty/fastwam libero_uncond_2cam224.pt libero_uncond_2cam224_dataset_stats.json --local-dir checkpoints/fastwam_release
```
If the installed CLI is named huggingface-cli, use the same download arguments. Follow pinned README for required Wan model assets and released inference; no ActionDiT training. Reference configs in legacy/fastwam_libero_ref. Do not launch upstream manager's default all-suite/8-GPU evaluation. Use historical single-task runner and 1–2 native canaries, match replan_steps=10 and actual historical H/N, inference steps, sigma shift, normalization, gripper and seed. The current new-module CLI is pi0.5-only. Attach Retimer and per-step response.observe to the existing Fast-WAM runner, then test same raw chunk cursor/window parity and real policy before batch. Do not pass Fast-WAM to run_libero.py as if it were an openpi server.

## 3. RoboCasa365 (second phase; preparation can overlap)

Official installation: https://robocasa.ai/docs/build/html/introduction/installation.html
Policy setup: https://robocasa.ai/docs/build/html/benchmarking/policy_learning_algorithms.html

Use RoboCasa 1.0.1, Python 3.11, independent simulator env. The horizon-update commit f970a0aac4675a7e97ed5771cade4ade7044b2af has package version 1.0.1, NumPy 2.2.5 / MuJoCo 3.3.1. Candidate matching robosuite revision 5ce6643f3092639d08f7b0f90ed1c6a84f50552c is the inspected current master revision, NOT yet simulator-validated against the May release. If the original environment or official compatible lock is available, prefer that instead. Freeze both commits after native smoke.

```bash
cd "$REPO"
export ROBOCASA_REF=f970a0aac4675a7e97ed5771cade4ade7044b2af
export ROBOSUITE_REF=5ce6643f3092639d08f7b0f90ed1c6a84f50552c
bash scripts/setup_env.sh robocasa-source
source "${SPEEDVLA_ENVS:-$REPO/.venvs}/robocasa-sim/bin/activate"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
python -m robocasa.scripts.setup_macros
python -m robocasa.scripts.download_kitchen_assets
```
Assets approximately 10 GB; do not download training trajectories. The separate policy forks below are already cloned by the setup script. Run pip check; never install old LIBERO requirements into RoboCasa. Verify:
```bash
python -c "import robocasa, gymnasium as gym; e=gym.make('robocasa/OpenDrawer',split='pretrain',seed=7); o,i=e.reset(); print(e.action_space); print(sorted(o.keys())); e.close()"
```
Use the seven tasks in configs/representative_tasks.yaml, official pretrain scene split and Atomic-Seen tasks. Check official per-task horizon, task success entry, 12D action mapping and policy-specific native execution length. The old adapter is provisional: no accelerated evaluation until official native parity, action and controller validation.

### 3.1 RoboCasa pi0.5

Official leaderboard: https://github.com/robocasa-benchmark/leaderboard/blob/main/submissions_md/pi05_2026-04-02.md
Official fork revision ca4c6d710db75e276bc7c866a57bd7e4aee5b6e8; the verified config name is pi05_pretrain_human300 (not pi0_robocasa_pretrain_human300).
```bash
cd "$REPO/external/robocasa-openpi"
uv venv --python 3.11 .venv
source .venv/bin/activate
GIT_LFS_SKIP_SMUDGE=1 git submodule update --init --recursive
uv pip install -e . -e packages/openpi-client/
uv pip install huggingface_hub
hf download robocasa/robocasa365_checkpoints --include 'pi05_pretrain_human300/multitask_learning/75000/*' --local-dir "$REPO/external/rc-checkpoints"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
CUDA_VISIBLE_DEVICES=0 python scripts/serve_policy.py --port=8001 policy:checkpoint --policy.config=pi05_pretrain_human300 --policy.dir="$REPO/external/rc-checkpoints/pi05_pretrain_human300/multitask_learning/75000"
```
Use the official model-specific observation processing, not LIBERO's pi05_observation. Client in RoboCasa-sim env: install openpi-client from this fork (check dependencies), plus tyro. Official evaluator examples/robocasa/main.py at the pinned submission has a known args.task_soup vs declared task_set mismatch and multiplies get_task_horizon by 1.5. In RoboCasa 1.0.1 the horizon was already updated. Do not execute full official CLI unchanged. Before using it: make a reviewed local copy, replace selection with the seven explicit tasks / verify against TASK_SET_REGISTRY['atomic_seen'], use get_task_horizon exactly once on 1.0.1, and use native replan_steps=5. Record patch and version. Use a single OpenDrawer and ordinary transport canary; verify action chunk shape, convert_action and info['success']. The submitted pi0.5 leaderboard results used v1.0.0; not directly comparable to 1.0.1 without rerun. No private new module RoboCasa rollout available yet.

### 3.2 RoboCasa GR00T-N1.5

Official leaderboard: https://github.com/robocasa-benchmark/leaderboard/blob/main/submissions_md/gr00t_n1.5_2026_05_19.md
Official fork revision 9d7d7a9eb7ad30bd8ce30448d9ab53a918b45b10. Do not use NVIDIA main repo or base GR00T weights. In an independent policy env:
```bash
cd "$REPO/external/robocasa-groot"
uv venv --python 3.10 .venv
source .venv/bin/activate
uv pip install -e '.[base]'
uv pip install --no-build-isolation flash-attn==2.7.1.post4
uv pip install huggingface_hub
hf download robocasa/robocasa365_checkpoints --include 'gr00t_n1-5/multitask_learning/checkpoint-120000/*' --local-dir "$REPO/external/rc-checkpoints"
```
Flash attention build needs compatible CUDA toolkit, torch, compiler, ninja/packaging; follow upstream when necessary. Pinned GR00T base has TensorFlow 2.15 / tianshou 0.5.1 while RoboCasa 1.0.1 uses NumPy 2.2.5 / tianshou 0.4.10; do not force incompatible requirements together. The official run_eval.py imports both simulator and model even for server/client modes. A split server/client wrapper or verified official compatible lock is required if installation fails. Do not claim a fully resolved joint environment. Official runner defaults: embodiment new_embodiment, data_config panda_omron, denoising steps 4, n_action_steps 16; check checkpoint metadata. Use --server / --client flags only after resolving imports; --task_set atomic_seen --split pretrain are required by official parser even for server. Do not start full atomic_seen from the original script; implement explicit seven-task selection in reviewed client. Validate one native episode first, log actual chunk/action schema and success horizon. Both RoboCasa policies still need the new execution wrapper, calibration, and paired seed protocol.

## 4. Setup acceptance / handoff

For each environment record repository SHA, Python version, pip freeze, CUDA/driver, GPU, checkpoint revision/hash and simulator assets, task ID, seed, action shape, control Hz, native N/H, action bounds and horizon. Keep the environment isolated. Send pip check output and CPU test result; one or two native episodes and a new module smoke, not a full baseline sweep. If any install or native check fails, report exact error before launching a batch. No GPU/simulator installation or live checkpoint verification was performed in the ChatGPT runtime; these scripts must be executed on the target GPU server.

## CALVIN: optional extension, do not install for the current assignment

Use a separate environment following the official CALVIN setup (https://github.com/mees/calvin, including submodules) and RLinf CALVIN docs (https://rlinf.readthedocs.io/en/latest/rst_source/examples/embodied/calvin.html). Frozen SFT checkpoint: https://huggingface.co/RLinf/RLinf-Pi05-CALVIN-ABC-D-SFT. Follow the matching inference/evaluation instructions, not the training entry point. Pin installed revisions and validation-data identity; use scene D, official five-instruction sequence initial states and success oracle. Avoid downloading training data unless required by the evaluator. Current CALVIN wrapper is baseline-only: actual native parity, after-step M2 observation integration, action/scale calibration and protection tests remain blockers. See BENCHMARK_SCOPE.md for the proposed restricted chain scope; do not run the full 1000 by default. This is an installation reference, not a verified working CALVIN environment.
