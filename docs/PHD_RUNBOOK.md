# 博士生 GPU 服务器执行手册（Stage-1 Zero-Training Diagnostics）

> **当前任务：[先验证新模块](NEW_MODULE_FIRST.md)，历史基线审核后复用；不默认运行本页的全部旧诊断。**
>
> 新的执行实验以 [代表任务清单](REPRESENTATIVE_TASKS.md) 和 [P0–P4 总手册](RESPONSE_EXPERIMENT_RUNBOOK.md) 为准。RoboCasa 只筛选七个预注册任务，不默认全跑。

本手册面向 GPU 服务器端的阶段 1 **零训练诊断实验**（先不训练任何神经网络，也不固定最终算法模块）。所有脚本支持断点和独立目录输出。

---

## Step 1：拉取主仓库与上游 Benchmark / Policy

```bash
git clone https://github.com/2275861195-max/IROS-SpeedVLA.git
cd IROS-SpeedVLA

# 1. 拉取上游仓库到 external/（也可按需只跑 --libero 或 --robocasa）
bash scripts/setup_repos.sh --all

# 2. 安装本仓库（轻量，仅依赖 numpy/pyyaml）
pip install -e ".[video,dev]"

# 3. 本地 CPU 测试（约 1 分钟）
python -m pytest
```

LIBERO 客户端（Python 3.8）和 π0.5 服务端的完整安装步骤、版本号和仿真一致性检查见 [README 第 3 节](../README.md#3-装环境)。

上游各环境依赖建议保留在各自隔离的 conda/uv 环境中，只需在对应环境中执行 `pip install -e . --no-deps` 即可导入 `speedvla_diag`：
- **LIBERO + $\pi_{0.5}$**：`external/LIBERO` + `external/openpi`（官方权重 `gs://openpi-assets/checkpoints/pi05_libero` 或 `lerobot/pi05_libero_finetuned`）
- **LIBERO + Fast-WAM**：`external/FastWAM`（已固定 commit `7faa7110`）+ HF `yuanty/fastwam`（参考 `legacy/fastwam_libero_ref/sim_libero.yaml`）
- **RoboCasa + GR00T / $\pi_{0.5}$**：`external/robocasa` + `external/Isaac-GR00T` / `external/robocasa-openpi`
  - **权重核实提醒**：启动前请先确认 HuggingFace 上是否能直接下载官方 GR00T-N1.7 多任务 RoboCasa 微调权重；若仅公开了基座 `nvidia/GR00T-N1.7-3B`，可先用官方 `robocasa/robocasa365_checkpoints`（GR00T-N1.5 / $\pi_{0.5}$）或 `huangmz21/gr00t-n1.5-robocasa-atomic-seen-180k` 完成摸底。

---

## Step 2：运行环境与仿真器回滚自检（必跑！）

`E0 / E1-Oracle / E3` 依赖 MuJoCo 确定性状态保存与回滚（`save_state` / `restore_state`），**务必先过回滚校验再跑批量任务**：

```bash
# LIBERO 检查（假设 openpi 策略服务已运行在 127.0.0.1:8000）
python scripts/check_env.py --target libero --test-rollback --openpi-port 8000

# RoboCasa 检查（假设 GR00T 策略服务已运行在 127.0.0.1:5555）
python scripts/check_env.py --target robocasa --test-rollback --groot-port 5555
```

验收标准：输出 JSON 中 `libero_rollback_check` 的 `ok` 为 `true`（手的位置和手指开度的误差都小于 1e-6），且对应策略服务器 `reachable: true`。

- **π0.5 服务端请用 `scripts/serve_pi05_seeded.py` 启动**（README 第 3.2 节）。openpi 自带的服务端每次噪声不同，E1、E2、E3 的配对比较就不成立。
- RoboCasa 的存档和回滚还没有测过，已知的风险见 [STAGE1_DIAGNOSTICS.md](STAGE1_DIAGNOSTICS.md)。

---

## Step 3：分批运行阶段 1 诊断实验（建议先 LIBERO，再 RoboCasa）

完整命令示例见 [`scripts/run_all_stage1_examples.sh`](../scripts/run_all_stage1_examples.sh)。夹爪窗口默认是 7/11（`pcr`）；要和 FW-11 的结果比较，加 `--windows 11 11`。执行顺序如下：

1. **Batch 1 — LIBERO + $\pi_{0.5}$（零新环境成本，优先出数）**：
   - `E0`：8 个代表任务（见 `configs/stage1_libero.yaml`）× 10 inits，$1\times/2\times/3\times/4\times$，确认残余掉点与物理偏离；
   - `E1`：在 $3\times$（及 $4\times$）下配对跑 `b0_cumulative` vs. `e1a_se3` vs. `e1_oracle_b_raw` vs. `e1_oracle_b_gated` vs. `e1_oracle_c_joint`（自动同步输出 `e4_coverage_*.json`）；
   - `E2`：在低摩擦重酒瓶（`libero_goal` task 2，`--pad-friction 0.5 --mass-scale 40.0`）和 `col1.15` 上跑严格等总时间 `step` vs. `trapezoid` vs. `scurve` vs. `slow_ceiling_1p5x`；
   - `E3`：跑 `static_u3 / u6 / u9` + `dyn_trunc` + 同中间状态配对分叉 `e3_forks_*.jsonl`。
2. **Batch 2 — RoboCasa + GR00T / $\pi_{0.5}$（新问题发现主战场）**：
   - 先跑 `--exp screen` 对 七个预注册 Atomic-Seen 任务做 Native 摸底（20 episodes/任务），**只保留 SR ≥ 65% 的任务进入 E0/E1/E2/E3**；
   - 在入选任务上跑 E0（含无夹爪保护与 FW-11 对照）、E1-Oracle、E2 和 E3。
3. **FW-11 和 TVE 的整局评测**：用 `scripts/run_libero.py`，见 README 第 4、5 节。旧版原代码保留在 `legacy/tve_v02/`，只用来对照。

---

## Step 4：自动生成汇总表格并回传

```bash
python scripts/summarize_results.py \
  --input-dir runs/stage1_YYYYMMDD \
  --output-md runs/stage1_YYYYMMDD/SUMMARY.md \
  --output-csv runs/stage1_YYYYMMDD/SUMMARY.csv
```

回传清单（轻量，无需回传大权重）：
1. `SUMMARY.md` 与 `SUMMARY.csv`（对应 [`docs/RESULT_TABLES_TEMPLATE.md`](RESULT_TABLES_TEMPLATE.md)）；
2. `e4_coverage_*.json`；
3. 每个核心实验（E0 / E1 / E2）抽样 **5–10 条失败或对比短视频**（`runs/.../videos/*.mp4`），用于肉眼复核失败物理根因。
