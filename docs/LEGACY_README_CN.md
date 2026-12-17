> Historical reference only. Follow the root README for current experiments and environment setup.

# IROS-SpeedVLA：让冻结的 VLA 策略执行得更快

> **博士生交付要求：[DATA_DELIVERY.md](docs/DATA_DELIVERY.md)** — 先跑四任务 module pilot，再确认；逐局/逐步数据、结果表、指标口径、历史配对审核、验收及回传目录均在此定义。运行前填写 `configs/run_manifest.template.json`。
>
> **服务器环境安装：[ENVIRONMENT_SETUP.md](docs/ENVIRONMENT_SETUP.md)** — 先配置 LIBERO / π0.5，已有 Fast-WAM 环境优先复用；RoboCasa 单独安装。使用 `bash scripts/setup_env.sh core` 开始。
>
> **最新任务（优先执行）：[先验证新模块，再做新 Benchmark](docs/NEW_MODULE_FIRST.md)。** 复用既有 π0.5/Fast-WAM LIBERO FW-11 数据，不默认重复采集。组合命令 `tve_predictive@2/3` / `tve_predictive@3/2` 已接入固定 TVE + FW-11 + 预测重构，待真实验证。
>
> **Response-aware development branch:** 博士生先读 [实验总手册](docs/RESPONSE_EXPERIMENT_RUNBOOK.md)（P0–P4、policy/benchmark、命令、验收与交付）和 [M2/M3 候选模块](docs/RESPONSE_MODULES.md)。新增 [预测算法设计](docs/PREDICTIVE_ALGORITHM.md) 和 [代表任务清单](docs/REPRESENTATIVE_TASKS.md)。LIBERO 可选 predictive1@3 / predictive@3 已接入，待真实权重验证；原 FW-11/TVE 默认行为保持不变。未发表的私有 baseline 不在本公开分支。

策略看一次图，输出一串动作（动作块）。我们不重新训练策略，不改底层控制器，只改这串动作**按多快的节奏执行**。

仓库有两部分：

- **`src/pcr/`，执行模块。** FW-11 夹爪窗口和 TVE 分段定速，装上就能用。第 1–6 节。
- **`src/speedvla_diag/`，阶段 1 诊断。** 不训练任何网络的对照实验，用来找还有哪里能改进。第 7 节。

## 1. 两个模块

```
策略输出一个动作块（10 行）
        │
        ▼
模块 2  TVE：这一段走几倍？          每一段开头定一次，管到夹爪下一次切换
        │
        ▼
模块 1  FW-11：夹爪刚切换过吗？      是：接下来 11 行走原速；否：按上面的倍率走
        │
        ▼
几行合并成一步，发给控制器
```

| | 模块 1：FW-11 夹爪窗口 | 模块 2：TVE 分段定速 |
|---|---|---|
| 管哪一段 | 夹爪刚切换之后 | 两次切换之间，手臂在移动的时候 |
| 为什么要管 | 手指合上、张开需要固定的时间，指令发得再快也没用 | 设想是：有的移动加速后容易出错，有的不会 |
| 怎么做 | 夹爪每次真正切换后，接下来 11 行走原速，然后恢复倍率 | 每一段开头选一次：2、2.5 或 3 倍 |
| 要训练吗 | 不用 | 固定规则不用；学习版要 |
| 状态 | **主方法。** 和我们实验用的执行器逐位一致 | **能跑，但效果没测过，也没有权重。** 默认不开 |
| 代码 | `src/pcr/retimer.py` | `src/pcr/tve.py` |

两个模块互不干扰：TVE 只改窗口外的倍率，不会缩短窗口，也不改夹爪指令。

在命令里用名字选方法：

| 写法 | 意思 |
|---|---|
| `native` | 原速，所有比较的基准 |
| `uniform@3` | 全程 3 倍，对照 |
| `fw11@3` | 模块 1，窗口外 3 倍 |
| `pcr@3` | 同上，但窗口可以自己给；默认合爪后 7 行、张爪后 11 行 |
| `tve@2/3` | 模块 1 + 模块 2 的固定规则：夹爪张开时 2 倍，合上时 3 倍 |
| `tve@模型.json:0.01` | 模块 1 + 模块 2 的学习版（还没有权重，见第 5 节） |

注意 FW-11 是切换后两种情况都 11 行；7/11 是 `pcr`，不是 FW-11。

## 2. 先确认代码没问题（任何电脑，一分钟）

```bash
git clone https://github.com/2275861195-max/IROS-SpeedVLA.git && cd IROS-SpeedVLA
pip install -e ".[dev]" && python -m pytest
```

应看到全部通过。测试会把录下的真实动作块重放一遍，要求每个动作和原来的程序逐位相同。只依赖 NumPy 和 PyYAML，不需要 GPU 和仿真器。

## 3. 装环境

LIBERO 仿真和策略服务端的依赖互相冲突，要装成两个环境，通过网络端口通信。

### 3.1 LIBERO 客户端（Python 3.8）

在仓库旁边的空目录里运行，需要先装 [uv](https://docs.astral.sh/uv/)：

```bash
export REPO=/你的路径/IROS-SpeedVLA
uv venv --python 3.8 libero-env && source libero-env/bin/activate
uv pip install -r $REPO/envs/libero_client_requirements.txt

git init -q LIBERO
git -C LIBERO fetch --depth 1 https://github.com/Lifelong-Robot-Learning/LIBERO.git f78abd68ee283de9f9be3c8f7e2a9ad60246e95c
git -C LIBERO checkout -q FETCH_HEAD

git clone --filter=blob:none --no-checkout https://github.com/Physical-Intelligence/openpi.git
git -C openpi checkout 15a9616a00943ada6c20a0f158e3adb39df2ccac -- packages/openpi-client
uv pip install --no-deps ./openpi/packages/openpi-client
uv pip install --no-deps -e $REPO
```

每次开新终端都要设置：

```bash
source libero-env/bin/activate
export PYTHONPATH=$PWD/LIBERO
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl     # 没有 EGL 时两个都改成 osmesa，并安装 libosmesa6
```

第一次导入 LIBERO 会问数据集放在哪里。不需要数据集，直接回答 n：

```bash
echo n | python -c "import libero.libero"
```

**检查仿真是否和我们的一致**（不需要策略和 GPU，几分钟）：

```bash
python $REPO/scripts/check_sim.py
```

6 局都应显示 `OK`，也就是在和记录相同的那一步成功。如果显示 `DIFFERENT`，先核对 MuJoCo（3.2.3）和 robosuite（1.4.1）的版本，不要继续跑实验。

### 3.2 π0.5 策略服务端（需要 GPU，Python 3.11）

```bash
git clone https://github.com/Physical-Intelligence/openpi.git openpi-server && cd openpi-server
git checkout 15a9616a00943ada6c20a0f158e3adb39df2ccac
git submodule update --init --recursive
GIT_LFS_SKIP_SMUDGE=1 uv sync && GIT_LFS_SKIP_SMUDGE=1 uv pip install -e .

export XLA_FLAGS=--xla_gpu_deterministic_ops=true
uv run python $REPO/scripts/serve_pi05_seeded.py --port 8000
```

- 权重是 openpi 公开的 `pi05_libero`，第一次启动会自动下载。
- **请用这个启动脚本，不要用 openpi 自带的。** 它会固定每次查询的随机噪声，同一个起点上不同方法拿到的噪声相同，才能一局对一局地比较。
- 完整的依赖清单在 `envs/pi05_server_freeze.txt`，装不通时用来对照。
- 这个脚本还没有连着真实权重跑过。第一次用时，把同一局原速跑两遍，确认步数完全相同。

## 4. 跑实验

服务端开着，在 LIBERO 客户端环境里：

```bash
# 先试一局
python $REPO/scripts/run_libero.py --methods native fw11@3 tve@2/3 --suites libero_goal --tasks 0 --inits 0 --seeded --out results/try.csv

# 一个套件：10 个任务 × 20 个起点
python $REPO/scripts/run_libero.py --methods native uniform@3 fw11@2 fw11@2.5 fw11@3 \
       --suites libero_goal --tasks 0-9 --inits 0-19 --seeded --out results/goal.csv

# 汇总（可以一次给多个文件）
python $REPO/scripts/summarize_libero.py results/*.csv
```

- 中断后用同一条命令重跑，会跳过已完成的局。
- 想并行，就开多个进程跑不同套件，写到不同的文件。
- **每次都要带上 `native`。** 所有指标都和同一起点的原速比。

| 汇总里的列 | 意思 |
|---|---|
| `SR` | 成功率 |
| `dSR` | 比原速高或低多少个百分点，方括号是 95% 区间（按任务重抽） |
| `RS` | 实际加速：两边都成功的起点上，原速总步数 ÷ 该方法总步数 |
| `RS_task` | 先在每个任务里算 RS，再对任务取平均 |
| `extra rows` | 比原速多用了多少行动作。越大说明越可能开过头了 |

比较两个方法时看**实际加速（RS）相近时谁的成功率高**，不要按设定的倍率比。

## 5. TVE 怎么用，要不要训练

**现在先不训练。** 训练一个起点大约要跑 8 局（原样一局，再把每一段分别放慢各跑一局），而现有记录看不出收益会大。先跑两组不用训练的固定规则：

```bash
python $REPO/scripts/run_libero.py --methods native fw11@2 fw11@2.5 fw11@3 tve@2/3 tve@3/2 \
       --suites libero_goal --tasks 0-9 --inits 0-19 --seeded --out results/tve_goal.csv
```

- `tve@2/3` 和 `tve@3/2` 里只要有一个在同样的实际加速下明显好于 `fw11`，说明"放慢哪一段"有讲究，再采数据训练。
- 两个都赢不了，就不训练，TVE 不进主方法。

采集、训练和三道门槛写在 [docs/TVE.md](docs/TVE.md)。采集和训练的脚本已经写好，没有用真实策略跑过。

## 6. 接到新环境

任何环境都是这几行：

```python
from pcr import make_retimer

rt = make_retimer('fw11@2', native_rows=5, H_used=10, close_sign=1.0, initial_sign=-1.0)
while not done:
    if rt.needs_query():
        rt.new_chunk(policy(obs))          # (H, D) 动作块，最后一列是夹爪
    r = rt.step()
    obs, done = env.step(r.action)
    rt.executed(r.action[-1])              # 传真正发给夹爪的指令
```

| 参数 | 填什么 |
|---|---|
| `native_rows` | 原速时每次查询执行几行。π0.5 在 LIBERO 上是 5，Fast-WAM 是 10 |
| `H_used` | 加速时每个动作块用前几行 |
| `close_sign` | 夹爪合拢指令的正负号。LIBERO 是 +1，CALVIN 是 −1 |
| `initial_sign` | 第一步之前夹爪指令的正负号 |
| `windows` | `pcr` 和 `tve` 的窗口（合爪行数，张爪行数） |
| `action` | `delta`（增量，默认）或 `absolute`（绝对位姿，只支持模块 1） |

### CALVIN

用 `pcr.adapters.calvin.RetimedCalvinModel` 包住策略，就能直接交给官方评测。

- **不要直接照搬 11 行窗口。** 空夹爪合拢在 LIBERO 约 10 步（0.5 秒），在 CALVIN 约 3 步（0.1 秒）。把 4 行和 11 行都跑一下做对比。
- 官方环境把相对动作加到上一个目标上，没有截断，所以合并几行不会丢位移。如果你的策略封装把动作截到 [−1, 1]，请对所有方法（包括原速）都放开。
- 这个封装只用假环境测过，还没有在真实评测里跑过。

### 真机

1. 先单独开合一次夹爪，确认 `close_sign` 和 `initial_sign`。
2. 按 [docs/gripper_calibration.md](docs/gripper_calibration.md) 量夹爪到位要几步，取 90 分位填进 `windows`。夹爪越慢，窗口要越长，不要直接用 11 行。
3. 加速后每一步走的距离约为原来的 s 倍。先检查控制器的单步限幅、速度和加速度上限、工作空间与急停，再从低倍率开始。
4. 每一局都记录：成败、控制步数、实际用时、每次推理耗时、发出的动作、夹爪开度。

## 7. 阶段 1 诊断

`src/speedvla_diag/` 是一组不训练任何网络的对照实验（E0–E4），用仿真器的存档和回滚，比较同一状态、同样步数下不同的执行方式。

```bash
python scripts/check_env.py --target libero --test-rollback --openpi-port 8000     # 必须先通过
python scripts/run_stage1.py --benchmark libero --policy pi05 --exp e0 --windows 11 11 \
       --suite libero_goal --task-id 2 --init-start 0 --init-end 9 --output-dir runs/e0
```

- 每个实验回答什么问题、已知的限制：[docs/STAGE1_DIAGNOSTICS.md](docs/STAGE1_DIAGNOSTICS.md)
- 服务器上一步一步怎么跑：[docs/PHD_RUNBOOK.md](docs/PHD_RUNBOOK.md)
- 要回传的表格：[docs/RESULT_TABLES_TEMPLATE.md](docs/RESULT_TABLES_TEMPLATE.md)

## 8. 核对过什么，还没核对什么

| 内容 | 怎么核对的 |
|---|---|
| 模块 1 | 重放 80 局真实记录，8,743 步和当时发出的动作逐位相同；另有 20 局记录放在测试里 |
| 模块 2 | 和 `legacy/tve_v02` 的原代码比：固定规则、学习版、三种输入的动作和决策逐位相同；同一批数据训练出的系数相同 |
| 诊断的基线 | 2、3、4 倍时，`b0_cumulative` 发出的动作和 `fw11`、`pcr` 相同 |
| 运行和采集脚本 | 在真实 LIBERO 里用假的策略服务器走通 |
| 训练脚本 | 只用造出来的数据测过 |
| 诊断的存档和回滚 | 在真实 LIBERO 里回滚后重放 12 步，误差为 0；E0 走通 |

**还没核对：**

- 连着 π0.5 真实权重的整条流程，以及 TVE 有没有用。
- `check_sim.py` 的 6 局对照：代码搬进本仓库之前全部一致，搬过来之后还没有重跑。装好环境后请先跑一遍。
- E1、E2、E3 在真实 LIBERO 里的完整运行。
- CALVIN、真机、RoboCasa 的存档和回滚。

成绩表暂时不放在公开仓库里。

## 9. 容易踩的坑

- **步数上限：** LIBERO object 是 280，goal 是 300，很容易写反。已写死在 `src/pcr/adapters/libero.py`。
- **控制器限幅：** 所有方法（包括原速）都要把限幅放宽到 4 倍，脚本会自动做。不放宽时，3 倍有一半以上的步会被截断。
- **夹爪正负号：** 填反了不会报错，只是合爪和张爪的窗口悄悄对调。
- **窗口由真正执行的切换触发：** 动作块里很短的一次开合，如果被加速跳过，没有发给机器人，就不会开窗口。
- **存档和回滚：** 只恢复 MuJoCo 的状态不够，夹爪自己还记着手指的目标位置。漏掉它，回滚后手指会提前合上，加速的结果会虚高。

## 10. 目录

```
src/pcr/
  retimer.py            执行节奏的核心；模块 1 在这里
  tve.py                模块 2：选速度、输入、训练
  methods.py            方法名字到参数的对应
  calibration.py        从夹爪动作记录算窗口长度
  metrics.py            SR、dSR、RS 和区间
  adapters/             LIBERO 的评测循环和限幅；CALVIN 的封装
src/speedvla_diag/      阶段 1 诊断（E0–E4）
scripts/
  run_libero.py  summarize_libero.py  check_sim.py  serve_pi05_seeded.py      跑实验
  tve_collect.py  tve_train.py                                                TVE 采集和训练
  run_stage1.py  summarize_results.py  check_env.py  setup_repos.sh           阶段 1 诊断
envs/                   依赖版本
tests/                  modules/ 是两个模块的测试，golden/ 是录下的动作块
docs/                   说明文档
legacy/                 旧代码原样保留，不再改
```

## 11. 一起改这个仓库时

- 改 `src/pcr/` 之后，`tests/modules` 必须全部通过。里面的逐位对照保证旧实验的结果仍然有效。
- 加新模块时，做成一个开关，默认关闭；关闭时必须和 `fw11` 逐位相同。每个模块都要有"加和不加"的对照。
- `legacy/` 只读。要用里面的东西，搬到 `src/` 再改，并留一个和原代码对照的测试。
