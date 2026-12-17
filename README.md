# IROS-SpeedVLA

**Execution-Level Acceleration Diagnostics & Response-Aware Action Chunk Reconstruction for Frozen VLAs**

面向冻结 Vision-Language-Action (VLA) 策略与冻结底层控制器的执行层加速诊断与动作块重构研究仓库（目标会议：IROS）。

---

## 研究边界与阶段 1 目标

* **Core Challenge**：动作推进与物理响应无法保证同步加速（*Action progression and physical response do not necessarily accelerate at the same rate*）。
* **硬约束**：底层 VLA 策略权重冻结、硬件与底层控制器增益不改动、不依赖部署不可获得的仿真特权信息。
* **当前阶段（Stage 1 — 零训练诊断）**：不预先锁死网络结构、代价权重或模块数量，优先通过严格时间匹配的零训练探针（`E0 → E1-Oracle [B vs. C] → E2 → E3 → E4`）验证：
  1. **E0**：相同初始状态与相同 Chunk 下，原速实际轨迹 $X^{\text{native}}$ 与高速实际轨迹 $X^{\text{fast}}$ 的物理偏离；
  2. **E1-Oracle（双轨迹、固定初始锚点）**：在严格相同执行步数下，对比纯压缩（`B0`）、$SO(3)$ 精确合成（`E1a`）、逐点闭环补偿（`Oracle-B`，含饱和/阻滞门控）与**联合 $K$ 步动作块重构（`Oracle-C`）**，验证超越纯变速/SuP 上界的新增收益；
  3. **E2**：在严格等总时间下，对比阶跃速度切换与梯形 / S-curve 平滑过渡曲线对物体交互失败（低摩擦搬运、接触冲击）的影响；
  4. **E3**：同中间状态反事实分叉，验证高速偏差后截断 Chunk 重查的净收益与时间成本；
  5. **E4**：胜出干预组合及干预动作相对普通 rollout 日志的覆盖度审计（指导阶段 2 是否需要局部激励采样与轻量响应模型选型）。

---

## 仓库目录结构

```text
IROS-SpeedVLA/
├── configs/
│   ├── repos.yaml                  # 全部上游 Benchmark & Policy 仓库与权重清单
│   ├── stage1_libero.yaml          # LIBERO (π0.5 + Fast-WAM) 阶段 1 诊断配置
│   └── stage1_robocasa.yaml        # RoboCasa (GR00T-N1.5/1.7 + π0.5) 摸底与诊断配置
├── docs/
│   ├── PHD_RUNBOOK.md              # 博士生 GPU 服务器分步操作手册
│   └── RESULT_TABLES_TEMPLATE.md   # 标准空白结果表与 Stage-1 -> Stage-2 拍板准则
├── external/                       # 上游仓库目录（通过 scripts/setup_repos.sh 拉取，不入 Git）
├── legacy/
│   ├── tve_v02/                    # 原样保留的历史 TVE v0.2 & FW-11/PCR 基线代码
│   └── fastwam_libero_ref/         # Fast-WAM LIBERO 固定 commit 与评测配置参考
├── scripts/
│   ├── setup_repos.sh              # 一键克隆 LIBERO / openpi / FastWAM / RoboCasa / Isaac-GR00T
│   ├── check_env.py                # 环境、策略服务连通性与 MuJoCo 回滚确定性自检
│   ├── run_stage1.py               # 统一诊断入口（screen / e0 / e1 / e2 / e3）
│   ├── summarize_results.py        # JSONL 日志自动汇总为 CSV + Markdown 表格
│   └── run_all_stage1_examples.sh  # 批处理命令示例
├── src/speedvla_diag/
│   ├── geometry.py                 # SO(3) 精确合成、切向/横向误差分解、实测响应增益 eta_k
│   ├── schedules.py                # 严格等总时间过渡曲线（step / trapezoid / scurve）与压缩算子
│   ├── intent.py                   # Module 1 原型：固定锚点意图提取与分层物理保真管
│   ├── interventions.py            # E0 / E1-Oracle (B vs. C) / E2 / E3 分叉 / E4 覆盖度审计
│   ├── telemetry.py                # 标准化步级/局级日志、Lead Time 与失败短视频导出
│   └── adapters/                   # LIBERO / RoboCasa 环境适配 + openpi / Fast-WAM / GR00T 策略适配
└── tests/
    └── test_stage1_diagnostics.py  # CPU 单元测试（覆盖全部数学不变量与 E0-E4 端到端链路）
```

---

## 快速开始

```bash
# 1. 拉取上游 Benchmark & Policy 仓库到 external/
bash scripts/setup_repos.sh --all

# 2. 安装本诊断工具包并运行 CPU 自测
pip install -e ".[video]"
python -m unittest discover -s tests -v

# 3. 在 GPU 服务器上执行环境与 MuJoCo 回滚自检
python scripts/check_env.py --target all --test-rollback
```

详细运行流程、权重核验与回传表格模板请见：
- 操作手册：[`docs/PHD_RUNBOOK.md`](docs/PHD_RUNBOOK.md)
- 待填表格与决策准则：[`docs/RESULT_TABLES_TEMPLATE.md`](docs/RESULT_TABLES_TEMPLATE.md)
