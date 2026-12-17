# Stage-1 Zero-Training Diagnostic Result Tables (Template for Return)

> **使用说明**：博士生跑完阶段 1 探针后，运行
> `python scripts/summarize_results.py --input-dir runs/<dir> --output-md runs/<dir>/SUMMARY.md --output-csv runs/<dir>/SUMMARY.csv`
> 即可自动生成下方指标，把 `SUMMARY.md`、`SUMMARY.csv`、`e4_coverage_*.json` 以及每组 5–10 条典型失败短视频打包回传即可。

---

## Table 0：RoboCasa Atomic-Seen 原速摸底筛选表（仅保留 Native SR ≥ 65% 的任务）

| Task Name | 交互类型（抓放/门/抽屉/旋钮/底盘） | Policy & Checkpoint | Episodes | Native $1\times$ SR (%) | Mean Steps ($1\times$) | 是否入选诊断集（≥65%） |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| `PickPlaceCounterToStove` | 搬运 / 放置 | | 20 | | | |
| `PickPlaceCounterToCabinet` | 狭窄放置 | | 20 | | | |
| `OpenDrawer` | 滑动约束 | | 20 | | | |
| `CloseFridge` | 铰链 | | 20 | | | |
| `SlideDishwasherRack` | 持续滑动接触 | | 20 | | | |
| `TurnOffStove` | 旋钮 | | 20 | | | |
| `PickPlaceSinkToCounter` | 普通搬运对照 | | 20 | | | |

---

## Table E0：同状态、同 Chunk 的原速 vs. 高速物理偏离审计

| Benchmark & Policy | 子集 / 物理扰动 | 倍率 $s$ | 覆盖 $U$ | 夹爪保护 | SR (%) | 实际提速 $A$ | 位置误差 P95 (mm) | 横向误差 $e_\perp$ P95 (mm) | 饱和步占比 (%) | 失败提前量 Lead Time (步) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| LIBERO / $\pi_{0.5}$ | Standard Pilot | $1\times$ | 5 | 无 | | 1.00 | | | | — |
| LIBERO / $\pi_{0.5}$ | Standard Pilot | $3\times$ | 9 | FW-11/PCR | | | | | | |
| LIBERO / $\pi_{0.5}$ | Standard Pilot | $4\times$ | 8 | FW-11/PCR | | | | | | |
| LIBERO / Fast-WAM | Standard Pilot | $1\times / 2\times / 3\times$ | 默认 | 有/无 | | | | | | |
| RoboCasa / GR00T | Screened Subset | $1\times / 2\times / 3\times$ | 默认 | 无 / FW-11 | | | | | | |

---

## Table E1：严格等时间动作重构 Oracle 对比（证明 `方案 C > 方案 B > 纯变速`）

> 关键约束：同一行组内所有方案在每个 Chunk 内执行**完全相同的物理步数 $K$**，并共享**固定初始锚点**的 $X^{\text{native}}$。

| Benchmark & Policy | 场景 & 倍率 | 方法（全部零训练） | SR (%) | $\Delta$SR vs. B0 (pp) | 共同成功步数（核验等时间） | 位置误差 P95 (mm) | 横向误差 $e_\perp$ P95 (mm) | 饱和率 (%) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| LIBERO / $\pi_{0.5}$ | Standard $3\times$ | `b0_cumulative` (纯压缩+窗口) | | 0.0 | | | | |
| LIBERO / $\pi_{0.5}$ | Standard $3\times$ | `e1a_se3` (仅 $SO(3)$ 精确合成) | | | | | | |
| LIBERO / $\pi_{0.5}$ | Standard $3\times$ | `e1_oracle_b_raw` (逐点补偿) | | | | | | |
| LIBERO / $\pi_{0.5}$ | Standard $3\times$ | `e1_oracle_b_gated` (饱和门控逐点补偿) | | | | | | |
| LIBERO / $\pi_{0.5}$ | Standard $3\times$ | `e1_oracle_c_joint` (**联合 $K$ 步块重构**) | | | | | | |
| RoboCasa / GR00T | Screened $3\times$ | 上述 5 组同配对 | | | | | | |

---

## Table E2：严格等总时间速度过渡曲线探针（验证加速度/Jerk 重塑收益）

| Benchmark & 场景 | 过渡方案 | SR (%) | 掉落/卡死次数 | 变速后 3 步内失败占比 (%) | 峰值加速度 ($m/s^2$) | 峰值 Jerk | 共同成功步数（核验等总时间） |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| LIBERO 酒瓶 ($\mu=0.5, 40\times$ 质量) | `step_time_matched` ($3\times$) | | | | | | |
| LIBERO 酒瓶 ($\mu=0.5, 40\times$ 质量) | `trapezoid_time_matched` ($3\times$) | | | | | | |
| LIBERO 酒瓶 ($\mu=0.5, 40\times$ 质量) | `scurve_time_matched` ($3\times$) | | | | | | |
| LIBERO 酒瓶 ($\mu=0.5, 40\times$ 质量) | `slow_ceiling_1p5x` (纯降速上界) | | | — | | | |
| RoboCasa 搬运/门/抽屉 | 同上 4 组 | | | | | | |

---

## Table E3：Chunk 跨度敏感性与同中间状态反事实重查分叉

### E3-A：同倍率下静态缩短 $U$ vs. 偏差触发动态截断

| Benchmark & Policy | 倍率 | 策略 | SR (%) | 平均步数 | 平均查询次数 | 块边界跳变量 |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| LIBERO / $\pi_{0.5}$ | $3\times$ | `static_u9` / `static_u6` / `static_u3` / `dyn_trunc` | | | | |
| RoboCasa / GR00T | $3\times$ | 同上 | | | | |

### E3-B：同中间状态配对分叉（Continue vs. Truncate & Requery）

| Benchmark & Policy | 触发分叉总数 $N_{\text{fork}}$ | Continue SR (%) | Requery SR (%) | $\Delta$SR (pp) | 额外步数 | 额外查询次数 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| LIBERO / $\pi_{0.5}$ | | | | | | |
| RoboCasa / GR00T | | | | | | |

---

## Table E4：干预动作空间覆盖度审计（决定阶段 2 是否需要局部激励采样）

| Benchmark & Task | 对比源（干预 vs. 普通日志） | P99 越界率 (%) | $k$-NN 超 P95 OOD 率 (%) | $k$-NN 中位距离比 | 对阶段 2 建模结论 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| LIBERO / $\pi_{0.5}$ | `e1_oracle_c_joint` vs. `b0_cumulative` | | | | |
| RoboCasa / GR00T | `e1_oracle_c_joint` vs. `b0_cumulative` | | | | |

---

## 阶段 1 → 阶段 2 客观拍板准则（收到数据后直接对照决策）

1. **看 E1**：若 `e1_oracle_c_joint` 显著高于 `b0_cumulative` 且高于 `e1_oracle_b`（例如 $\ge +5\text{ pp}$），立刻锁定**方案 C（联合 Chunk 重构）**并进入阶段 2 响应模型对比（解析 vs. 在线辨识 vs. MLP vs. GRU/TCN）；若 Oracle-B/C 均无明显收益，立即止损重审方向。
2. **看 E2**：若等总时间下 `scurve/trapezoid` 明显减少低摩擦/接触失败，则将**加速度与 Jerk 物理包络**正式纳入下游约束；若仅 `slow_ceiling` 有效，则转向交互段在线识别。
3. **看 E3**：若反事实分叉 $\Delta\text{SR} > 0$ 且额外耗时可控，正式纳入**失配触发 Chunk 截断重查**。
4. **看 E4**：若 P99 越界率或 $k$-NN OOD 率 $> 25\%$，阶段 2 训练响应模型时**必须加入局部随机激励数据采集**，不能仅靠普通 rollout 日志。
