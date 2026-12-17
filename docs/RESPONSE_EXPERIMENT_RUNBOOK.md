# 博士生执行手册：Response-aware SpeedVLA（2026-12-17）

> **当前执行顺序已更新：[NEW_MODULE_FIRST.md](NEW_MODULE_FIRST.md)。** 旧 P1 大批量 FW-11 和 E0–E4 是备用诊断方案，不是默认必跑；已有基线审核后复用，先跑 TVE、预测模块及组合。以下旧分阶段说明保留供诊断和补齐使用。

**先读本页以及 [代表任务与新代码执行入口](REPRESENTATIVE_TASKS.md)。后者的冻结任务清单和 predictive CLI 优先于旧的全套件扩展描述。** 本分支是候选方法与执行计划，不是已证明的最终算法。原 FW-11、PCR、TVE、E0–E4 不改。依次完成 P0→P1→P2→P3→P4；每阶段交付并审核后再继续。不重训 VLA、不使用测试集调参、不把替身策略的成功率作为真实 VLA 证据。

## 1. 研究目标及模块边界

固定策略、控制器增益、限幅协议，研究动作进度加快但物理响应跟不上时，能否在相同时间预算内通过执行层补偿改善速度–成功率前沿。

- M1：FW-11/PCR，既有夹爪保护及 retiming，不训练。FW-11=11/11；PCR 默认=7/11。
- TVE：已有独立速度调度模块，默认关闭。只在主实验完成后检验是否额外有效，暂不训练。
- M2：在线响应辨识候选（response_model.py）。以真实执行动作和已经观测到的响应建立低阶模型；先验证可辨识性，不预先承诺学习网络。
- M3：约束动作重构候选（reconstruction.py）。先用最简单的逐步投影，比较普通 clipping / rate limit；仅在证据支持时增加多步 QP 或 preview。
- 固定 Lag Matching（LM）：由合作者私下交付原始实现、commit 和 golden trace。公开仓库不写其未发表公式、精确参数和成绩；禁止猜测实现。所有升级版必须与同一裸 LM 比。
- E0–E4：回滚 Oracle 只用于诊断，不是部署方法；不把 CEM oracle 称作 QP。

## 2. Policy / Benchmark 矩阵（按优先级）

| Priority | Benchmark | Frozen policy | 运行前要求 |
|---|---|---|---|
| P0–P3 主线 | LIBERO-40（spatial/object/goal/10） | π0.5 官方 pi05_libero | 已有 run_libero.py；先真实权重 seeded canary |
| P4a | LIBERO-40 | Fast-WAM uncond，commit 7faa71108368fbb3b6885649f112af607427a2d4 | 已有 Python adapter，CLI 尚未支持；先接官方 runner |
| P4b | RoboCasa365 Atomic-Seen | GR00T-N1.5 官方对应任务微调权重 | prototype adapter；验证官方评测、动作 schema 与 rollback |
| P4c | RoboCasa365 Atomic-Seen | π0.5 对应 RoboCasa 微调权重 | 不得用 LIBERO 权重代替 |
| 扩展 | CALVIN 官方 split | 兼容官方预训练相对动作策略 | wrapper 仅假环境通过；先 native parity |
| 可选 | BiGym | 已有 ACT/DP 权重 | 不安排新训练；仅 native 达标后做 |

模型及仓库见 configs/repos.yaml、legacy/fastwam_libero_ref。GR00T-N1.7 仅在核实官方任务微调权重后增加。每次记录模型 checkpoint ID/hash、代码 revision、H、N、control Hz、动作空间与控制器。未核实权重写 BLOCKED。

## 3. P0 环境与可重复性（先做）

```bash
git clone https://github.com/2275861195-max/IROS-SpeedVLA.git
cd IROS-SpeedVLA
git checkout response-experiments-20261217
git rev-parse HEAD
pip install -e ".[dev]"
python -m pytest
```

按 README 第3节建立隔离的 LIBERO Python3.8 与 openpi Python3.11 GPU 服务环境，使用 serve_pi05_seeded.py，勿用随机噪声不可控的服务器。核对：
```bash
python scripts/check_sim.py
python scripts/check_env.py --target libero --test-rollback --openpi-port 8000
python scripts/run_libero.py --methods native fw11@3 --suites libero_goal --tasks 2 --inits 0 --key 0 --seeded --out runs/canary/a.csv
python scripts/run_libero.py --methods native fw11@3 --suites libero_goal --tasks 2 --inits 0 --key 0 --seeded --out runs/canary/b.csv
```
两次比较 success、steps、rows、queries、flips，并在 debug 调用 run_episode(trace=...) 记录每个 chunk/state hash。check_sim 六局和回滚十二步必须通过；夹爪内部目标、控制器和步计数恢复要核对。真实 checkpoint 未通过不展开。P0 交付：manifest、测试输出、check_env、canary、hash、显存/推理延迟。

## 4. P1 真实 baseline 与失败机制

8 tasks × 10 inits × 6 methods = 480 局 pilot。任务 spatial [0,3]、object [0,5]、goal [2,6]、libero_10 [0,4]，init 0–9，key 0。方法 native、uniform@3、fw11@2、fw11@2.5、fw11@3、fw11@4。
```bash
mkdir -p runs
python scripts/plan_response_runs.py --phase pilot --out runs/pilot > runs/pilot.sh
bash runs/pilot.sh
python scripts/summarize_libero.py runs/pilot/*.csv
```
先单 task 两个 init，确认成功再展开。每 worker 独立输出，不能并发追加同一 CSV。

诊断 smoke：
```bash
python scripts/run_stage1.py --benchmark libero --policy pi05 --exp e0 --windows 11 11 --suite libero_goal --task-id 2 --init-start 0 --init-end 1 --output-dir runs/diag/e0_smoke
python scripts/run_stage1.py --benchmark libero --policy pi05 --exp e1 --speed 3 --windows 11 11 --suite libero_goal --task-id 2 --init-start 0 --init-end 1 --output-dir runs/diag/e1_smoke
```
E0 同锚点、同 chunk 对比原速与高速物理响应；E1 B0/SE3/Oracle-B/C 固定源跨度和物理步数；E2 只有在接触/加速度失配存在时追加等时间 step/trapezoid/scurve，低摩擦重物和 clearance stress 见 configs/stage1_libero.yaml；E3 只有在跨块漂移/重查问题真实存在时追加，当前 fork 没有 FW-11，需先修正才能回答 FW-11 条件下的收益；E4 评估干预动作的训练分布覆盖。E1–E3 修复后未全程验证，smoke 必须先通过。

P1 交付：所有起点 SR、native-success 条件 SR（另表）、paired RS、step/query、饱和率、位姿误差、夹爪开度、失败视频与分类。区分 native 也失败 / 高速新增失败。先报告真实现象再决定是否启用 M2/M3。

## 5. P2 CPU 与模块接入

阅读 RESPONSE_MODULES.md。执行：
```bash
python -m pytest tests/modules/test_response_candidates.py -q
```
私下获取 LM 原始实现，逐步对齐 nominal/native/excess/previous/proposal/applied，检查跨 chunk、窗口、fractional tail、限幅、每局 reset、夹爪不变。关闭插件必须与旧 FW-11 逐位一致。没有私有实现及 golden reference 就暂停 LM 相关性能对比。

本分支保留单步 primitive，并新增二阶辨识/多步优化候选，已经接入 LIBERO 7D delta 的可选 predictive1@3 和 predictive@3 CLI；尚未经过真实 rollout 验证。私有 LM 的嵌套接入尚未完成。接入位置：Retimer.step 的 float64 累加差分之后、float32 转换之前；adapter 每步读取 pre/post proprioception 与真实 applied command，M2 在 env.step 后更新；M3 不改 source cursor、chunk coverage、gripper。绝对动作/旋转/多通道未经标定先不启用。记录 nominal/proposal/applied、模型状态、置信度、fallback 与耗时。P2 交付：旧测试、LM golden parity、合成测试、真实动作离线 replay、单位校准、held-out 单步预测误差及约束测试。

## 6. P3 主对比（接入验收后）

| Cell | M1 | Fixed LM | M2 adaptive | M3 |
|---|---|---|---|---|
| B0 | FW-11 | no | no | no |
| B1 | FW-11 | yes | no | common clip |
| B2 | FW-11 | replaced by adaptive | yes | common clip |
| B3 | FW-11 | yes | no | bounded reconstruction |
| B4 | FW-11 | replaced by adaptive | yes | bounded reconstruction |
| C1 | FW-11 | yes | no | rate-limit only |
| C2 optional | FW-11 | same as selected baseline | matched | endpoint/trajectory QP |

TVE 全部关闭。3×主比较，2×/2.5×/4× 构建 Pareto。开发 init 0–9 key0；确认集 init 10–29 key1，按 configs/representative_tasks.yaml 的 10 tasks×20 held-out starts/method（先核对可用起点）；不根据 confirm 结果调参。若资源不足先 B0/B1/B2/B3/B4 3×；后续扩大到 10–49。B 系列私有 LM 嵌套方法仍为实验标签。已经接入的独立 predictive1/predictive 候选与 FW-11 比较，具体命令见 REPRESENTATIVE_TASKS.md。
 
预注册主比较 B4 vs B1，并报 B2/B3 vs B1、B4 vs B2/B3。按 task paired bootstrap CI/McNemar，报告 unconditional SR、相同 pair set 的 RS、所有方法共同成功交集速度、cost per success、实际 wall time（含推理和模块）、控制步/查询、回退/限幅率。比较等实际速度前沿而非名义倍率；匹配容差预先锁定。若 B1 已解释收益且升级无稳定独立贡献，不堆模块。只有速度调度才有效则另归 TVE；先固定 tve@2/3 与 tve@3/2 对比，再决定训练。不强制学习模型或 QP。

## 7. P4 泛化

Fast-WAM：官方 native 先验收，再通过 Python FastWamLocalPolicy 接口或新增 runner 对接；现有 run_stage1 CLI 仅接受 pi05/groot。核对原生 H/N、动作单位、频率、gripper sign，不套 π0.5 参数。直接使用冻结的 10-task 代表子集，先 dev 再 held-out，不默认全跑 40。

RoboCasa：configs/representative_tasks.yaml 中固定的七个官方 Atomic-Seen ID；每 policy 原速筛选 20 starts/task，沿用 SR≥65%，完整记录未入选任务；测试使用独立 starts。优先两 policy 共通过任务，另报各自集合。先：
```bash
python scripts/check_env.py --target robocasa --test-rollback --groot-port 5555
python scripts/run_stage1.py --benchmark robocasa --policy groot --port 5555 --exp screen --task-name OpenDrawer --init-start 0 --init-end 1 --output-dir runs/robocasa/smoke
```
仅 smoke 模板，需确认官方 split、seed、终止条件与 rollback。12D arm/grip/base/torso/mode 必须显式区分，现有 Retimer 默认把除 gripper 外均视作 arm，不得直接复用到全部维度。只作用于校准后的连续 arm 通道，base/torso/mode 保持官方语义。标定 FW 窗口，不照搬 11 行。Native/Uniform/calibrated FW/LM/胜出升级版，2×/3×；30 independent test starts/task，默认不扩大到整个 split。CALVIN/BiGym 等核心组合完成或明确阻碍再做。

## 8. 交付与并行

每阶段 manifest.json（git SHA、checkpoint hash、环境/GPU、seed、任务起点、方法/config hash、H/N/Hz、动作单位、窗口和限幅）、原始 CSV/JSONL、失败视频、统计表、完成/冲突/缺失数。trace：query、step、u0/u1、nominal/proposal/applied、gripper command/opening、pre/post pose、model residual/confidence、saturation/fallback、timing。每卡先单 worker，实测显存/吞吐再扩；独立 shard 输出；按 benchmark/policy/checkpoint/task/init/key/method/config hash 去重，禁止混用不同版本续跑。大日志、未发表数据和私有 LM 实现私下传输，不提交公开仓库。
