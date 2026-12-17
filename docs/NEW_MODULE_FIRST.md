# 博士生当前任务：先验证新模块，再做新 Benchmark（优先执行）

**更新：以 [EXPERIMENT_EXECUTION_PLAN.md](EXPERIMENT_EXECUTION_PLAN.md) 为最新批次、数量、倍率及环境的执行口径；本页旧命令仅供参考。此前 TVE 已有实验，按原始记录审核后复用；默认四个新增方法（含单步消融），四任务 pilot 共 160 局；CALVIN 代表序列仅为可选储备。不再默认重跑 TVE-only。**

本页原为任务指令，优先于旧 P0–P4 手册中的重复采集、TVE 默认关闭等安排。我们已有 LIBERO 上 π0.5 和 Fast-WAM 的 FW-11 实验资产；不默认再做 480 局旧 baseline，也不默认全跑 40 tasks。新代码没有真实策略效果证据，第一优先级是验证新模块本身。

## 0. 只做必要验收

环境安装统一入口：[ENVIRONMENT_SETUP.md](ENVIRONMENT_SETUP.md)，含隔离环境、权重、固定上游提交、preflight 和已知阻碍。
- 拉取 response-experiments-20261217 分支，记录 commit；按 README 配置真实 checkpoint。
- 运行 python -m pytest，尤其 tests/modules/test_predictive_response.py；组合测试必须通过。
- 复用原始逐局 CSV/JSONL、seed protocol、checkpoint hash、环境/控制器版本、native N/H、FW-11 窗口、实际限幅、任务起点和指标口径。历史数据私下取得，不提交公开仓库。
- 用 1–2 个相同历史起点检查 Native/FW-11 步数、查询次数及动作一致性。旧数据完整且协议匹配就直接复用；缺行或协议不同只补跑对应配对起点，不直接将历史总体 SR 与新子集 SR 相减。仅汇总数不足以做逐局配对。
- 如果原历史 seed key=0，下面的默认命令可用；否则按实际 seed 修改 --key 或 seed 实现，记录变更。不要因为复用数据而改变冻结 policy 或控制器。

## 1. 第一优先级：LIBERO 新模块验证
先四任务 pilot，再固定 10 个代表任务（configs/representative_tasks.yaml），先 π0.5，再复用原 Fast-WAM runner。开发 init 0–9；确认 init 10–29（与开发互斥，默认历史 key0；按已审核的共同历史起点预先冻结）。正式确认 200 starts/policy。只跑新增方法；历史 Native、Uniform、FW-11 按条件匹配复用。

| 方法 | 作用 |
|---|---|
| historical native / FW-11 at 2,2.5,3 | 复用，不是默认重跑 |
| tve@2/3 | FW-11 + TVE fixed open2/close3 |
| tve@3/2 | 反向分段速度对照 |
| predictive@3 | FW-11 + 在线二阶辨识 + 多步联合重构 |
| tve_predictive@2/3 | 完整组合：FW-11 + TVE + M2/M3 |
| tve_predictive@3/2 | 同上，反向分段速度 |
| private fixed LM | 强简单补偿对照，私有接入与 golden parity 后追加 |
| predictive1 / tve_predictive1 | 单步消融，需要时追加 |

TVE 当前没有学习权重，这一轮固定倍率版不需要训练。学习版是否训练由验证结果决定；不能把固定倍率规则称为已学习模型。3x 固定与 2/3 混合不可直接按名义倍率比较，应比较实际速度前沿。完整组合对同速度调度的 TVE 单独版是主要增量对比；对 predictive 单独版衡量 TVE 是否额外贡献；对历史 FW-11 衡量整体收益。若裸 LM 更好，要保留它作为主比较并继续做严格升级对照，不强行选择复杂算法。

### π0.5 执行入口
先跑两个起点 smoke：
```bash
python -m pytest tests/modules/test_predictive_response.py -q
python scripts/run_libero.py --methods predictive1@3 predictive@3 tve_predictive@2/3 tve_predictive@3/2 --suites libero_goal --tasks 2 --inits 0-1 --seeded --key 0 --out runs/new_module_smoke.csv --trace-dir runs/new_module_smoke_trace
```
确认 trace 中保护步不改动作、TVE 速率和源跨度正确、预测实际启用而非持续 fallback、时间开销可接受，再生成：
```bash
mkdir -p runs
python scripts/plan_response_runs.py --phase module-dev --out runs/module_dev > runs/module_dev.sh
bash runs/module_dev.sh
python scripts/plan_response_runs.py --phase module-confirm --out runs/module_confirm > runs/module_confirm.sh
# 审核开发结果并冻结参数之后才运行：
bash runs/module_confirm.sh
```
旧 module-dev 默认 400 局，当前先 module-pilot 160 局；正式确认用显式 --methods 选择 A2 三个公开方法（600 局）加私有 LM 200 局；没有旧 baseline 方法。若某些旧配对记录缺失，优先用 run_libero.py 只补对应 task/init/method；--include-controls 是明确授权整批补齐控制组的备选，不默认打开。不要用独立数据调 confirm 参数。可先以 2 个任务 smoke，再跑十任务；确认集 10–29 必须与开发集互斥，并匹配历史控制组。

### Fast-WAM
已有历史 FW-11 和 native 数据同样复用。使用原实验的 pinned runner/checkpoint、H/N、noise protocol 和 task/init。先用同一 2-task smoke 验证新的组合接口，接入确认后仅运行冻结完整算法与 LM 的两个速度条件，不重复开发或消融。当前 run_libero.py 是 π0.5 server 专用，不应冒充 Fast-WAM runner；已有 Fast-WAM runner 需由博士生或仓库维护者接入 Retimer / after-step observe。7D delta、位置单位、gripper sign、限幅全部校准后才能启用。若暂未接通，先交付 π0.5 结果和明确 blocker。

交付：按方法给出原始数据和匹配率、全部起点 SR、paired SR difference/CI、实际控制步速比、端到端时长、query 数、fallback/solver time、失败视频。先比较完全相同的 TVE 速度计划，避免把降低倍率的收益归因于 M2/M3。真实响应预测误差和多步消融仅对最有希望的候选追加，E0–E4 不作为全面重跑的前置条件。

## 2. 第二优先级：新 Benchmark RoboCasa365
LIBERO 新模块结果得到后再扩大；准备官方环境/权重可并行，但不盲目进行整批 GPU 评测。沿用 REPRESENTATIVE_TASKS.md 的七个预注册任务。GR00T-N1.5 与 π0.5 各自匹配的官方训练权重，先 native screening 20 starts/task；SR>=65% 进入主表，保留被排除任务结果。独立测试 30 starts/task。新环境没有历史基线时，Native/Uniform 先跑，再 calibrated FW/TVE/LM/完整算法两个速度条件；若 LIBERO 的候选被否定，则不强推它。先 2x/3x，按实际速度匹配比较。
 
RoboCasa 是不同 controller/action space，不能把 LIBERO 的 7D delta / 0.05m / 11 rows 直接复制。验证 12D schema、分离 arm 与 base/torso/mode、按物理夹爪响应校准窗口、确保其他通道保持官方协议。当前组合接口仅 LIBERO 7D；RoboCasa runner 与真实适配尚待实现/核实。先 OpenDrawer + 普通搬运任务做小样本 smoke，再进入七任务筛选与正式评测。

## 3. 最终比较
四组：π0.5-LIBERO、Fast-WAM-LIBERO、π0.5-RoboCasa365、GR00T-RoboCasa365。报告各组方法相对其自身 native/FW 的变化及速度–成功率前沿，不直接比较不同任务的绝对 SR。新模块必须在已有环境真实验证后才能主张跨环境泛化。若旧基线来源、私有 LM 或新环境适配不完整，写明阻碍，不生成虚假结果。CALVIN 与 BiGym 均为可选储备，不属于当前必跑任务。
