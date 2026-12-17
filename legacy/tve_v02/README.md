# TVE v0.2 · LIBERO 实验候选

## 运行语义
- 冻结策略输出 10×7 动作。原有 P1 游标在 20 Hz 下累计前六维增量，取右端点夹爪符号。初始张开段从首个动作块开始。
- 每次实际下发的夹爪符号切换，从下一步起以 1× 执行指定源行数。再次切换按新事件重启。配置名末尾是合爪行数、开爪行数。跨块保留窗口，模型不能缩短。7/11 是 LIBERO 候选标定配置，11/11 是对照，均非普适物理常数。
- 窗口外首次可执行步做一次决定，直到下次切换。默认动作模式使用指令符号、游标、当前已生成块的运动和夹爪摘要、最近最多八条实发动作。不读未来块、任务编号或传感器。张开和闭合是指令分类，不等同于真实接近和搬运。
- 固定臂支持 2、2.5、3、4 倍。学习臂以 3 倍为参照，候选 2、2.5 倍。每个新块的覆盖按当时倍率取 10、10、9、8 行，块内改变速率不改变已锁定的覆盖。可用 coverage 固定为 6、9、10 做查询敏感性对照。看 round.p1_events 和 step_records，旧 query_records 的名义重采样记录不能当成实际执行。
- 训练复用 v0.1 加权岭回归思路，正则系数 10。每个起点总权重为一。每个候选分别预测最终成功差、双方成功概率和双方成功时的额外秒数。失败不填时间标签。取 成功差 − cost × 双方成功概率 × 额外秒数 最大的正分候选，否则保留 3 倍。cost 单位为每秒成功概率，须在开发任务锁定。该设计是时间代价的软权衡，不保证整局硬截止时间或成功率。保护窗口才是硬约束。

## CPU 检查
在本目录用 Python 3.10+ 和 NumPy。离线回放数据来自上级 02_历史实验/PCR_B_results.zip 内的 trajectories.tgz，解压后指向含 results/fw11 的目录。

    python -m unittest discover -s code -p test_tve2.py -v
    python code/test_time_scaled_windows.py
    python code/replay_tve2.py ../../work/b

## LIBERO 服务器
沿用项目原有 LIBERO、MuJoCo、openpi_client 和已运行的 π0.5 策略服务器。包中没有环境、基础策略权重和正式 TVE 权重。以下为 Bash 单起点示例。先在服务器设置 PORT、CHECKPOINT_HASH、SERVER_FINGERPRINT、COMMIT、GPU，使用实际版本。换条件、任务、起点或种子必须更换输出路径。先跑小样本核实，未在服务器验收。

    unset PCR_MODEL PCR_OFFSET
    export ROUND_STATE_HASH=1 SPEEDVLA_POLICY_KEY_ID=0 PILOT_LATENCY_STEPS=0
    common=(--suite libero_spatial --task-id 0 --port "${PORT:?}" --checkpoint-hash "${CHECKPOINT_HASH:?}" --server-fingerprint "${SERVER_FINGERPRINT:?}" --git-commit "${COMMIT:?}" --gpu-id "${GPU:?}")
    mkdir -p runs
    for arm in ref3 open2 closed2 global2p5 global2; do
      TVE_CONFIG="configs/${arm}_7_11.json" python code/eval_round.py --condition tve2 --executor B --init-start 0 --init-end 0 "${common[@]}" --output "runs/${arm}_7_11_spatial0_init0_key0.jsonl" || break
    done

ref3 为两段 3 倍，open2 只将张开段降至 2 倍，closed2 只将闭合段降至 2 倍。global2p5 和 global2 为统一降速。Native 和 Uniform 仍用原有评测条件。完整双倍率网格可改 open_rate 与 closed_rate。每个配置使用独立文件，旧评测器会跳过已完成的 init。

## 采集和训练
每个起点、种子使用新的空路径。每次从原始初始状态重跑，按决策编号只干预一段，随后恢复基线。一次参考轨迹有 K 次决策就需要 1+2K 局。采集器核对干预前模拟状态、执行动作、查询输入及原始动作块哈希。首步没有前序状态哈希，依赖同起点与首个查询一致。任一配对失败则该组不生成完成清单。训练只读取含 pairs.jsonl 的完成组，训练前检查缺组并报告。

    python code/collect_tve2.py --root train/spatial0_init0_key0 --config configs/ref3_7_11.json --init 0 "${common[@]}"
    # 汇齐多个训练任务、起点、种子后再拟合。验证和测试任务放到 train 目录之外。
    python code/train_tve2.py train model.json

学习评测时在 model.json 同目录写一个配置，model 相对配置文件解析。下面 0.01 仅为格式示例，未经调参。

    {"open_window":11,"close_window":7,"model":"model.json","cost":0.01}

用 TVE_CONFIG 指向该文件运行相同评测器并更换输出。使用独立任务和新种子，固定规则与学习模型使用相同窗口。无保护消融可把两窗口设成 0，需注明是冻结权重消融还是独立重训。跨平台前核对动作单位、频率、符号和标定。训练数据不足时应报告缺口，不要加载 v0.1 权重或用示例数据估计性能。

## 三组输入消融
collect_tve2.py 默认启用 record_physical。基线和所有干预分支都在同一决策时刻保存动作向量 x 及具名 physical 字段。首次决策使用初始稳定过程结束后的观测，后续使用窗口结束后、当前控制步下发前的最新观测。切换前不提前读取状态。任何配对的决策前缀不一致都会拒收。旧数据缺乏物理字段时只能训练 action。普通固定倍率运行如需记录物理信号，在配置中增加 "record_physical": true。

| --mode | 学习模块输入 | 维度 |
|---|---|---|
| action | 原有动作与历史 | 23 |
| physical | 末端位置、四元数、位置跟踪误差及其模长、开度与开度差 | 13 |
| combined | 按上述顺序拼接 | 36 |

物理组的回归器不读取动作向量，事件触发和保护逻辑仍共用夹爪指令。位置用米，四元数为 xyzw。误差为上一控制目标位置减当前末端位置，取自 LIBERO 的 OSC goal_pos。开度为两侧指关节位置差，变化量为本步开度减上一步开度。没有模拟物体状态、接触力或未来测量。此误差不等同于相对整段计划的横向偏差。真机需确认能同步获得同坐标系的上一位置目标、实际位姿和开度，不能从指令增量无条件替代实际目标。缺失时使用单独训练的动作模式。

在本目录执行以下命令。train 仅含训练任务，三个模式共用同一个目录。模型文件只能新建。

    for mode in action physical combined; do
      python code/train_tve2.py train "model_${mode}.json" --mode "$mode" || break
    done

核对三个模型的 paired_labels_sha256、source_hashes、train_tasks、training_windows 与 coverage 相同。评测时把上方配置的 model 分别换成对应文件名，执行器自动读取权重内的 mode。旧版无 mode 的模型按 action 处理。固定相同窗口、查询协议、测试任务、初始状态和种子，三个模式分别指定独立输出文件。先比较同 cost 的结果，再用相同的开发集搜索范围匹配实际速度。报告最终 SR、共同成功配对速度和配对数。模式、权重摘要记录在 round.p1_events[0]。物理输入的增益尚未验证。
