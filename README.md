# 协同边缘计算 D/S/T 从零联合训练

本分支提供修订冷启动调度的 D/S/T 五种子正式训练入口。Windows 启动命令、零更新压力测试和复验方法见[冷启动训练说明](research/COLD_START/README.md)。早期 S 时延验证见[调度时延实验](research/S_LATENCY/README.md)。

原版联合训练的入口是 `scripts.train_formal_joint`。D 生成满足各节点 RAM、SSD 约束的 28×32 部署矩阵，S 为每个到达请求的当前服务阶段选择执行节点，T 决定保持或切换布局。五个种子各从随机初始化开始，使用本次训练得到的原始系统收益更新三个模块。

本轮远端对照从已经验证的五份 1,712 GS 策略开始，检验 S 恢复学习后的表现。研究设计和结果见[调度恢复学习对照](research/DST_5040/SCHEDULER_RESUME.md)。上一轮的[部署与时机改进](research/DST_5040/POLICY_IMPROVEMENT.md)、[冻结对照](research/DST_5040/CONTROL_RESULTS.md)和[原版联合训练记录](research/DST_5040/PAUSE_REVIEW.md)可用于比较。

## 本地从零训练五个种子，各 5,040 GS

在 Linux 或 WSL 中使用 Python 3.12 创建环境。仓库内含全部仿真输入，首次运行会用训练数据产生冷启动模型和费用尺度。

```sh
git clone --branch research/dst-improved-from-zero-5040 --single-branch https://github.com/makaka233/edge_full_joint.git edge-dst-5040
cd edge-dst-5040
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m scripts.prepare_joint_inputs
python -m pytest -q
python -m scripts.train_formal_joint --windows 5040 --jobs 2 --root runs/results/local_5040
```

命令训练 20261113 至 20261117 五个种子，默认并行两条。Windows PowerShell 可以用 `py -3.12 -m venv .venv` 创建环境，并以 `.venv\Scripts\python.exe` 代替后面各条命令中的 `python`。再次独立启动时使用新的输出目录。终端报告各个种子的日志位置，训练中可查看 `seed_20261113.log` 等文件。每个种子的最新模型在 `training/workers/paired/<seed>/last.pt`，选定窗口的完整检查点在 `snapshots/<seed>/`，各原始物理轨迹在 `training/episodes/` 和 `training/continuous/`。每轮自主评价使用同一条 A 需求。完整长训收尾时，`report/` 自动生成原始训练 Reward、时延图与逐窗 CSV，`evaluation/` 保存初始化、若干中间点及终点的独立需求评价。若要在训练后重新生成或补齐这些独立评价，运行 `python -m research.DST_5040.watch_formal_evaluations --run runs/results/local_5040 --parallel 2`。

查看长训结果时，先读 `outcomes.json` 核对每个种子的实际 GS、原生更新次数和物理配对次数，再读 `evaluation/checkpoint_means.csv` 比较各检查点在同一需求上的 Reward、平均时延、P99、费用和故障。表中列出达到该检查点的种子数和 ≤350 ms 的种子数。`evaluation/per_seed.csv` 给出逐种子数据，提前停止的策略按实际 GS 记录。

新 D 在每个连续部署轨迹的第 56 和 136 期另作一次有物理配对的输出层更新。新 T 仅使用本模型已结算的配对，收满 63 对后首次校准，此后每增加 21 对重新拟合。D/S 的原生八窗更新、T 的逐块梯度更新和连续严重积压的停止规则均保留。核对更新数、附加评价命令和原始曲线参见[本轮报告](research/DST_5040/SCHEDULER_RESUME.md)。

## 历史基线

`scripts.train_from_zero` 可复现先前冻结对照使用的原版学习日程。以下历史数据和命令以该入口为准。

## 训练日程

| 主训练进度 | 实际发生的决策和更新 |
| --- | --- |
| 0 至 64 GS | 8 个独立的八步 D/S 回合。D 每回合更新，S 在回合内更新，T 保持初始状态。 |
| 65 至 96 GS | 进入首条连续 168 期的 T 轨迹，前 32 期固定每两小时部署一次。D/S 权重冻结，T 从实测转移开始学习。 |
| 97 至 368 GS | 同一条 T 轨迹的后 136 期自主决策，与 17 个八步 D/S 回合交替进行。末次累计 D/S/T 更新 25 / 1,600 / 216 次。 |
| 369 至 704 GS | 恢复同种子 368 GS 的学习器、优化器、回放及随机状态。两个队列交互项自此使用 q/(1+q)。再运行 168 个时机窗口和 21 个八步 D/S 回合，累计更新 46 / 2,944 / 550 次。 |
| 705 至 5,040 GS | 在同一学习日程上再完成 12 个联合周期，最后训练至下一条 T 轨迹的第 152 期。到达 5,040 GS 后冻结策略，单独执行最后 16 个结算窗口。 |

q 是待处理请求数除以到达率得到的队列时间估计。这个变换只影响 T 输入中两个交互项，仿真中的真实排队和时延完整保留。每个种子的 704 个事实训练窗之外，训练还使用 168 个同状态两动作分叉的物理窗口。训练时的探索、分叉和冻结评价各自记录。收益报告使用原始系统 Reward。

## 复查同一需求上的学习收益

在同一条外生请求轨迹上比较随机初始化与两个末次模型。W 的需求种子是 20261216，场景编号是 9。下面以 Bash 为例，在项目根目录执行。

```sh
seed=20261116
base="runs/results/reproduction/$seed"
first="$base/gs368/workers/paired/$seed"
last="$base/gs704/workers/paired/$seed"
python -m scripts.joint_compare_frozen --system-initial "$seed" "$first/scales.json" --checkpoint "$first/last.pt" --checkpoint "$last/last.pt" --policy joint --demand-seed 20261216 --case-index 9 --periods 168 --output "runs/results/evaluation/W_$seed"
```

零更新对照使用同种子的训练校准尺度。评估器固定所有权重，核对逐窗外生请求身份，输出逐请求时延、逐窗决策和汇总指标。训练会分别记录原生八步回合和连续时机轨迹的原始 Reward。每次冻结评价使用新的输出目录。

| 已验证需求 | demand-seed | case-index | 368 → 704 GS 平均 Reward | 368 → 704 GS 请求加权平均时延 | 704 GS 时 ≤400 ms 的种子 |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 20261113 | 0 | −4.282 → −4.241 | 422.3 → 415.7 ms | 2/5 |
| B | 20261207 | 3 | −3.884 → −3.750 | 385.8 → 369.7 ms | 4/5 |
| Z | 20261214 | 8 | −3.705 → −3.659 | 364.4 → 359.3 ms | 5/5 |
| W | 20261216 | 9 | −4.817 → −4.730 | 496.7 → 488.1 ms | 0/5 |

历史五种子的 3,520 个主训练窗，以及 704 GS 末次在四条需求上的 20 次完整冻结评价，均通过登记的四项检查：原始 Reward ≤ −20 的窗口数、截止截尾数、丢弃数和终态积压均为零。各需求的时延取五个种子的请求加权均值再等权平均。每条需求的到达流固定，五个种子改变策略初始化。W 在模型锁定后首次开启，后续应把它作为已知需求。

逐窗记录还有两点对后续研究重要。主训练有两个窗口的请求平均时延超过 1 秒，最高约 1.559 秒；96 GS 接管点在 A 的五种子冻结评价中有一个严重窗。704 GS 提供了后续独立试验的基线。每种子 5,040 GS 的全程稳定性、其他需求和约 400 ms 的跨需求目标仍待验证。5,040 GS 长训的预算、同需求比较及已有低时延参照见[本轮协议](research/DST_5040/PROTOCOL.md)。

在历史 EXP115 test.2 的同一批 64,371 个请求上，704 GS 五种子均值为 375.621 ms，其中两个种子达到 350 ms 以内。历史 5,040 GS 的同种子结果为 320.505 ms。逐种子结果及固定调度器的部署对照见[历史低时延复核](research/DST_5040/LAYOUT_COMPARISON.md)。

五个种子的训练可以分别启动。全部结束后，以下命令读取各次运行的原始窗口，输出包含每个种子、每个训练窗的 CSV、固定需求 A 的检查点曲线及预算外物理结算记录。提前停止的种子保留其原始覆盖范围。第二条命令在五条登记需求上评价各自的实际末次模型。

```sh
python -m scripts.report_long_training --root runs/results/reproduction --output runs/results/analysis/long5040
python -m research.DST_5040.evaluate_endpoints --root runs/results/reproduction --output runs/results/evaluation/long5040
```

## 历史基线的源码与复现身份

算法实现取自本轮增量源码提交 `e3e6a7b14f0ffd1ea6a9d1063cf6f57bcdad81be`，对应的原仓库回退提交为 `b4ac87ed13d93cad188f622b4e4065525a93254f`。四份原始仿真输入以 JSON 配置随源码提供，安装脚本会核对其 SHA-256。学习算法、仿真、规范化和奖励计算均使用登记版本。分支新增内容包括离线输入准备、一键从零启动、依赖和运行说明，同时修正重复启动时的运行锁报错。

- `scripts/train_from_zero.py` 启动历史基线。`scripts/train_paired_joint.py` 执行底层训练。
- `edge_joint/paired_runner.py` 执行训练日程；`edge_joint/system_timing.py` 实现 T 的系统收益学习。
- `edge_joint/paired_native.py` 执行 D/S 原生回合；`edge_joint/paired_timing_updates.py` 更新时机策略。
- `scripts/joint_compare_frozen.py` 提供相同外生请求下的冻结评价；`tests/` 覆盖配对信用、后继状态、交接和时机学习。
