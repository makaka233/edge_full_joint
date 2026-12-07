# 协同边缘计算 D/S/T 从零联合训练

本分支支持从零重建 704 GS 和 1,712 GS 基线，原联合训练入口也支持每种子 5,040 GS。D 决定 28 个服务阶段在 32 个节点上的部署，S 为每个请求的当前阶段选择执行节点，T 每个部署周期决定 KEEP 或 REDEPLOY。一个 GS 计一个实际仿真窗口。项目从随机种子创建学习器，T 的动作价值差含物理初值，另有九个从零开始学习的校正系数。

本次五种子长训已主动暂停。最后完整检查点均为 1,712 GS。固定需求 A 的五种子平均 E2E 从 704 GS 的 415.68 ms 降至 385.38 ms，平均 Reward 从 −4.241 升至 −3.933。实际停点、历史低时延复核和后续对照见[暂停研究记录](research/DST_5040/PAUSE_REVIEW.md)。

本分支提供基于暂停模型的冻结对照。部署实验拆开比较相同逐阶段副本数下的位置和保留既有位置后扩容的效果，时机实验在同状态下比较两种动作的不同持有期。对照命令、来源与实测结果见[冻结对照报告](research/DST_5040/CONTROL_RESULTS.md)。

本轮实际更新了部署 D 的输出层，并用训练中同状态的动作收益差校准时机 T。在暂停模型上复现这两项改动及自主策略对照，见[部署与时机策略改进](research/DST_5040/POLICY_IMPROVEMENT.md)。

## 从空目录运行

在项目根目录按以下步骤创建环境。

```sh
git clone --depth 1 --single-branch --branch research/dst-1712-policy-improvement https://github.com/makaka233/edge_full_joint.git
cd edge_full_joint
python -m venv .venv
```

Linux 或 WSL 用 `source .venv/bin/activate` 激活环境。Windows PowerShell 可直接用 `.\.venv\Scripts\python.exe` 替代下列命令中的 `python`。复现实验使用 Python 3.12 和 CPU 版 PyTorch。

```sh
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m scripts.prepare_joint_inputs
python -m pytest -q
python -m scripts.train_from_zero --seed 20261116 --windows 5040
```

省略 `--windows 5040` 可只复现原版 704 GS。训练命令会核对冻结输入，为该种子创建新的输出目录，自行产生预热和后续模型。登记的五个种子是 20261113 至 20261117；可以分别运行，每个进程使用独立的模型、优化器、回放和仿真计划。重复同一种子时用 `--root runs/results/reproduction_02` 创建另一份实验。模型和原始窗口账在本地的 `runs/` 下生成。研究入口用到了部分早期实验模块中的仿真和学习函数，相应源码随项目提供。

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

## 源码与复现身份

算法实现取自本轮增量源码提交 `e3e6a7b14f0ffd1ea6a9d1063cf6f57bcdad81be`，对应的原仓库回退提交为 `b4ac87ed13d93cad188f622b4e4065525a93254f`。四份原始仿真输入以 JSON 配置随源码提供，安装脚本会核对其 SHA-256。学习算法、仿真、规范化和奖励计算均使用登记版本。分支新增内容包括离线输入准备、一键从零启动、依赖和运行说明，同时修正重复启动时的运行锁报错。

- `scripts/train_from_zero.py` 为日常启动入口；`scripts/train_paired_joint.py` 执行训练。
- `edge_joint/paired_runner.py` 执行训练日程；`edge_joint/system_timing.py` 实现 T 的系统收益学习。
- `edge_joint/paired_native.py` 执行 D/S 原生回合；`edge_joint/paired_timing_updates.py` 更新时机策略。
- `scripts/joint_compare_frozen.py` 提供相同外生请求下的冻结评价；`tests/` 覆盖配对信用、后继状态、交接和时机学习。
