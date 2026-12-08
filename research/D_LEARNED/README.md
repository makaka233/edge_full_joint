# Windows 本地训练与冻结对照

新实验组合为 `--arm direct-matrix --scheduler outcome-ranker`。D 为每个“阶段、节点”输出一个可学习的部署分数，S 使用已加入项目的实测时延调度算法，T 沿用已有时机策略。下面的训练命令从三个随机初始化的智能体开始。每个输出目录请使用新名称，以便保留既有实验。

28 个阶段和 32 个节点形成 896 个分数。D 先按分数安排每个阶段的首份副本，再按分数添加超过学习阈值、且能放入主机剩余 RAM 和 SSD 的副本。若贪心覆盖会导致后续阶段无处部署，程序只检查当下选择是否保留一个可行的完整覆盖。每个阶段最终保留多少份、分布在哪些主机，由所有分数和资源约束共同决定。原生策略梯度训练全部权重。额外的成对仿真只更新一个总体部署方向和六个共享观测方向，费用包含在原有系统回报中。

## 准备

在这份源码的项目根目录打开 PowerShell，使用已安装项目依赖的 Python 环境。

```powershell
python -m scripts.prepare_joint_inputs
python -m pytest -q
```

## 短训与正式长训

下面分别是每种子 176 GS 的短训和每种子 4,400 GS 的正式训练。两条命令分别从零开始。每次运行启动五个独立进程，各对应一个种子。五个进程共享服务器 CPU 与物理内存。短训可用来估算当前机器的磁盘占用和仿真速度。

```powershell
python -m research.DST_ZERO_FRONTIER.fleet --arm direct-matrix --scheduler outcome-ranker --windows 176 --seeds 20261113 20261114 20261115 20261116 20261117 --jobs 5 --root runs/results/D_direct_5seed_176
```

```powershell
python -m research.DST_ZERO_FRONTIER.fleet --arm direct-matrix --scheduler outcome-ranker --windows 4400 --seeds 20261113 20261114 20261115 20261116 20261117 --jobs 5 --root runs/results/D_direct_5seed_4400
```

训练沿用分阶段节奏。前 64 GS 更新 D、S，随后 32 个时机周期固定 D/S、收集 T 的时机经验，然后交替更新。D 的原生策略梯度按 896 个实际采样分数计算。额外的部署学习在独立训练需求上成对比较提高和降低分数之后的真实回报，方向和幅度由测量确定。GS 是训练时钟。每次额外比较的仿真成本记在 `auxiliary_physical_windows`。176 GS 正好在首条时机轨迹中途达到预算，程序会冻结参数完成轨迹结算。

## 在同一请求流上隔离 D 的作用

以下三条命令使用同一外部测试需求和同一最终 S。第一条观察最终 D、S、T 自主协作；第二和第三条固定每个周期都重新部署，对照最终 D 与该种子刚初始化的 D，使两者拥有相同的部署机会。每组冻结评价采用 16 个连续周期和正常尾窗。正式长训后，将 `$root` 和 `$gs` 换成对应的 4,400 GS 路径与数值。

```powershell
$root = "runs/results/D_direct_5seed_176"
$seed = 20261113
$gs = 176
$last = "$root/snapshots/$seed/$gs.pt"
$zero = "$root/snapshots/$seed/0.pt"
$dest = "$root/evaluation/$seed"
python -m research.D_LEARNED.evaluate --checkpoint "$last" --timing joint --seed 20270923 --index 101 --periods 16 --output "$dest/joint"
python -m research.D_LEARNED.evaluate --checkpoint "$last" --timing 2h --seed 20270923 --index 101 --periods 16 --output "$dest/final_D"
python -m research.D_LEARNED.evaluate --checkpoint "$last" --d-checkpoint "$zero" --timing 2h --seed 20270923 --index 101 --periods 16 --output "$dest/initial_D"
```

已有位置学习头是更强的 D 对照。可以用相同的预算和 S 算法从零训练原部署方案，再只加载它的 D 和配套的位置头，在上例同一最终 S 上比较。下面以单个种子为例；使用五种子时可沿用前面的种子列表及并行设置。

```powershell
python -m research.DST_ZERO_FRONTIER.fleet --arm location --scheduler outcome-ranker --windows 176 --seeds $seed --jobs 1 --root runs/results/D_location_control_176
$legacy = "runs/results/D_location_control_176/snapshots/$seed/$gs.pt"
python -m research.D_LEARNED.evaluate --checkpoint "$last" --d-checkpoint "$legacy" --timing 2h --seed 20270923 --index 101 --periods 16 --output "$dest/location_D"
```

各组 `flows.json` 提供请求身份校验值。`metrics.json`、`periods.jsonl` 和逐请求的 `requests.jsonl.gz` 可用于检查请求加权时延、P99、原始 Reward、持有费、切换费、未完成和积压情况。原始 Reward 同时受时延和资源费用影响。两种 D 可能使用不同数量的副本，对比时应一并读取资源费用。

五种子正式训练完成后，可用以下命令批量评价。它对每个种子使用相同的两条独立需求流，每条 16 个连续周期，并读取已保存的初始、中间与最终快照。若同时完成了旧 D 的五种子训练，可追加 `--legacy runs/results/D_location_5seed_4400`，并把路径换成实际输出目录。程序会记录能够按相同 GS 核对的旧 D 检查点。

```powershell
python -m research.D_LEARNED.evaluate_study --study runs/results/D_direct_5seed_4400 --endpoint 4400 --seeds 20261113 20261114 20261115 20261116 20261117 --jobs 2 --output runs/results/D_direct_5seed_eval_4400
```

## 读取训练结果

- `<root>/seed_<种子>.log` 为运行日志。`<root>/outcomes.json` 在全部种子达到指定 GS 后写入。
- `<root>/training/workers/paired/<种子>/` 保留 `progress.json`、`finished.json`、逐块 `updates.jsonl`。D 的实测修改记录保存在 `online_deployment.jsonl`，每个正负分支的真实结算保存在 `direct_deployment_pairs.jsonl`。
- `<root>/snapshots/<种子>/<GS>.pt` 是冻结推理快照。配套的 `.json` 记录校验值与训练计数；旧位置头方案还需保留 `.head.pt`。direct-matrix 的全部部署权重位于主快照内。完整训练状态在 `training/workers/paired/<种子>/last.pt`，包含优化器和经验回放。训练入口的 `--continue-root` 支持完整联合周期边界。176 GS 的 `last.pt` 属于预算中止边界。上文 4,400 GS 命令会单独建档，从零开始。
- 只想核查 D 的决策空间时，以下只读命令在三个额外的训练场景读取部署矩阵，给出每个阶段的副本数量变化、价格类别变化和同类别内的位置变化。若只运行了新 D，可省略 `--legacy-run`。

```powershell
python -m research.D_LEARNED.audit_authority --run "$root" --legacy-run runs/results/D_location_control_176 --gs $gs --seeds $seed --output "$root/D_authority_$seed.json"
```

## 复验花了相同持有费时的位置选择

批量评价结束后，可以保持每个阶段在各 RAM/SSD 档位的副本数相同，单独更换这些副本在同档节点中的位置。下面使用 13 号种子的第一条留出流，示例路径假设已按上文执行五种子训练、批量评价。两臂的实际切换费用仍会计入 Reward。

```powershell
$run = "runs/results/D_direct_5seed_4400"
$evalRoot = "runs/results/D_direct_5seed_eval_4400"
$fixed = "$evalRoot/holdout/20261113/20270923.test.101/fixed4400"
python -m research.D_LEARNED.ablate_locations --reference "$fixed" --checkpoint "$run/snapshots/20261113/4400.pt" --initial "$run/snapshots/20261113/0.pt" --output "$evalRoot/dense_location_control_13"
```

该命令保留训练终点的数量和价格档位，改用该种子初始化时对具体节点的偏好。如果还做了同预算旧 D 对照，可将参考路径改为同一组内的 matchedLegacyD4400，并省略 --initial，这将检验新 D 在旧 D 的副本数与价格档位下如何选择位置。每个输出目录应为新路径。

本次 176 GS 从零实验、成本与失败记录见 [研究报告](RESEARCH_REVIEW.md)。
