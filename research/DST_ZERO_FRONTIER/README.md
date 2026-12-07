# 从随机初始化验证改进 D 的联合学习能力

本目录的主要研究问题是，让带节点位置学习的部署模块 D 与调度模块 S、重部署时机模块 T 一起从零开始时，联合策略能否在固定请求上改善。实际验证在第一个完整联合周期 368 GS 结束。五个种子共用正式项目的初始化方法，各种子独立训练。两臂按种子配对，0 GS 具备相同策略和资源先验。主结果与逐种子对照见 [RESULTS.md](RESULTS.md)，登记的判断条件见 [PROTOCOL.md](PROTOCOL.md)。

## 本地复验 368 GS

在本分支项目根目录使用项目已有的 Python 环境，或安装根目录的 `requirements.txt`。先用下列命令训练新 D 和原 D 两臂。每条命令默认包含种子 20261113 到 20261117，输出目录应为新的目录，`--jobs` 为同时运行的种子数。

```bash
python -m research.DST_ZERO_FRONTIER.fleet --arm location --windows 368 --root runs/zero368/train/location --jobs 2
python -m research.DST_ZERO_FRONTIER.fleet --arm native --windows 368 --root runs/zero368/train/native --jobs 2
python -m research.DST_ZERO_FRONTIER.evaluation_fleet --train runs/zero368/train --output runs/zero368/frozen --checkpoints 0 96 192 368 --workers 2
python -m research.DST_ZERO_FRONTIER.verify_training --train runs/zero368/train --last 368 --output runs/zero368/audit.json
python -m research.DST_ZERO_FRONTIER.report_learning --train runs/zero368/train --evaluations runs/zero368/frozen --checkpoints 0 96 192 368 --output runs/zero368/report
```

冻结评价器将同一 GS 的 `.pt` 和 `.head.pt` 配对并校验哈希。只用基础网络做推断会关闭位置学习，这也是同权重消融所用的控制。每条需求流独立运行 168 个物理窗口。输出包括训练中每个已结算窗口的原始指标、各检查点逐种子指标、配对差值、关头对照及图形。

## 已有的性能边界对照

在同一仿真器上运行可执行对照的记录与数学下界见 [FRONTIER.md](FRONTIER.md) 和 [BOUND.md](BOUND.md)。其中的策略独立于本次从零训练，评价器也不会把这些方案输入部署或调度网络。
