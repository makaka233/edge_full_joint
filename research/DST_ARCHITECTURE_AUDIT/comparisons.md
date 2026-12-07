# 固定需求 A 的物理下界与历史对照

在正式训练的固定需求 A 上，4,400 GS 的五种子平均惩罚 E2E 为 **344.62 ms**。本次从冻结输入重建 A 的 64,344 个请求，得到分阶段架构的乐观物理下界 **320.523 ms**。两者相距 **24.10 ms**，约占当前均值 **7.0%**。继续调 D、S、T 最多能利用这部分差额。共享排队、不同请求竞争同一个节点、部署容量和费用都会进一步缩小可实现的改善。[正式训练交接](https://github.com/makaka233/edge_full_joint/blob/3d1506c32bea6a94741c916308de56f5756cdc8b/research/DST_FORMAL_5040/AI_RESEARCH_REVIEW.md)

## 下界怎样得到

先使用原连续事件引擎重放各接入节点的上行队列，记录每个请求从到达到上行完成的时间。无线驻留平均 **31.610 ms**，其中独占容量所需的上传时间为 **30.651 ms**。上传完成后，允许该请求在每一阶段独占整个节点 CPU 和所用的每条有向链路。原始服务链、工作量、逐跳载荷、原生固定路由和硬件速率保持一致。动态规划在每个合法阶段落点上计算整条后续链最快可以完成的时间，终点为末阶段 CPU 完成。逐请求加入真实无线驻留，再计算均值和分位数。[物理事件引擎](https://github.com/makaka233/edge_full_joint/blob/3b9a22c52f847086ee442e3d10ef5319e896af1c/edge_d/_engine/edge_rl/physics.py) · [原生单请求下界](https://github.com/makaka233/edge_full_joint/blob/3b9a22c52f847086ee442e3d10ef5319e896af1c/edge_joint/adaptive_physics.py) · [复算程序](physical_floor.py)

| A 上的结果 | 平均 E2E（ms） | 请求 P99（ms） |
| --- | ---: | ---: |
| 允许每阶段使用全部 32 个节点，同时独占有线与 CPU | 320.523 | 465.544 |
| 仅在历史 GA 实际部署的 368 个副本里选点，独占有线与 CPU | 327.383 | 469.048 |
| 历史 GA 布局、历史学习型 S 实际执行 | 357.061 | 535.633 |
| 正式 4,400 GS 五种子实际执行，种子等权 | 344.62 | 511.49 |

全节点下界进一步放宽了布局的 RAM/SSD 约束，因此适用于随时间变化的任意合法分阶段布局。**在固定 A、全部请求完成和既有物理语义下，即使完全消除有线与 CPU 竞争，平均低于 320 ms 也超出了该架构的能力。** 其他需求有各自的下界。历史 test.2 采用另一个请求流，曾实测 320.505 ms。GA 的固定布局只允许自己部署的副本，327.383 ms 的数值仅适用于该布局。它与实际执行相差 29.677 ms，同时包含共享排队和实际节点选择的影响。[历史 GA 矩阵](https://github.com/makaka233/edge_full_joint/blob/f5b7740140e73354e92c17606c485024316cd22d/runs/results/comparison_evaluation/static_placement/public/GA.seed20261113.json) · [EXP115](https://github.com/makaka233/edge_full_joint/blob/8a00af7285533d33826b3cba3da1b70122990601/research/EXP115/AI_RESEARCH_REVIEW.md)

## 哪些历史对照使用了同一需求

A 的 168 个逐窗外生指纹以换行连接后的 SHA256 为 `8ca8b8cfdbaa3d5a4f61e6f33c77057e8d5e1e1a68ad547ddc7c430fcba9ff98`，与 4,400 GS 交接一致。按旧比较器依序编码请求 ID、用户、绝对到达时刻、服务、接入节点再求 SHA256，得到 `b6eedb086df2c6357a149aa0421d402cda5af13a2631d32337f49f35392099f9`，与以下两种历史对照的种子 20261113 一致。后来的正式训练在所有五个初始化上使用同一条 A。[确定性调度分支原始比较](https://github.com/makaka233/edge_full_joint/blob/a2d5dbcc8535e2278bf8403bc6596b72dfe5a43d/runs/results/comparison_evaluation/eight_scenarios/public/summary.json) · [静态 GA 原始比较](https://github.com/makaka233/edge_full_joint/blob/f5b7740140e73354e92c17606c485024316cd22d/research/STATIC_PLACEMENT/AI_RESEARCH_REVIEW.md)

进一步比对两条历史分支和正式执行提交，节点/阶段资源表字节一致，SHA256 为 `072eeeb9b6d251ea4249ccfef7cff35fa87d603d61e9e7c185df754d468154d1`。拓扑、用户生命周期、底层路由与物理事件引擎也各自匹配同一个 Git 文件对象。[历史冻结资源](https://github.com/makaka233/edge_full_joint/blob/a2d5dbcc8535e2278bf8403bc6596b72dfe5a43d/configs/frozen/resources.json) · [正式冻结资源](https://github.com/makaka233/edge_full_joint/blob/3b9a22c52f847086ee442e3d10ef5319e896af1c/configs/frozen/EXP114/resource_tables.json)

| 相同 A，模型种子 20261113 | 平均 E2E（ms） | P99（ms） | 总费用 |
| --- | ---: | ---: | ---: |
| EXP115 三模块，最后检查点 | 374.566 | 600.792 | 13.478 |
| EXP115 相同 D/T，MECTF 估算最早完成节点 | 373.458 | 597.500 | 13.477 |
| 静态 GA 部署，EXP115 的 S | 357.061 | 535.633 | 10.620 |
| EXP115 完整服务聚合部署，周期 2h，最后检查点 | 372.340 | 587.289 | 19.862 |
| 本次正式联合训练，4,400 GS | 345.632 | 512.496 | 16.100 |

新方案在这个配对需求上的时延更低，其总费用高于历史 MECTF 和 GA。训练日程、模型和部署预算有差别，表内差值只能描述完整系统效果。旧比较的第二个种子 20261117 在另一条 test.0 上，MECTF 将 332.222 ms 降至 331.190 ms，GA 得到 352.998 ms 并降低费用。移植算法时，应对同一当前检查点交叉替换单个模块，分别记录全请求均值、P99、持有费用与切换费用。[确定性调度方法](https://github.com/makaka233/edge_full_joint/blob/f6ff0bd4fff97119f1a66a553ef2e2c899a8357b/comparison/deterministic_scheduling/README.md) · [GA 方法](https://github.com/makaka233/edge_full_joint/blob/f5b7740140e73354e92c17606c485024316cd22d/comparison/static_placement/README.md)

完整服务聚合还改变了阶段间的网络工作。在另一套五种子 5,000 GS 实验的原算量条件下，原载荷的分阶段/聚合均值为 370.9/338.1 ms，将阶段间载荷换成逐服务定义的紧凑载荷后为 325.4/338.1 ms。这个排序变化提示，比较服务组织时应固定工作负载和任务语义，再分析多阶段通信成本。[两种服务组织与载荷对照](https://github.com/makaka233/edge_full_joint/blob/f5b7740140e73354e92c17606c485024316cd22d/research/COMPARISON_EDGE_INFERENCE/AI_RESEARCH_REVIEW.md)

## 从源码复算

在仓库根目录运行以下命令即可重建 A 和两个物理下界。程序将校验两套请求流指纹，输出小型 JSON。

```powershell
python -m research.DST_ARCHITECTURE_AUDIT.physical_floor
```

如已有正式 A 的 `joint_compare_frozen` 完整复评，可传入其中一个种子的目录。程序读取该轮原始逐窗矩阵和截止结算，按每个到达批次所在窗与下一窗的布局并集放宽落点，逐窗以实测均值检查下界。零截尾条件保证所有请求都在当前窗末加 8 秒期限内完成，避免把跨窗请求限制在单一布局。原生训练交接的轻量逐窗表没有保留矩阵，此命令需要含 `settled_periods.jsonl.gz` 和 `flow_hashes.json` 的完整复评，或含 `periods.jsonl` 和 `flows.json` 的冻结评价。

```powershell
$eval = 'runs/results/DST_FORMAL_5040/resume_01/review_physical_A_4400/policy_01'
python -m research.DST_ARCHITECTURE_AUDIT.physical_floor --evaluation $eval
```
