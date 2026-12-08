# 冷启动五种子训练平台原因审查

审查日期：2026-12-08（北京时间）。实验标识：`DST_COLD_PLATEAU_AUDIT`。

结论：在已保存的两条固定需求上，初期改善集中、后期收益很小是真实现象。但曲线形状本身不违反强化学习规律，也不能证明达到最优或普遍收敛。本轮存在具体的联合经验通路和动作信用局限：T 的真实阶段 Replay 没有被当前 S 的损失消费；T 大部分 TD 更新只训练共同状态价值；D/T 的直接动作信用主要限于两窗。应先验证这些限制的实际影响，继续堆积训练 GS 的依据不足。

本次只读复核原始 JSON/JSONL、40 份既有推理检查点及源码，新增物理 GS=0，优化器更新=0。没有改变算法、物理参数、训练入口、历史权重或正在进行的 EXP116 比较。新增内容仅为审查脚本、统计、诊断图和本报告。

**1. 身份与证据范围**

- 实际源码分支：`research/cold-start-scheduling`，提交 `2d86f127effbe9536f611ed1dc4d9065115ccd0e`。
- 训练入口：`research.DST_ZERO_FRONTIER.fleet --arm direct-matrix --scheduler cold-outcome-ranker`。不能把此分支的 D/S/T 自动解释为 EXP115 原 Gaussian 部署解码器与 Masked DDQN 调度器的原样保留版。
- 训练记录：[`runs/results/DST_cold_v2_4400/`](../../runs/results/DST_cold_v2_4400/)。五种子 `20261113`—`20261117`，共同完整恢复点 2,384 GS。统一核验该点以前的 11,920 个主训练窗口。停止时部分种子还有未封存尾段，本报告的更新主统计排除这些尾段。
- 冻结趋势：[`interim_evaluation/summary.json`](../../runs/results/DST_cold_v2_validation_4400/interim_evaluation/summary.json) 的 0—704 GS，以及 [`matched_previous_1712/summary.json`](../../runs/results/DST_cold_v2_validation_4400/matched_previous_1712/summary.json) 的当前版本 1,712 GS。每次 16 个连续物理窗，五种子，同一需求使用同一请求身份。这是已有独立评价记录复核，本轮没有重新运行评价。
- 正在运行的 EXP116 八场景比较使用 2,384 GS，但不能把不同需求上的横向比较拼接成上述时间序列。尚没有本次核验的相同两条 16 窗需求的 2,384 GS 完整时间点。
- 审查发布分支：`research/dst-cold-plateau-audit`。发布凭据记录在 [`publication.json`](../../runs/results/DST_COLD_PLATEAU_AUDIT/publication.json)；源码及输入 SHA256 见 [`manifest.json`](../../runs/results/DST_COLD_PLATEAU_AUDIT/manifest.json)。
- 既有训练和中期评价的远端恢复点经 `ls-remote` 确认是 [`46676aa`](https://github.com/makaka233/edge_full_joint/tree/46676aa13c1702d09ba8d23ab5a6f89f88ebd87c)，位于 `backup/cold-start-scheduling-4400-20261208`。本次不重复打包权重及大型原始产物。

**2. 平台是否只是绘图造成**

下表为各条轨迹先按请求加权计算惩罚 E2E、再对五种子等权平均。Reward 则沿用原窗口等权定义，两种权重口径不能混用。

| 固定需求/指标 | 0 GS | 32 GS | 704 GS | 1,712 GS |
|---|---:|---:|---:|---:|
| 20270923.test.101 惩罚 E2E/ms | 693.079 | 372.170 | 368.197 | 368.163 |
| 20270924.test.102 惩罚 E2E/ms | 472.861 | 259.326 | 254.970 | 254.317 |
| 20270923.test.101 原始 Reward | -6.943716 | -3.812299 | -3.759921 | -3.765874 |
| 20270924.test.102 原始 Reward | -4.813199 | -2.689343 | -2.621222 | -2.621583 |

到 704 GS 的总时延改善中，98.78% / 98.00% 已发生在前 32 GS。704→1,712 GS 只改善 0.034 / 0.653 ms，16 窗总费用却分别增加 0.105280 / 0.109259，因此 Reward 小幅回落。不能把该区间描述为“所有目标都在缓慢改善”。两条需求的请求身份摘要在所有种子和所比检查点中一致。

重新绘制的图没有滚动平滑：

- [完整检查点趋势](../../runs/results/DST_COLD_PLATEAU_AUDIT/frozen_checkpoint_trends.png)。
- [32 GS 之后的细节](../../runs/results/DST_COLD_PLATEAU_AUDIT/frozen_checkpoint_after32.png)。横轴明确从 32 开始；保留全部检查点和各种子。连线只连接实测点，不代表中间 GS 都有评价。

原训练图还混合不同负载和训练阶段。前 1—32 GS 每窗平均 621.625 个请求，33—64 GS 为 348；65—96 GS 是 T 影子阶段，随后交织 8 GS 真终止 D/S 回合与连续 T 窗口。D/S 回合有调度探索，T 轨迹的 S 通常为冻结贪心执行。20/40/120 GS 滚动平均仅改变呈现；120 GS 主均线的第一个点已经跨越初期阶段，不能用于判断前 32 GS 的变化发生在哪个模块。

**3. 初期为什么很快**

实际装配见 [`train.py`](../DST_ZERO_FRONTIER/train.py) 第 102—113 行。S 是 [`OutcomeScheduler`](../S_LEARNED/joint.py)，以可用 CPU、工作量/容量、链路时间、排队及后续副本距离等 14 个物理特征预测主机代价。它的标签来自同一状态下改变一次派发后产生的系统时延差，经组内中心化后用 Huber 损失回归；它没有使用 DDQN 的 Bellman 目标。

主 GS 不是全部学习信息量。每个 D/S GS 做 8 次 S 优化，另从当前已揭示的 24 秒请求流取 4 段 2 秒子流，最多测 12 个状态、每状态最多 5 个动作。32 主 GS 时五种子已经各做 256 次 S 更新，累计 374—379 组实测干预标签。D 在 32 GS 还完成了首次独立物理方向差分更新。辅助仿真不包含在主训练 GS 横轴内，不能将其解释为仅进行 32 次环境交互。

冷启动温度为 `0.5 × [1-min(groups/192, updates/128, 1)]`。读取的五份 32 GS 快照均已为零。此后确定性推理直接按学到的代价排序；原生训练 epsilon 仍存在，不能说所有探索都关闭。32 GS 时 T 的训练更新数仍为零，早期大幅提升不是 T 已学会长期联合优化的证据。

以上机制解释了为何早期容易获得大量基础调度收益。精确区分 D、S、启动抽样退出各自贡献，仍需要固定其他模块的检查点交换评价。本次没有用全系统曲线伪造模块因果结论。

**4. 最明确的联合经验通路缺口**

T 连续执行的阶段经验确实经 [`paired_native.py`](../../edge_joint/paired_native.py) 第 24—29 行进入 `learner.sreplay`。但 [`adaptive_training.py`](../../edge_joint/adaptive_training.py) 第 88—94 行检测到 `update_from_interventions` 后，从当前 S 的 `history` 读取干预标签，跳过 `sreplay.sample`。

实际 `history` 来自 D/S 独立回合的 `collect_window`。该调用要求 `period_updates` 存在（同文件第 518—520 行）；T 连续轨迹的 [`exp088_run.py`](../../scripts/exp088_run.py) 第 159—173 行没有传入它。因此不能用“真实 T 阶段已入 Replay”或 `admitted_real_stages` 计数证明当前 S 从那些样本学习。

同时，S 干预样本重新建立空队列，取 2 秒请求、0.55—1.30 秒间的焦点决策，并在 2+8 秒后结算。源码见 [`collect.py`](../S_LEARNED/collect.py)。它不是把 T 连续持有布局的在途任务和跨窗队列原封不动接入 S 标签。这里存在短子流状态分布与连续轨迹状态分布的差别。

**已证实的是数据通路未被该损失使用，尚未证明它单独造成平台。** T 仍能经 D 的辅助信用改变 D，进而间接改变 S 后续原生回合的布局；不能据此说 T 完全没有参与。

**5. T 更新很多，为何决策改善仍可能很慢**

[`system_timing.py`](../../edge_joint/system_timing.py) 第 90—94 行的结构是：

`Q_KEEP(s)=V(s)-g(s)/2`，`Q_REDEPLOY(s)=V(s)+g(s)/2`。

两动作比较时共同的 V 抵消。[`constrained_timing.py`](../../edge_joint/constrained_timing.py) 第 107 行的事实 TD 路径调用 `factual=True`，使 g 被 `detach`。因此普通事实 TD 梯度只更新 V，不直接改变 KEEP/REDEPLOY 排序。每 8 T 窗通常只有一份两窗物理配对监督动作差；见 [`paired_timing_updates.py`](../../edge_joint/paired_timing_updates.py) 第 129—143 行。

2,384 GS 时每种子累计 T 更新 2,220 次，但动作差主要对应 147 个新配对及 5 次滚动回归。频繁刷新 D/S 版本后，每批事实 Replay 只有 7—8 条当前版本的独立经验，有放回抽到 64 条，再做至多 16 次更新。这不是新增同等数量的信息。

另外存在具体表示切换：第 63 对、即 1,040 主 GS 首次进行滚动 ridge 拟合。安装 `paired_layout_scales` 后，动作差转入 [`paired_layout_timing.py`](../../edge_joint/paired_layout_timing.py)，使用 9 项布局压力/路径/副本差及两期费用。原 `q/(1+q)` 队列项不再进入此动作差。剩余时域在切换前后都未进入动作差。读取 1,712 GS 的五份真实快照，以各自 835 条保存的 Replay 观测做函数敏感性检验：仅改变积压输入或剩余时域时，动作差变化均严格为 0。704 GS 快照尚未切换，积压输入能改变动作差，剩余时域仍无影响。

该检验没有运行物理环境；扰动后的输入只是用于确认公式依赖，不是合法场景的性能评价。它证实表示限制，不能直接断言取消该限制就会改善 Reward。平台在 32 GS 后就已明显，所以 1,040 GS 切换也不是早期平台出现的唯一原因。

**6. D 的后期信用弱，参数仍在变化**

当前 D 使用 28×32 独立分数、Gaussian 采样及离散合法解码。每 8 个原生 D/S GS 更新，原生参数 `lr=.003, sigma=.5, gamma=.99`。额外两种信用为：

- T 侧配对：最大化 `采用概率 × (REDEPLOY两期效用均值 − KEEP两期效用均值) × logπ_D`，见 [`deployment_objective`](../../edge_joint/paired_timing_updates.py)。当前模式为 `risk`，单窗效用 `U=R-max(0,-20-R)`；所统计各自最后 50 个配对的严重项均为零，因此此处与原始 Reward 差相同。五种子的平均绝对差为 0.00372—0.00530；乘采用概率后仅为 0.00107—0.00288。它只测两期，不能自动代表持续持有 168 期的收益。scalar loss 的大小不能代替两路参数梯度的贡献比较。
- D 独立物理方向差分：每次两个训练状态、七个共同方向，用 `0.25*tanh(mean_delta_reward/0.35)` 更新共享斜率和停止阈值。见 [`credit.py`](../D_LEARNED/credit.py)。各完成 17 次。前 3 次分数变化 RMS 均值约 0.278—0.304，末 3 次约 0.056—0.062。当前局部差分变小会按公式缩小这一路步幅，不能据此证明所有布局均已最优。

1,712—2,384 GS 每种子 43 条原生更新的裁剪前梯度均值为 131—138，全部超过 clip=5，参数变化 L2 仍约 0.0326—0.0351/次。没有梯度消失或学习率降为零的证据。高维动作信用与持续裁剪是需检查的信噪比线索，不能直接取消裁剪；高斯采样分数经离散解码后，参数变化也不保证确定性矩阵质量同步改善。

缺失的关键证据是固定同一状态下原生/辅助梯度的方向一致性，以及它们对均值部署的影响。现有日志不能确定究竟是信用冲突、离散动作变化不足，还是已学到的布局附近确实收益很小。

**7. 已排除与尚不能下结论的解释**

| 检查项 | 本次观察 | 可作出的判断 |
|---|---|---|
| Reward 账本 | 11,920 窗符合 `R=-0.01*penalized_ms-holding-switching`，最大误差 1.55e-15 | 未发现这批汇总数的公式/单位错误；不等同于重新验证整个物理仿真 |
| 五种子快照 | 40 份 SHA256 匹配；读取前后文件摘要不变 | 本次检查点读取未污染模型 |
| 优化是否停止 | 2,384 GS 均 D151次原生+17次辅助、S9664、T2220 | 更新持续发生，次数不等于效果 |
| 动作是否完全塌缩 | 最后完整168窗仍有23—36次实际矩阵变化、65—95种候选 | 不能解释为全KEEP/全REDEPLOY或所有候选相同 |
| 时延轻降但Reward不升 | 704→1712费用上涨 | 符合原目标权衡，不应把时延曲线当完整Reward |
| 是否接近物理最优 | 没有针对本次两条请求流复核最优界和同约束可达点 | 无法判定，不能借用其他需求的历史下界 |
| 是否普遍收敛 | 只有两条既有16窗评价的时间序列 | 只能判断这些已测需求上的平台，不足以替代168窗和独立多需求结果 |

**8. 后续诊断次序，不在本轮实施算法修改**

1. 先固定评价条件做模块交换：同一 S、固定部署周期比较各检查点 D；同一 D/T 的实际部署序列比较 S；同一 D/S 比较 T。保留全部种子和失败，不依靠三者同时变化的系统均值归因。新增评价先登记物理 GS，等待当前正式比较释放计算资源。
2. 对 T 进一步分开审查“事实价值更新”和“动作差更新”，在相同保存观测上统计当前 g 的方向准确率、实际净收益及首个/最后一个更新的差别。不要把首步日志的拟合误差当成整批最终误差。
3. 对 D 比较原生梯度与配对辅助梯度的范数、夹角、裁剪后贡献以及确定性布局变化。对 S 检查真正送入 loss 的状态/队列来源，而不只检查 Replay 入库数。
4. 只有上述证据支持明确修改时，才登记单因素试验。当前不建议仅为让曲线更像预想的 RL 曲线而降低学习率、增加探索、加奖励、换价值网络或继续扩训。

深度 RL 不存在必须持续明显上升的统一学习曲线；评价应关注固定任务上的效果、方差与行为。方法学参考：[Henderson 等，Deep Reinforcement Learning That Matters](https://arxiv.org/abs/1709.06560)，[Agarwal 等，Deep RL at the Edge of the Statistical Precipice](https://proceedings.neurips.cc/paper_files/paper/2021/hash/f514cec81cb148559cf475e7426eed5e-Abstract.html)。这些文献不替代本项目的代码与账本证据。

**9. 复核入口与原始证据**

在项目根目录执行（仅读现有数据；只在本审查结果目录写派生文件）：

```powershell
& C:\tool\python\python.exe runs/results/DST_COLD_PLATEAU_AUDIT/analysis_data.py
& C:\tool\python\python.exe runs/results/DST_COLD_PLATEAU_AUDIT/audit_credit.py
& C:\tool\python\python.exe -m research.DST_COLD_PLATEAU_AUDIT.audit_checkpoints
```

- [逐窗公式、固定请求、阶段统计](../../runs/results/DST_COLD_PLATEAU_AUDIT/analysis_data.json)。
- [D/T实际配对、更新及排除尾段](../../runs/results/DST_COLD_PLATEAU_AUDIT/credit_audit.json)。
- [截至2384的更新与梯度统计](../../runs/results/DST_COLD_PLATEAU_AUDIT/learning_mechanism_statistics.json)。
- [检查点身份、冷启动温度、T输入依赖核验](../../runs/results/DST_COLD_PLATEAU_AUDIT/checkpoint_audit.json)。

结论等级：已证实固定需求平台、算法实际身份、账本一致性和上述数据/梯度通路限制；对平台的唯一或主导因果来源仍为部分验证。当前证据不支持正式宣布最优收敛，也不支持为了改变曲线外观自动开展新算法或扩训。
