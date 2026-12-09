# 指定版本的学习机制核查（物理消融之前）

## D

`research/D_LEARNED/policy.py:DirectMatrixPolicy`：896个cell_bias、39维输入的共享skip和24维Tanh网络、可学习finish阈值。初始cell_bias标准差0.75、skip为0、网络末层gain0.05。因此起点已经是有较广覆盖的偏置布局，但偏置是随机的，不是证明高质量的人工最优布局。decode_scores先完成覆盖，再按正分数顺序装入所有能放下的副本；RAM/SSD合法不意味着CPU/链路性能良好。直接矩阵解码没有另一个随机排列键；采样随机性主要来自Gaussian分数，评估使用均值。不能套用旧低维随机排序解码器的解释。

`edge_joint/paired_native.py:episode`仍以8周期真实终止调用原D更新；每回合8个D样本，discount .99。KEEP不删除这些样本。`paired_timing_updates.deployment_objective`的额外信用为

`A_pair = p_adopt × (mean U(REDEPLOY) − mean U(KEEP))`，`U(R)=R−max(0,−20−R)`，两窗口同状态真实物理分叉。损失为`−A_pair log pi_D(z|s)`，p和两臂收益在更新时视为固定测量。其归因是“候选被采用时的两窗边际收益”，不是把旧布局Reward无差别给候选；p=0时此项梯度为0，但原生8窗D损失继续。该式不包含布局持有到168期的完整后果，也不证明现实候选价值估计无偏（测量状态有选择、S变化、有限样本）。

另有不可忽略的直接参数改动：`research/D_LEARNED/credit.py:online_update`，在两个独立训练需求状态上，对全体分数与6个特征方向作±0.60物理扰动，按两窗口真实原Reward差做有界方向性更新，skip/finish直接写入（不是Adam.step）。GS32快照已包含该步骤。因此不能把GS32前后全部改善归给S或单纯策略梯度。

五种子前704可审计的后38次原生D更新/种子共190次，全部原梯度范数超过clip=1，中位229.4275、最大1654.875。前8次/种子不在updates.jsonl内，不伪造。另有35次方向更新，额外记录2,485物理窗口，不包含S干预等其他开销。clip频繁仅是尺度/方差信号，不能证明方向错误。没有每次更新前后检查点，无法给出230次原生更新各自的配对物理增益。

## S

本轮实际 `research/S_LEARNED/joint.py:OutcomeScheduler`，不是旧Dueling DDQN。学习预测同状态单次派发干预产生的整体延迟差，原阶段/资源特征仍供输入，但标签来自独立2秒cohort的物理分叉。每GS采4个cohort，每cohort3状态、5替代动作；history2048，batch64，AdamW lr .003，8次更新。target是报告镜像，没有TD自举。D/S阶段每GS更新，而T连续事实执行本身冻结DS；新版本在下个8窗T块生效。

`ranker.sampled_costs`的冷启动Gumbel扰动带`−log(1+resident_jobs)`，对应驻留数负载规避。temperature由已测group/192与updates/128的最小进度衰减。成熟S仍学习真实代价，不能把全部收益记作先验；移除先验只用于固定布局诊断。种子13的32检查点实际已执行256次S更新、374个干预状态、1,870个替代动作测量，不是32次网络训练。

**经验入口存在具体断点**：`paired_native.episode`把T阶段经验加入`sreplay`；但`adaptive_training.PeriodUpdates.advance`检测到`update_from_interventions`后完全走`self.s.history`更新分支，没有采样`sreplay`。`collect_window`又要求`period_updates is not None`，T的`exp088_run.step`未传入它，所以T实际轨迹不会填充OutcomeScheduler的干预history。T的阶段经验入旧库不等于被当前S学习。这是本精确版本的代码事实；不外推为所有历史联合方案都存在该问题。D/T两窗配对仍实际存在，S更新仍会影响后续D/T，不应把系统描述为完全独立。

## T、次序和版本

`scripts/exp088_run.py:observation`先生成本次D候选，然后构建相对旧布局的真实特征。`paired_runner.prepare_opening`在测量点保留刚测过的同一候选供实际选择。因此“此版本T在看不到候选前决策”被源码否定。

`paired_runner`每8窗先更新D/S，再生成真实下一候选，建立next_obs；旧block归属于旧版本，下一块再bind新版本。物理队列延续，版本不是清空物理系统的理由。不可把早期分支168窗冻结DS的结论直接移植过来。

`system_timing.SystemTimingNetwork.forward(factual=True)`对action_gap detach。事实TD主要学习公共value，不能单独改善两动作相对排序；排序来自真实配对gap损失以及`paired_layout_timing`等原有校准。paired_loss目标为两窗U差；部分布局gap还显式将切换费除以2。因此T虽在168窗连续环境训练，**动作对比的直接监督时间范围仍主要是两窗**。本轮不修改该结构。R2分别测2/8/16/32窗以检验短期收益符号是否能代表较长持有。

这里还需区分“源码支持”与“该检查点已生效”：704快照的paired_fit_history.seen=42，online状态没有paired_layout_scales；在线ridge校准需63个pair才首次安装。因此704实际采用原SystemTimingNetwork的9项物理差分和学得correction（含bounded_queue），不是后续ridge校准版本。`constrained_timing.py:107`确实以factual=True调用网络，detach不是未使用的辅助实现。

190次clip不能换算为“Adam有效学习率直接缩小229倍”；Adam的矩估计会改变全局缩放的作用。没有方向一致性实验前，不建议仅提高clip或改网络来宣称修复。

历史210个测量pair仅30个两窗U正收益。它们是训练选择的Gaussian提案、不同版本，不是总体无偏抽样；不能把30/210当作整个环境的动态价值占比。新冻结反事实使用预登记固定时点，另行报告样本范围。

原始系统Reward仍按时延和费用记账；上述risk utility只是已有训练分支的学习变换。所有新诊断保留原Raw Reward，不把risk损失或调整后的收益画成系统Reward。
