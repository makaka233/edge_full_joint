# EXP125：S 已知信用状态与事件停留记账

本模块已实现于 `edge_joint/system_scheduler.py` 的独立 `DenseSystemSchedulingAgent` 路径。EXP124 的 `SystemSchedulingAgent`、输入维度、checkpoint格式和默认行为保持不变。没有修改物理引擎、请求截止、CPU分配、Reward或合法节点掩码。

## 已确认故障及修复

EXP124 的集中价值输入省略了已完成请求时延的累计值。在同一个已保存状态上，把某个已完成请求的历史 finish 增加0.01秒（仍然小于当前时间），旧1381维输入逐位不变，而后续待发布信用改变。这是**内存中的状态表示反例**，不是新增真实物理分叉。

新输入保留全部原1381维物理变量，并追加最近三个到达周期的12维已知信用信息，总计1417维。每个周期包含：存在标志、已到达请求数、到达窗口是否结束、已按期完成数、已完成时延和、仍在原评分期限内的活跃请求数、停留积分、已发布积分及罚值、距离到达窗口结束与deadline的时间、已结算标志、截尾请求数。计数和累计量使用log1p，不裁去严重积压。

训练时由事件记账器维护这些量，不扫描所有历史请求。读取旧快照时，`from_observed_simulator` 只重建 arrival≤now 和 finish≤now 的已发生事件；该接口不能把旧数据当成新训练经验重新发布。在线恢复必须加载保存的ledger。当前反例已修复，但有限统计量仍不是完整Markov状态的证明。

集成审查另发现旧输入最后一维使用累计学习GS。冻结评价时学习GS保持不变，导致该维在训练与评价中含义不同。EXP125将这一维改为真实物理时间now/4032；相同物理状态在global_gs=9或337时必须逐位相同。旧EXP124函数保持不变。

## 原目标与因果发布时间

令周期k的真实到达请求集合为C_k，窗口末端e_k=24(k+1)，原deadline d_k=e_k+8，最终实际请求数N_k，固定失败罚值P。原延迟评分为

\[
D_k=\frac{10}{N_k}\left[\sum_{i\in C_k}(\min(f_i,d_k)-a_i)+P\sum_{i\in C_k}\mathbf1(f_i>d_k)\right].
\]

未完成请求的f_i视为无穷；若N_k=0则D_k=0。deadline后完成不能改写此评分。令A_k(u)是原deadline内仍驻留系统的该周期请求数，则停留部分等于∫A_k(u)du。记账器在真实到达/完成/调度事件观察时累计该积分，不改变任何物理事件。

窗口结束以前N_k未知，不能提前除以未来真实请求数。记账器保存未归一化积分，不发布该周期延迟信用。窗口结束时N_k才合法可知，释放到此的累计积分。此后每个真实事件观察时释放新增加的停留积分。达到原deadline后加入一次固定失败罚值。同时间恰好完成的请求按期计分：只有处理完该时刻所有事件，或观察时间严格超过deadline，才冻结失败数。

在时刻b发布属于周期k的延迟增量ΔD或费用C，发布值为

\[
u_b=\gamma^{k-b/24}(-\Delta D),\qquad
u_b^{cost}=\gamma^{k-b/24}(-C_k).
\]

宏观持有与切换费用只调用一次 `publish_cost`。不再向新S发布EXP124宏观ρ，否则重复记入时延；该误用会明确报错。每次发布按其真实发生时刻归入此前真实S动作到下一次全局S动作的区间。对区间起点τ_j，r_j增加γ^((b−τ_j)/24)u_b，后继折扣Γ_j=γ^((τ_{j+1}−τ_j)/24)。没有S动作的前缀单独记账，不制造经验。因此在完整世界末端：

\[
\sum_j\gamma^{\tau_j/24}r_j+\text{无动作前缀}
=\sum_k\gamma^k(-D_k-C_k)
=\sum_k\gamma^k\rho_k.
\]

有限前缀保留未结算cohort、未发布积分与已知分母，不能把尚未发生的完成结果计为最终Reward。该重新发布时间保持逐轨迹折扣目标，但有限步bootstrap、价值近似、梯度裁剪及其他智能体同时更新仍会带来近似误差；没有声称策略梯度完全无偏。

## 训练与价值尺度

Actor保持原逐阶段MaskedActor及资源观察，3969参数。其后继仍是**下一次全局调度事件**，可以是另一请求，也可以跨越D/T部署边界。禁止使用P3动作监督。

集中critic改为1417→64→32→1的SiLU网络，共92865参数，移除旧Tanh特征的固定范围；输出使用内部均值/标准差还原为原Reward单位。每个新鲜真实训练批次更新累计目标统计，并对末层权重、偏置做输出保持变换：

\[
W'=(\sigma/\sigma')W,\qquad
b'=(\sigma b+\mu-\mu')/\sigma'.
\]

critic在标准化坐标使用MSE，Actor仍使用原单位行为基线和真实回报优势。为避免归一化坐标变化后沿用含义已改变的Adam末层动量，明确重置该末层的优化器动量；特征网络动量、Actor与物理状态不重置。该选择是工程近似，不应写作严格等价Adam轨迹。Actor和critic由互不重叠的优化器更新。

保存包括Actor、critic、归一化统计、两个优化器、未关闭经验、待更新批次、版本、发布序号、已登记请求身份、费用防重集合以及完整ledger。外部物理状态和RNG仍由主驱动保存。

## 接入接口

1. 新世界：`agent.begin_world(id); agent.attach_ledger(env.failure_penalty)`。
2. `Simulator.arrive`原函数执行后：对新建的真实Request调用`agent.ledger.register_arrival(request, sim.now)`。
3. `Simulator.finish_stage`原函数执行后：仅在本次真正完成最终阶段时调用`agent.ledger.complete(request, sim.now)`。
4. 每次ready之前或`set_context`后的`act`读取上下文时调用`advance_credit(now)`；新类自动执行后者。
5. `run_until`处理完该时刻事件后调用`advance_credit(now, after_events=True)`。
6. 每个普通窗口结束调用`publish_cost(holding+switch, k, now)`。不额外tail，不清空队列。
7. 每8GS仅请求更新；下一次真实ready关闭前一事件并执行新鲜批次更新。只有168GS真实终点完成原8秒tail后才`finish_world(now)`。
8. 每个宏观窗口使用`drain_credit_records()`写出原始发布记录，避免在内存和checkpoint里堆积重复大账本。

## 零GS证据与限制

运行：

```powershell
python -B -m pytest tests/test_exp125_scheduler.py tests/test_exp124_scheduler.py -q
python -B -m pytest tests/test_exp125_integration.py -q
python -B -m scripts.exp125_credit_replay
```

19项S新旧测试及3项集成测试通过，包括旧路径回归、完整168周期折扣守恒、未知N、跨周期停留、同时间deadline完成、晚完成不改评分、重复费用拒绝、跨请求真实事件后继、梯度更新后下一动作使用新版本、完整ledger/RNG恢复、价值输出保持和原快照已知成本反例。集成测试在不推进事件的情况下复制并恢复真实已保存的物理队列，以及新D/S/T模型、优化器、未关闭S事件、pending宏观经验、ledger和随机状态；另核验原事件方法先执行、信用观察随后执行以及冻结评价不产生学习更新。

对EXP124两条**已经完成**的C组168GS请求账本及调度时间进行按时间重放，新增物理GS为0、梯度更新为0：

| 原种子 | 请求数 | 原调度事件数 | 新非零延迟发布数 | 与原折扣Reward误差 |
|---|---:|---:|---:|---:|
|20320111|84578|243131|6129|7.39e-13|
|20320112|81014|151929|78921|1.38e-10|

逐cohort时延评分最大误差分别5.33e-15、7.39e-13；没有重计或漏计请求。证据：`runs/results/EXP125/credit_replay.json`、`zero_gs/S_state_alias.json`，均附真实输入身份。重放不是新策略运行，也不证明新S优于原S。

健康轨迹大量请求在到达窗口结束前已经完成，因此分母未知期间的反馈延迟仍不可消除；本改动没有伪造即时系统标签。尚需阶段B在可承载、多个合法节点的部署中检查真实策略排序和系统收益。现有证据仅支持已知状态遗漏已修复、合法事件信用更密且守恒、更新及恢复接口有效，**不支持宣布S学习成功**。
