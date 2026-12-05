# EXP125R2：具有剩余期限的因果基础预测与均衡经验权重

本设计只修改D/T价值预测和价值回归。D的完整合法部署、随机执行策略、CPU承载代理，S的Actor与事件信用，以及冻结物理引擎均不修改。以下内容为实际代码定义，不代表历史预测或真实部署收益已经通过验收。

## 1. 原机制与本轮控制因素

EXP125R1的`ContinuingValue`已在每8个决策周期后保留并修订此前实际经验，而非将学习边界视作物理终点。该部分继续保留。其价值输出为已知负担加普通图网络累计回报；虽然`global_features[20]`已有真实剩余期限，历史证据显示网络未充分利用。

本轮在`core_value.py`末尾新增`HorizonGraphValue`和`R2Value`，不改原类定义。`R2Value`提供两个显式开关：

| 组别 | `horizon_base` | `balanced` | 实际区别 |
|---|---|---|---|
| A | false | false | 原R1输出、目标单位、逐批平均损失；直接调用原更新路径 |
| B | true | false | 因果完整基础预测、明确期限缩放、对应残差单位以及历史均值输入 |
| C | false | true | 原R1输出和目标，仅改每条经验的名义损失系数 |
| D | true | true | 同时采用B和C的改变 |

四组的图编码器、头部形状、参数预算均为24,848，配对初始化时所有可训练参数逐位相同。未给B/D额外零初始化或加载成熟权重。A的目标、模型、目标网络与Adam状态已在零GS两块测试中逐位复现R1。C保留原float32目标减法顺序，避免把数值精度改变混入权重因素。

## 2. 因果历史信息与基础预测

`causal_value.py::CausalRewardHistory`只接收每个实际决策周期结束后已合法发布的`rho`。决策前冻结：

\[
\bar\rho_{<t}=\begin{cases}0,&n_t=0,\\
\frac{1}{n_t}\sum_{j<t}\rho_j,&n_t>0,\end{cases}
\quad d(H)=\sum_{j=0}^{H-1}\gamma^j=\frac{1-\gamma^H}{1-\gamma},\quad\gamma=.99,
\]

\[
B_t=\bar\rho_{<t}d(H_t),\qquad H_t=168-\mathrm{period}_t+1.
\]

均值口径与R1的`np.mean(past_rho)`一致。在同一个训练会话内，连续两个168个决策周期的仿真段之间保留过去已经发生的rho统计；只清除跨仿真段的回报传播链。独立冻结评价会话调用`reset_prediction_history()`，从空历史开始；该操作禁止在未结束训练仿真段内调用，并把对象标记为只允许预测，防止恢复训练时静默丢失均值历史。

每条实际经验保存决策时的`value_context`：历史数量、总和、均值、剩余决策周期、折扣与仿真段长度。之后统计发生变化，旧状态中的基础预测仍保持当时值，绝不使用当前新均值重写旧基础预测。真实rho发布后，后继状态的上下文才包含这条新rho，作为合法bootstrap信息。

公开接口的顺序是：

```python
before = learner.contextualize(real_before_state)
v, q = learner.online(before, actual_candidate)  # 当前rho尚未加入
# 原物理引擎执行并合法发布rho，或者按顺序释放一条已完成历史记录
learner.observe_reward(rho, simulation_segment_id, period)
after = None if true_terminal else learner.contextualize(real_after_state)
# 每8GS把已保存before/after和实际动作交给ingest_block
```

归账按`(simulation_segment_id, period)`去重并检查连续顺序。入账训练前会核对决策上下文的历史数量、均值和对应真实rho身份；错误地把当前rho纳入before或缺少after上下文都会在修改网络/经验账本前被拒绝。恢复状态包含全部均值历史、去重身份、未结束经验、统计和优化器。

## 3. 输出结构与终止边界

取明确的剩余折扣期限比例：

\[
g(H)=\frac{d(H)}{d(168)}.
\]

网络残差的单位定义为“参考完整168周期尺度的累计Reward增量”。因此与直接使用`d(H)`相差一个固定单位换算，不改变可表达函数集合；选择该比例是为了与原头部配对初始化保持相同数量级，不额外把初始随机输出乘以约81.5。该选择在运行前固定，不按实验结果选择。

\[
V(s_t)=B_t+g(H_t)[\mu+\sigma f_V(s_t)],
\]

\[
Q_K(s_t)=B_t+g(H_t)[\mu+\sigma f_K(s_t)],
\]

\[
Q_R(s_t,X^c)=Q_K(s_t)+g(H_t)\sigma
[f_R(s_t,X^c)-f_R(s_t,X^{old})].
\]

同一V/KEEP/REDEPLOY使用同一个被冻结的B、g、PopArt均值和尺度，不存在动作各自维护的历史统计。KEEP完全不读取当前候选；相同布局显式走差值为0的分支，因此无额外费用时两个动作值严格相同。真实仿真段结束后的H=0或`state=None`，输出由结构直接返回0，不依赖网络学会，且不调用图编码器。

基础预测B已经描述完整未来rho，**不能再次加上`known_settlement_liability()`**。B/D输出中没有该额外加项。已知已发生负担仍通过原直接特征的累计停留、完成累计、数量和deadline进入残差；日志同时单独报告该负担以便核验。测试把全部残差头置零，在已知负担非零时输出仍恰为B，证明没有把同一负担相加两次。

## 4. 已知均值必须对残差可见

相同物理状态但不同合法历史均值会具有不同B；如果残差网络不知道均值，预测`G-B`会出现新的状态歧义。B/D保留22维直接输入与所有头部参数不变，将其中第15项原本重复的活跃请求数`global_features[23]`替换为`history_mean/10`。活跃请求数仍完整保留在未修改的全局编码器输入中，没有删除其可见信息。

除以10仅是以原Reward时延系数进行固定输入单位转换；不改变rho或环境Reward。A/C的直接输入完全保持原样。B因素因此包含期限输出结构、残差单位以及必要的历史均值直接输入；本轮不能将B的效果单独归因于g，若要进一步分解必须另行消融。REDEPLOY相对差值头不需要独立均值，因为共同基础预测在两个动作的差中抵消。

## 5. 真实回报目标与PopArt

继续使用R1的实际回报传播：在已观察到边界h时，

\[
G_{i:h}=\sum_{j=i}^{h-1}\gamma^{j-i}\rho_j+\gamma^{h-i}\bar V(s_h).
\]

每个新的8GS边界修订全部同一仿真段实际经验。h=168的真实终点使用0bootstrap，最后标签等于该已执行行为的完整真实后继回报；下一仿真段重新开始信用链。没有读取在线尚未发生的完整回报，没有给未执行的T动作虚构标签。

B/D拟合参考期限残差标签：

\[
Y_i=\frac{G_{i:h}-B_i}{g(H_i)},\qquad
\tilde Y_i=\frac{Y_i-\mu}{\sigma}.
\]

A/C保持原`G-known_liability`标签。PopArt仍按唯一经验身份维护最新标签，标签修订替换同一身份的统计贡献，不把重放当作新增独立样本。更新均值和尺度时同时变换online/target的头部和Adam矩，使原单位函数`B+g(mu+sigma*f)`保持不变；不同H下的零GS测试已核对。

这是内部价值函数表示和误差几何的变化，原Reward和D优势仍为原单位。B/D在原单位平方误差中的系数与A/C不同，不能把它隐藏为“只增加一个输入”。

## 6. 重复经验的名义损失权重

原21个更新边界中，第j块进入的8条经验在每个b≥j边界均被呈现，原单条权重为`1/(8b)`。首块与末块累计权重比为`21*sum(1/b)=76.5525`。

均衡方案不删旧经验、不复制末期经验，也不增加呈现次数，而是为第j块的每条经验赋予：

\[
w_{j,b}=\frac{1}{8(22-j)},\quad b\ge j.
\]

单条累计权重为1/8，全部21次更新的总名义损失质量仍为21；每个仿真段仍21次优化、1848次呈现、168条不同实际经验。每次损失直接求加权和：

\[
\mathcal L_b=\frac12\sum_{i\le8b}w_{i,b}
[(f_V(s_i)-\tilde Y_i)^2+(f_{a_i}(s_i,X_i^c)-\tilde Y_i)^2].
\]

**不可再把w归一化或再求平均，否则累计均衡证明失效。** 每批权重总和从1/21增至约3.645，平均为1，因此每次梯度尺度变化是算法的一部分，必须报告裁剪比例和参数变化。PopArt的唯一标签统计仍等权，不按损失w改变统计定义。

每行日志同时给出名义w、累计w、g、PopArt尺度和每个价值头对应的原Reward平方误差系数：

\[
\alpha_{i,b}=\frac{w_{i,b}}{2g(H_i)^2\sigma_b^2}
\]

A/C取g=1。名义权重均衡不等于经单位换算、梯度裁剪和Adam后每条样本产生相同参数影响，也不使各时刻修订标签等价于同一监督标签。报告不得混淆这些含义。

## 7. D策略信用与T的限制

新B、g与V只依赖当前D候选采样前已知历史和状态，因此作为D的候选无关baseline不改变score-function控制变量的条件零均值性质。Actor仍只使用当前fresh行为版本的真实候选log probability，包括T拒绝候选；旧经验只更新critic，没有旧D额外梯度，也没有穿过MILP的梯度。

`G-V`仍以原Reward单位计算，不使用标准化残差直接替换Actor优势。bootstrap、非线性拟合和同时变化的D/S/T行为仍带来近似误差。历史Q标签是实际变化行为的后继收益，不是当前冻结策略的无偏Q。预测MAE降低也不证明T的未执行动作排序正确；物理分叉需下一阶段单独授权。

## 8. 已实现接口与验收边界

```python
from edge_joint.core_value import R2Value
critic=R2Value(seed=1257101,horizon_base=True,balanced=True)
prepared=critic.contextualize(state)
prediction=critic.decompose(prepared,candidate)
critic.observe_reward(rho,segment_id,period)
after=critic.contextualize(next_state)  # None仅真实终止
result=critic.ingest_block(fresh_observed_rows)
checkpoint=critic.state()
critic.restore(checkpoint)
```

返回`fresh_targets`供当前版本D信用；`retained_targets`及`target_revision`供实际critic回归/审计。恢复包含网络、target、Adam、PopArt、跨8GS经验、旧目标、累计权重及完整因果均值。四组实验预算与评价规则由单独协议封存。

零GS结构、数学与恢复测试只能证明实现符合定义。只有预登记历史评价同时优于原R1与因果均值基线，末期/压力误差通过，且残差能利用实际状态差异，才可通过本轮阶段A。即使通过，本轮仍不自动授权阶段B或正式长训。
