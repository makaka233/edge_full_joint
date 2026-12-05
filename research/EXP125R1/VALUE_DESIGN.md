# EXP125R1：跨更新块的真实回报传播

状态：源码与零新增 GS 数学测试已完成；历史预测效果由固定三臂回放另行验收。本文不把接口正确当作价值学习成功，不批准物理实验。

## 1. 原机制具体丢失了什么

EXP125 保留的 `FoundationValue` 已解决内部单位缩放、已知待结算负担与候选等价结构。原 `exp125_train.py::update_macro` 每 8 GS 为本块构造一次回报，之后清空 `pending`。对块内动作 i，标签为：

\[
G_{i:b}^{old}=\sum_{j=i}^{b-1}\gamma^{j-i}\rho_j+
\gamma^{b-i}V_{\bar\phi}(s_b),\qquad\gamma=0.99.
\]

这不是代数错误，也不是把非终止块尾显式置零。问题是历史 target bootstrap 严重低估，而到达 b+1、b+2 等时，先前动作不会再获得真实后继奖励的标签修订。后来改善 bootstrap 也不会自动修订已经丢弃的样本。只调输出尺度不能补回这条信息通路。

## 2. 实际实施的目标

`edge_joint/long_credit.py::WorldReturnLedger` 保存当前真实世界中已经发生的宏观转移。预登记采用 \(\lambda=1\)。在更新时刻 h：

\[
G_{i:h}=\sum_{j=i}^{h-1}\gamma^{j-i}\rho_j+
\gamma^{h-i}\bar V(s_h),\quad i<h.
\]

\(\bar V\) 只查询当前已经观察到的边界状态；真实终点 \(h=168\) 时该项为 0。一个 8 GS 学习块结束不构成终点。后续每到一次学习边界，旧样本获得新的已发生 \(\rho\)，并重新构造标签：

\[
G_{i:h'}-G_{i:h}=\gamma^{h-i}
\left[\sum_{j=h}^{h'-1}\gamma^{j-h}\rho_j+
\gamma^{h'-h}\bar V'(s_{h'})-\bar V(s_h)\right].
\]

因此 period 1 在 GS 8、16、24……均有可审计的目标版本。它不是仅对新样本使用一个更长但随后丢弃的固定窗口。已经经历的真实奖励逐步替代更早的 bootstrap；到真实终点，整个已执行世界的标签等于完整实际折扣回报。模型从 GS 8 开始持续更新，不等到 168 GS 才第一次训练。

通用测试实现支持有限前缀的 forward \(\lambda\)-return：

\[
G_{i:h}^{\lambda}=\rho_i+\gamma\{(1-\lambda)\bar V(s_{i+1})+
\lambda G_{i+1:h}^{\lambda}\},
\]

最末可见一步使用 \(\rho_{h-1}+\gamma\bar V(s_h)\)。本轮固定 \(\lambda=1\)，未按结果调选。该实现借鉴 interim forward return 的思想；它是非线性网络的批量回归实现，**不声称等价于线性 True Online TD 的资格迹更新或继承其收敛证明**。参考：[van Seijen 与 Sutton，2014](https://proceedings.mlr.press/v32/seijen14.html)。

## 3. 物理信用与信息时序

保持已有因果发布恒等式：

\[
\rho_t=-C_t-\mathbf1_{t>0}\frac{10\bar L_{t-1}}{\gamma}
-\mathbf1_{terminal}10\bar L_t.
\]

新模块不读取请求引擎，不读取未来完成结果，也不重算环境 Reward。输入只有物理步骤完成后已经发布的 \(\rho\) 与真实 successor。尚未到合法结算时刻的延迟继续由原请求账本管理。本模块不会提前加入其未知结果。历史完整回报仅用于预登记的事后误差评价，不能作为在线 `ingest_block` 输入；该入口显式拒绝 `target`、`full_return` 等标签字段。

168 GS 世界终点做原末端结算后，最后 \(\rho\) 进入标签，拟合一次并清空当前世界账本。下一个世界只继承网络与优化器，不继承上一个世界的 reward 链。测试长度可配置用于纯代数测试；真实入口必须使用 168。

## 4. V、T 的已选 Q 与 D Actor 的边界

V 与 **实际执行的 T 动作 Q** 拟合同一个真实回报。未执行动作不获得伪造的标签。KEEP 样本连同被拒绝的候选保留，但不冒充该布局已经部署。继续保留：

\[
Q_K(s),\qquad Q_R(s,X)=Q_K(s)+f(s,X)-f(s,X_{old}).
\]

因此 KEEP 与被拒绝候选无关；相同候选与旧布局且无额外费用时差严格为 0。网络结构、单一 Adam、目标参数同步、学习率、损失、梯度裁剪与 EXP125 v2 相同。变更的是跨块经验和标签。

旧记录可能来自不同 D/S/T 版本。每个标签记录原动作版本与其后续奖励所经历的所有行为版本。它估计**实际逐步改变的行为策略的后继收益**，不是当前固定联合策略下无偏的 \(Q^\pi\)。本轮没有完整联合动作重要性采样，也不把这种非平稳偏差隐藏在“长期价值”表述中。T 未选择动作的真实价值排序，仍需后续同状态物理校准；离线拟合损失不能替代它。

D Actor 仍只对本次更新边界的 fresh 候选使用已保存的实际采样 log probability：

\[
\hat g_D=\frac1B\sum_{i\in fresh}\gamma^i
\nabla_\theta\log\pi_{\theta_{behavior}}(z_i|s_i)
\left[G_{i:h}-V_{behavior}(s_i)\right].
\]

这些候选包括 KEEP 拒绝的候选。父训练入口必须验证其 D/T 行为版本仍为当前 fresh 版本。**旧候选的 log probability 绝不再次参与 Actor 更新**，也不通过解码器伪造梯度。后续真实奖励直接修订过去状态/已选动作的 critic；修订后的网络再为新 D/T 决策与 fresh D 的 bootstrap 提供信息。这里没有对旧 D 动作补做完整 Monte Carlo 策略梯度，因此 D 的长期信用仍依赖 critic 的泛化质量。若历史长期预测不改善，该机制不通过阶段 A，不能宣称 D 已学会长期部署。

## 5. 内部归一化不把重放算作新经验

PopArt 使用每个 `(world, period)` 的 residual 标签 \(G-b(s)\)，其中 \(b(s)\) 是 EXP125 已知累计负担。旧标签修订时替换该身份的统计贡献，不再次增加样本数量。已完成世界的最终标签保留在统计中。缩放时保持 online/target 的原单位输出与对应优化器矩一致。

计数严格分开：

- `unique_samples`：实际新完成的宏观动作数量。
- `sample_presentations`：critic 回归实际呈现的样本数，包含旧经验重访。
- `total_target_revisions`：之前已拟合样本的目标修订次数。
- `updates`：实际优化器 step 次数。

每世界 21 次优化，prefix 批次为 8、16、……、168；每世界 1848 次样本呈现，不是 1848 个独立物理样本。两个世界 336 个真实样本对应 3696 次呈现。持续更新的计算量增加，必须和旧标签同样重放的对照分开比较。

## 6. 固定三臂历史检验

三个方法使用同一 `FoundationGraphValue` v2 初始化与更新配置：

1. `old_once`：原 8 GS 目标，每新块仅拟合一次。
2. `old_replay`：保留原 8 GS 标签但不修订，每边界重放同世界全部已见样本。
3. `cross`：相同呈现预算，标签随已经发生的新 \(\rho\) 修订。

`old_replay` 对 `cross` 分离“多呈现旧数据”与“新真实奖励替换旧 bootstrap”的影响。三臂均每 8 GS 一次 optimizer step，禁止未来 MC 训练。EXP124 全部 A/B/C 两种子历史轨迹为已经看过的开发资料，不能重新称为独立泛化测试。预登记的其他历史轨迹只做冻结前向评估；其历史开发使用限制必须由报告披露。

核心证据：原单位 V/已选 Q 对完整真实后继回报的误差、严格只用过去数据的历史均值基线、压力状态误差、块内剩余步数影响、目标修订、梯度裁剪和原单位输出。若三臂都不能超过简单基线，保持门槛失败；不通过调学习率或增加物理训练掩盖结果。

## 7. API 与恢复

```python
from edge_joint.core_value import ContinuingValue
value = ContinuingValue(seed, gamma=.99, trace_lambda=1., world_length=168)
out = value.ingest_block(observed_rows)
# 每行：state, candidate, action, rho, after, world, period, terminal,
#       versions=(D_version, S_version, T_version)
# 可选保存 global_gs、实际行为概率/logp 等审计字段。
fresh_actor_targets = out['fresh_targets']
metrics = out['metrics']
revisions = out['target_revision']
checkpoint = value.state()
value.restore(checkpoint)
```

`state/restore` 包含网络、目标网络、优化器、PopArt 统计身份、未结束世界全部真实经验、上次标签和版本路径。任意中间学习边界恢复后，下一批目标、更新结果和模型参数逐位一致。物理队列、D/S 和 RNG 的完整恢复仍由原驱动负责。

零 GS 命令：

```powershell
python -B -m pytest tests/test_exp125r1_value.py tests/test_exp125_value.py -q
```

初次执行：15 passed，2.73 秒。测试验证数学与接口，不替代历史预测或物理收益验收。

实际主入口集成测试：

```powershell
python -B -m pytest tests/test_exp125r1_integration.py -q
```

4 passed，55.94 秒。检查真实历史图状态下 3 个学习块的入口调用、KEEP 候选保留、旧 critic 标签修订、fresh Actor 行为概率/版本检查，以及真实 p9 物理队列、S 待结算事件、当前世界价值账本和优化器的完整恢复。`prepare(train=False)` 实际调用新的 D 解码器和价值网络，仍使用预登记随机策略；事件数和物理时间均不增加。主入口先完成所有 fresh 行为版本和 log probability 检查，再更新 critic，避免错误经验被拒绝之前发生部分网络更新。

集成测试中，为测试新 Actor 连续更新的接口，在历史状态上采样了未执行的新动作，借用历史 rho 作为合成数值夹具。这些标签**不代表新候选的实际物理后果，不能作为新算法收益证据**。真正的历史价值回放另用原来实际执行的候选、T 动作、rho 和后继状态。该区别在测试文件与输出摘要中均有标记。所有测试输出在 `runs/results/EXP125R1/zero_gs/`，不写历史 EXP125 目录。
