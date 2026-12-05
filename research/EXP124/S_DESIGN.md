# EXP124：S全局事件Actor–Critic及守恒信用

本文对应 `edge_joint/system_scheduler.py`，是已经实现的C组学习路径；A/B组仍使用旧S。它不修改物理引擎、资源分配、原Reward或原请求deadline。零GS检查已经通过，本文不能代替后续物理性能验收。

## 1. 保留与替换

每个请求的每阶段ready仍只选择当前完整部署矩阵允许的32节点之一。原24列资源观察和固定最短路保留。新S替换同请求下一阶段DDQN及阶段耗时主奖励，采用masked categorical actor和独立集中状态价值网络。没有PPO、P3监督标签、熵奖励或局部阶段辅助损失。

Actor对每个节点的24列观察使用共享24→32→32 tanh编码，结合全部节点编码的均值后，通过64→32→1 tanh评分头输出合法节点logit。评分头的非线性避免全局均值只产生被softmax抵消的公共平移。加上原 `edge_s.agent.resource_advantage` 作为固定因果logit先验；它影响策略参数化和初始行为，不作为奖励或正确动作标签。合法节点softmax随机采样用于训练，argmax用于确定性评价；该训练/评价差异需要在协议中披露。

集中critic使用1381维真实当前状态：部署896位；32节点CPU剩余工作、工作数量、在途承诺各32维；每节点剩余CPU作业平方和与最大值64维；104有向链路及32接入无线资源剩余传输时间；RAM/SSD占用64维；4区域×10服务需求40维；已知用户规划20维；当前阶段28维、来源节点32维和时间/当前活跃请求数/本请求年龄5维。其网络为1381→64→32→1 tanh。当前Actor3969参数，critic90561参数，两套Adam各自拥有不相交参数。

该状态保留完整部署和资源身份，作业矩只减少压缩混叠，不保证完整Markov充分性。物理引擎会提前生成本窗口请求列表；S状态**不扫描该列表**，仅使用真实arrival回调维护的 `sim.active_requests`、当前资源作业及已有在途承诺。未来随机请求、未来完成时间和尚未确定的本期实际请求数都不作为观察。

## 2. 原请求计分与驻留积分

记宏观期t的实际到达集合为C_t，数量N_t，原deadline为d_t=24(t+1)+8秒。若请求i在deadline内完成，则L_i=f_i-a_i；否则L_i=d_t-a_i+P，P为原固定截尾罚值。晚于deadline的后续完成不能改写该计分。

令N_res(u)为C_t中已到达且尚未完成、并截断于d_t的请求数，则：

`Σ_i L_i = ∫ N_res(u) du + P × censored_count`，

`D_t = 10/N_t × Σ_i L_i`（空集合为0）。

实现 `cohort_accounting()` 在到达窗口关闭且deadline经过后才使用真实N_t和结算结果，按到达/停止事件重建积分，检查身份唯一、无重计和无漏计。它与 `scripts.exp088_run.request_metrics`（实际导入自 `edge_joint.adaptive_training`）逐项一致：失败项是“deadline−arrival+P”，不是单独P，也不是晚完成后的真实时延。本轮没有把事后完整请求数透露给ready状态。

## 3. 原Reward的因果延迟释放

原Reward是R_t=−C_t−D_t。沿用已验证的延迟记账：

`rho_t = -C_t - 1[t>0] D_(t-1)/gamma - 1[terminal] D_t`，gamma=0.99。

完整H=168GS加原8秒末端结算满足：

`Σ_(t=0..H-1) gamma^t rho_t = Σ_(t=0..H-1) gamma^t R_t`。

非终止hGS前缀缺少最后一组尚未合法发布的D_(h-1)。其数学残差为gamma^(h−1)D_(h−1)，不能为了令前缀数值看似闭合而读取未知完成、增加tail或构造终点。前缀最后一个真实S事件及物理队列保留在恢复状态。

将已知rho_t在实际发布时刻b_t发布，通常是24(t+1)，真实末端为4040秒。转换为事件时间坐标：

`u_t = gamma^(t - b_t/24) rho_t`。

若两个真实全局S决策发生于tau_j、tau_(j+1)，定义：

`Gamma_j = gamma^((tau_(j+1)-tau_j)/24)`，

`r_j = Σ_(b_t位于该真实事件区间) gamma^((b_t-tau_j)/24) u_t`。

每个已知发布记录仅进入当时唯一打开的全局事件转移一次：

`Σ_j gamma^(tau_j/24) r_j + 无S动作前缀 = Σ_t gamma^t rho_t`。

实现逐次发布检查此恒等式，重复发布直接报错。时刻相同的真实事件按引擎实际回调顺序排列，折扣为1。首个S动作以前的信用只进入无动作前缀账，不伪造S经验。正常8GS更新边界不生成任何物理事件、请求结算或终止。

这是一种**稀疏但严格守恒的系统信用**。同一宏观Reward没有被复制为该期每个调度动作的即时奖励。前期动作通过标准return-to-go获得后继影响，不应将同一未来成本进入多个因果动作的回报误称为重复计入即时账本。因为信用同时包含其他并发请求，某动作可以使本请求更快而使系统总信用更差；零GS两请求例子验证了符号可分离，真实共享资源改善仍须物理实验。

## 4. 全局事件后继与更新

`AuditedSimulator.ready()` 在原ready执行前设置真实上下文，新S作出合法动作，之后原引擎按原规则预留、传输和共享计算。上一次经验的后继是此次**真实全局ready**，可能属于另一个请求，并可能跨越D/T宏观部署动作；不再构造同请求下一阶段的Bellman后继。

在8GS边界，驱动只调用 `request_update()`。下一次真实ready到达时，先关闭上一转移，以当前真实集中状态的旧critic预测作为bootstrap，再更新S一次，最后用新S选择此次动作。这使旧区间全部S行为概率对应同一版本，且后继确实为真实事件。保存 `bootstrap_versions` 和实际下一动作的 `next_versions`，二者在这一边界可能不同。真实世界终点才以terminal=1、bootstrap=0结束。未到终点的16GS烟测保留打开转移；第二次边界请求需等下一真实ready才执行，不能为更新次数造假。

一个新鲜块从后向前计算：

`G_j = r_j + Gamma_j G_(j+1)`；末端值为真实下一事件的critic预测，真实终点为0。

Actor损失：

`L_actor = -(1/4096) Σ_j gamma^(tau_j/24) log pi(a_j|o_j) [G_j - V_collection(s_j)]`。

4096是预先固定的优化尺度，不使用本块随机动作数重新加权策略目标。基线为采样时保存的、与该动作无关的critic值。行为概率在更新前逐条重算验证，S旧版本混入新鲜块直接失败。critic使用实际样本平均Huber误差拟合G；512条微批仅累计梯度，整个新鲜块只step一次。两个优化器独立、梯度范数上限5、学习率0.0003，不重复复用该块。真实请求阶段耗时不进入此损失。

完整Monte Carlo回报且其他策略固定时，上式是原折扣系统目标的score-function估计（固定尺度）；本实现使用有限区间bootstrap、critic压缩状态、梯度裁剪，并与持续更新D/T共同运行，因此**不能声称策略梯度整体无偏或保证收敛**。S更新后，bootstrap所假设的旧S继续策略也改变；记录版本并披露这一actor–critic近似。恒等式只证明信用守恒，不证明critic准确或动作有效。

## 5. 驱动接口和保存

```python
agent = SystemSchedulingAgent(seed)
agent.begin_world(world_id)
# 在实际ready回调中，调用super().ready之前：
agent.set_context(env, sim, request, global_gs, D_version, T_version, train=True)
# 原物理引擎使用 agent.scheduler(real_scheduler_rng, epsilon_ignored)
agent.publish(rho, macro_index_zero_based, sim.now)  # 完成合法结算以后
agent.request_update()                            # 普通8GS学习边界
agent.finish_world(sim.now)                        # 仅真实168GS+8秒终点
```

C组关闭旧S阶段transition采集（旧驱动 `freeze_ds=True`、`external_collection=None`），只是避免产生旧DDQN经验，不冻结新S；新S从自己的全局回调、publish及更新入口学习。不能误用旧Replay长度汇报新S有效经验。

`state_dict/load_state_dict` 保存两个网络、两个优化器、动作/更新/版本/有效训练样本计数、打开转移、新鲜块、延后更新标志、发布身份账、前缀和信用总账。环境上下文不串入该模型文件；完整物理对象、RNG及调度器所用外部RNG由驱动的物理恢复文件保存。`for_evaluation()` 保留权重和训练身份计数，独立清空评价经验，不改变源训练状态。`decision_logger` 为可选默认关闭动作日志回调；`drain_updates/drain_transitions` 输出实际梯度与真实全局后继记录。

## 6. 零GS结果与尚未验证事项

命令：`python -m pytest tests/test_exp124_scheduler.py -q`。

12项通过，包括完整168GS与末端折扣恒等式、非终止残差、请求驻留/失败罚值/晚完成一致性、个体与系统代价反向例子、跨请求后继、真实事件延后更新、no_grad物理包装内有效梯度、恢复复现、合法掩码、优化器隔离、未来请求不进入观察，以及只读EXP114真实32节点/28阶段/104有向链路环境的状态提取。后者核验finish_pf并实例化原引擎，但事件数保持0，没有新增物理GS。

这些检查证明学习路径的数学/接口契约，没有证明高竞争动作优于旧S、C优于B或Reward/E2E学习趋势。系统回报稀疏和高方差、价值状态压缩、随机训练与argmax评价、D/T非平稳性都仍需原始物理记录检验。若C没有独立收益，应依次检查实际动作、信用传播及critic误差，不能把非零梯度当作成功。
