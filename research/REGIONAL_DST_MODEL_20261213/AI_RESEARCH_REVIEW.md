# 城市边缘网络 D/S/T 联合决策数学模型

**REGIONAL_DST_MODEL_20261213 · 数学定义与零 GS 复核**

[工程与账本基准 `71197d03f2cfa0aff4aa7d9814d7216f063037b4`](https://github.com/makaka233/edge_full_joint/tree/71197d03f2cfa0aff4aa7d9814d7216f063037b4) · [环境交接](../ENV_FINAL_20261213/AI_RESEARCH_REVIEW.md) · [逐窗原账](../../runs/results/ENV_REGIONAL_20261213/review/periods.csv) · [本轮检算](../../runs/results/REGIONAL_DST_MODEL_20261213/checks.json)

**研究问题**　给定同一座城市、同一批请求、同一套硬件，D 能否提出能承载当前及后续需求的布局，S 能否有效使用这些资源，T 能否在增益足以覆盖调整代价时采纳布局？最终用独立需求和硬件上的累计净回报、请求时延与可靠性共同检验。

**本轮决定**　沿用 `regional`。把系统视作部分可观测的协作决策过程。D 和 T 每两小时决策，S 在每次阶段就绪时决策。三者共享一份真实系统账本，分别检验候选承载、切换净值和派发影响。以下区分现有实现、建议评判标准和待验证假设。未修改环境、网络、解码、奖励或更新制度，未训练，未新增物理窗口。

## 1　先看一个会改变判断的例子

同一休息日、硬件 16044、同一居家开局。`calendar` 在 08 时申请切到日间布局，18 时申请切回。`split_home` 始终保持居家。二者共用前四窗物理前缀和外生请求。用原权重逐窗算出累计 Reward 差，正数表示日历方案占优。

| 需求 / 硬件 | 08–10 时 | 08–12 时 | 08–16 时 | 08–24 时含回切 | 相对居家的往返费用折算，ms/日间窗 |
|---|---:|---:|---:|---:|---:|
| 16041 / 16043 | +1.411 | +3.427 | +7.140 | +8.008 | 0.883 |
| 16041 / 16044 | +1.481 | +3.553 | +7.338 | +8.296 | 0.884 |
| 16042 / 16043 | +0.051 | +0.916 | +2.615 | +3.189 | 0.532 |
| 16042 / 16044 | **−0.088** | **+0.600** | +2.035 | +2.455 | 0.529 |

最后一组首窗惩罚时延反而增加 7.57 ms，第二窗减少 68.86 ms。**只看首窗会把这条有利的日程判成亏损。** 这里比较两条完整实测路径的到达窗前缀。没有测试把 08 时推迟到 10 时，没有证明 08 时最优，也没有运行学习型 T。前缀数值须等对应请求结算后才能得到。

分阶段三张布局均有 111 个阶段副本。居家转日间，工作日在四个快速站合计新增 9 个、撤销 9 个，休息日在两个快速站合计新增 4 个、撤销 4 个。已确认**少量关键位置调整可以有价值**。总量不变仍可能改变各阶段数量及存储用量，尚不能据此判断自主副本总量学习的效果。

## 2　时钟、状态和合法动作

令 $t_k=7200k$ 秒，$k=0,\ldots,K-1$。一个 GS 对应 $[t_k,t_{k+1})$。给定硬件 $b$ 和外生过程 $\omega$，完整状态包含活动请求、已派目的地、剩余工作、事件队列、当前布局、计时器及未结账请求。仿真器内部的未来到达不能进入策略。给定历史 $h_k$，策略只取各自可见的观测 $o$。未来需求通过条件期望进入价值。

| 决策 | 时刻和可见量 | 动作及其边界 |
|---|---|---|
| D | 每个边界，当前布局、阶段资源、节点资源、需求特征和历史 | 一次提议一张完整的合法二值矩阵 $Y_k$。决定数量和位置 |
| T | 从第二窗开始，见旧布局与候选的特征、需求变化、队列和时钟 | $a_k\in\{0,1\}$，0 为 KEEP，1 为 REDEPLOY。不能修改候选 |
| S | 上行结束、前阶段算完时，见请求阶段、上游位置、可用节点及当时物理状态的特征 | 每个阶段选一个当时可用的节点。不得重写已派目的地 |

**信息边界。** [城市需求](../../simulation/demand.py#L392-L405)取当前及滞后 1、3、6 GS 的移动用户分区人数，缺少历史时重复首帧。`node_demand` 取[边界瞬时 AP × 服务强度](../../simulation/demand.py#L503-L524)，属于生成器提供的当前真值，不能称为从流量日志学出的预测。当前 [D 的 39 维特征和 T 的 74 维观测](../../simulation/topology.py#L27-L109)各有压缩，D 未直接读实时队列，T 也没有完整状态。上一窗可见统计只含当下已知部分。禁止读完整未来窗口、事件种子、未来请求、未决请求的最终结果。若以后改为纯历史估计强度，应另做信息消融。

**部署约束。** 10 个服务共有 28 个串行阶段，32 个节点。$r_i,d_i$ 为阶段 RAM、SSD 需求，$M_n,B_n$ 为节点容量，单位 GiB。

$$
\mathcal X_b=\left\{X\in\{0,1\}^{28\times32}:
\sum_n X_{in}\ge1\ (\forall i),\quad
\sum_i r_iX_{in}\le M_n,\quad \sum_i d_iX_{in}\le B_n\ (\forall n)
\right\}.
$$

首期 $X_0=Y_0$，收持有费，切换费为零，无 T 样本。此后

$$
Y_k\sim\pi_D(\cdot\mid o^D_k),\quad
a_k\sim\pi_T(\cdot\mid o^T_k(Y_k)),\qquad
X_k=(1-a_k)X_{k-1}+a_kY_k .
$$

新策略须满足 $\Pr(Y_k\in\mathcal X_b)=1$。首次形成二值矩阵可用真实容量和覆盖约束。候选定稿后，T 接受就逐位执行，拒绝就保留原布局。单独记录命令、矩阵哈希与实际变化 $m_k=\mathbf{1}[X_k\ne X_{k-1}]$。同矩阵 REDEPLOY 的切换费为零，仍可能改变命令计时器。布局年龄按 $m_k$ 更新。

一次网络前向输出 896 个分数与 896 个独立二值动作有本质区别。若同一阶段各位置独立且所有 $p_{in}<1$，则漏部署概率 $\prod_n(1-p_{in})>0$。两个副本在同站互斥且各自正概率时，独立采样也会产生容量冲突。因而需要有联合约束的动作分布或等价的合法构造。具体网络留待设计，不能以事后换矩阵、固定密度、CPU 硬掩码或候选池满足这个条件。

**执行口径。** 推荐后续统一采用[当前训练语义](../../training/trainer.py#L221-L254)。边界前已派阶段继续在原目的地执行，之后每次就绪按当时的 $X(t)$ 选址，包括跨窗请求的下一阶段。已注入且恰在边界完成的事件由上一轮推进先处理。[历史五方案](../../simulation/city_check.py#L128-L155)每 50 ms 等待自然空闲，两种动态均如此，等待期间继续服务，费用按整窗目标矩阵记。历史结果内部可以比较。后续即时切换策略需要同语义对照。整链在途请求还须保留已绑定主机，不能跨窗把它拆开。此处只规定待验接口，未改历史实现。

**物理转移。** 请求 $u$ 的第 $j$ 段为 $i$，在派发时刻 $s_{uj}$ 取 $n_{uj}\in\{n:X_{in}(s_{uj})=1\}$。从接入点或上段节点沿固定路径逐跳传本阶段输入 Mbit，再消耗阶段工作量 CU。共址跳数为零，末段 CPU 完成即结束。任一非空 CPU 或有线资源 $e$ 对剩余量 $w_l$ 的任务分配

$$
v_{el}=C_e\frac{\sqrt{\max(w_l,10^{-14})}}{\sum_{q\in e}\sqrt{\max(w_q,10^{-14})}} .
$$

无线在同 AP 活动上传间均分。资源事件后重新分配，$\sum_l v_{el}=C_e$。这与 [C++ 当前分配](../../simulation/native/native_exact.cpp#L375-L391)一致。地区间每方向 20 Mbps，区内 100 Mbps，无线 300 Mbps。所有布局共用相同资源、路径、时钟与到达。队列是动作的内生结果，不能要求两策略后续队列相同。

令 $\mathcal E_k$ 为本窗内实际发生的阶段派发事件（按物理事件顺序）。对给定外生输入，非首窗的联合动作轨迹概率分解为

$$
\pi_D(Y_k\mid o^D_k)\,\pi_T(a_k\mid o^T_k(Y_k))\,
\prod_{e\in\mathcal E_k}\pi_S(n_e\mid o^S_e,\mathcal A_e),\qquad
\mathcal A_e=\{n:X_{i_e n}(s_e)=1\}.
$$

每次派发都以此前事件推进后的观测为条件。首窗省去 T 项。两条路径即使请求相同，也可能因超时而有不同数量的阶段动作。派发日志按请求 ID、阶段和派发版本对齐，不能按事件行号配对。

## 3　唯一系统账本与费用尺度

按到达时间 $\tau_u$ 把请求放入 $\mathcal I_k$，$N_k=|\mathcal I_k|$。令 $\ell_u$ 为完成时延（秒）或超时后的整笔 11.5 秒。物理截止仍是 1.5 秒，截止时撤销在途工作。定义 $P_k=\sum_{u\in\mathcal I_k}\ell_u/N_k$。无请求时沿用引擎的零延迟项，统计均值另记无样本。按[当前公式](../../simulation/reward.py#L13-L31)和[权重](../../configs/training.yaml#L14-L20)，对任意二值子集 $Z$ 有

$$
F(Z)=\frac{2}{32}\sum_n\left(
\frac{\sum_i r_iZ_{in}}{M_n}+\frac{\sum_i d_iZ_{in}}{B_n}
\right),\quad H(X)=0.08F(X),
$$

$$
C(X,Y)=0.04\left[F(Y\setminus X)+0.25F(X\setminus Y)\right],\qquad
R_k=-10P_k-H(X_k)-C(X_{k-1},X_k).
$$

$\setminus$ 是逐位差集。首窗设 $X_{-1}=X_0$ 仅用于费用计算。可行矩阵 $0\le F\le4$。相同副本数不保证等价费用，同一矩阵在不同硬件上的计价分母也不同。按增删拆开可得 $C(X,Y)=0.025F(X\triangle Y)+0.015[F(Y)-F(X)]$，往返费为 $0.05F(X\triangle Y)$。

**优化问题。** 先固定评价长度 $K$、硬件与需求的联合分布 $\mathcal D$、初始规则和尾窗。按因果信息约束最大化

$$
J_K(\pi_D,\pi_T,\pi_S)=
\mathbb E_{(b,\omega)\sim\mathcal D,\,\pi}
\left[\sum_{k=0}^{K-1}R_k\right].
$$

$K$ 表示一段真实连续轨迹，长度相同的评价不折扣，跨长度另列每 GS 均值。现有训练器的 0.99 是学习估计的一部分，不能直接代替该评判标准。保持每个请求只在原到达期计一次，按该期布局收费。未决批次不补零，末尾真实注入 1.50001 秒新流量参与竞争，只结算原 $K$ 期，没有额外部署或优化步。分开列示截止超时、计分请求未结数、全部在途数。

单列完成均值、完成 P99、全请求惩罚均值、超时率、各业务和分区、严重积压、持有费、切换费与实际变化数。跨窗时延按对应请求数加权，P99 需合并完成样本重算。$J_K$ 给每窗同等时间权重，不能用全天请求均值乘窗数还原。400 ms 属于性能参考，可靠性退化要独立揭示，当前没有新增惩罚或事后指定合格线。

**量纲检算。** 工作日 16043，第 5 窗，48,639 次到达、48 次超时，$P=(18735.88443727+48\times11.5)/48639=0.39655183$ 秒。持有 0.252350、切换 0.022037，得 $R=-4.239905$。复算 4 组 × 5 方案 × 12 窗，覆盖 240 行，含复用前缀，历史实际物理成本为 224 GS。四组等权日累计 Reward 为定时分阶段 −49.6206、混合常驻 −54.2238、动态整链 **−60.6598**，更正前一次口头汇总的 −59.85。原费用尚未正式标定。

**回本条件。** 以相同开局、相同请求下的两条完整路径 A、B 为例，记 $\delta_k=1000(P_k^A-P_k^B)$，$\Delta f$ 为 B 相对 A 额外支付的全部费用。则

$$
\widehat{J_B-J_A}=0.01\sum_k\delta_k-\Delta f .
$$

每窗改善 10 ms 对应 0.1 单位回报。若额外调整仅影响 $L$ 个窗，窗外延迟相同，则持平所需平均改善为 $100\Delta f/L$ ms。第 1 节末列取 $L=5$，用总持有差和两次切换费计算。它是费用折算，实际轨迹的回切后延迟差仍计入总收益。四组只需约 **0.53–0.88 ms/窗** 即可抵付这次往返，远低于 10 ms 参考尺度。不能从现有权重推断系统已体现高切换成本。下一阶段应先确定典型变更规模、可接受回收时间和等价时延，再定价格，禁止按方案输赢倒推价格。

## 4　三个模块到底对什么负责

### D 和 T 共用一次物理后果

在同一完整决策前史 $h$ 上给定候选 $y$，冻结策略参数和后续规则，保留各自真实物理演化。写 $Q_a(h,y)$ 为强制本次 T 命令为 $a$ 后，到同一评价终点的条件期望净回报。可扣除两分支均已确定的历史常量。$p(h,y)$ 为当前 T 在可见信息下采纳的概率，含实际探索。定义

$$
\Delta(h,y)=Q_1(h,y)-Q_0(h,y),\qquad
V_D(h,y)=Q_0(h,y)+p(h,y)\Delta(h,y).
$$

- **T 的价值**为采纳相对保留的净差 $\Delta$。仅有压缩观测 $o^T$ 时，风险中性的判断依据是 $\mathbb E[\Delta\mid o^T]$ 的符号。某次事后损失不等于当时可知的错误。给定完整前史的动作优势为 $(a-p)\Delta$。
- **D 的联合价值**为 $V_D$。优质候选可以改变物理结果，也可以改变 T 接受它的概率。若拒绝不留任何候选相关记忆，且不改变未来随机流与策略，$Q_0(h,y)=B(h)$，则候选的增量为 $p\Delta$。否则必须保留 $Q_0(h,y)-B(h)$。同矩阵命令也要检查后续计时器。
- **D 的独立承载能力**另作诊断。在同一状态装入 $y$ 并持续使用 $L$ 窗，同一冻结 S 在两侧真实派发。分别比较时延、持有费和含一次切换的净值。再与从开局常驻 $y$ 的完整轨迹区分。固定持有不等于随后由 T 自主决策，不能把两份收益相加。

具体地，记 $W_L(h,y)$ 为上述固定持有路径上，扣除时延与持有开销、暂不扣切换费的期望回报。比较时纳入边界旧请求的可变部分，并使用相同末端规则。旧布局为 $x$ 时，独立调整价值为 $W_L(h,y)-W_L(h,x)-C(x,y)$。$W_L$ 好而调整价值小，可能只因现有布局同样好。

当两候选共享相同 KEEP 基准，以 $p_i,\Delta_i$ 表示各自的采用概率与净值，有

$$
V_D(h,y_2)-V_D(h,y_1)=
\tfrac12(p_1+p_2)(\Delta_2-\Delta_1)
+\tfrac12(\Delta_1+\Delta_2)(p_2-p_1).
$$

这是乘积差的对称分解。第一项反映调整净值变化，第二项反映采用概率变化。若拒绝后仍留有不同记忆，再加两候选的 KEEP 价值差。该等式可检验 D 是否只提高了获批率，不给任一项另设奖励。

给定候选分布，完整信息下可得到的正机会为 $\mathbb E[\max(0,\Delta)]$。其与实际采用增益 $\mathbb E[p\Delta]$ 之差为

$$
\mathbb E[(1-p)\max(0,\Delta)+p\max(0,-\Delta)].
$$

两项分别是未采纳的正价值与错误采纳的损失。此分解受限于 D 当时提出的候选，包含信息不足的影响。不能当成全局最优差距。单次配对样本取正部会受噪声影响，估计条件期望需重复分支或独立验证。

### KEEP 后怎样给 D 归因

固定前史、T/S 和后续策略，仅考察当前 D 的随机提案，假设给定提案后转移及 T 不再直接依赖本次 D 参数。若分布可微、支持固定，记 $g(y)=\nabla_\theta\log\pi_D(y\mid o^D)$。由 $\mathbb E[g]=0$，

$$
\nabla_\theta\mathbb E_y[V_D(h,y)]
=\mathbb E_y\left[g(y)\left(Q_0(h,y)-B(h)+p(h,y)\Delta(h,y)\right)\right].
$$

这里是单次决策的局部导数。若实际采样的是潜变量，应对其真实分布求分数，不能把解码后的矩阵当成独立 Bernoulli 样本。策略变更、筛样、行为概率与跨期信用还须单独验证。

当 $Q_0=B$，用全体提案为分母，$g\,a\,(G-B)$ 在上述条件下才有相应的期望，$G$ 为实际后续回报。只保留接受项直接乘 $G$ 会多出 $B\nabla_\theta\Pr(a=1)$。若筛完再按接受数求平均，权重还会变化。KEEP 发生时可记录联合后果，无法从这次执行知道 $Q_1$。若 T 确定性拒绝所有提案，拒绝又完全不留痕，则这条联合路径的 D 梯度确为零。**任何声称此时仍能学到候选物理质量的方法，都需要额外可核查的执行信息或明确的建模假设。**

一个两候选反例可手算检验。A 概率为 $\sigma(\theta)$，被采用得 −3。另一候选总被拒绝，保持原布局得 −4。$\theta=0$ 时，真实导数 $d(-4+\sigma(\theta))/d\theta=+0.25$。把拒绝项置零、只乘采纳后的原始回报，按全部提案平均得到 $0.5\times0.5\times(-3)=-0.75$，方向反转。扣除同状态 KEEP 基准则为 $+0.25$。数值差分见检算文件。这说明一类估计的风险，不能断言现有模型每次更新都反向。

### S 的阶段责任与系统影响

对至少发生过一次派发的请求，设 $U_u$ 为首次无线时长，$s_{u,j+1}$ 在末段表示完成或超时时刻。[原生阶段反馈](../../simulation/native/native_exact.cpp#L434-L458)以秒为单位，直接相加可消去中间时间点。

$$
r^S_{uj}=-(s_{u,j+1}-s_{uj}+10\,\mathbf{1}_{\text{该段超时终止}}),\qquad
\ell_u=U_u-\sum_j r^S_{uj}.
$$

等式要求未折扣、包含全部阶段，不能用 Replay 子样本代替。某次派发的系统净影响要比较同状态选两个合法节点后的整条路径。冻结布局序列且费用相同时，差值为所有受影响请求的 $-10(\ell'_u-\ell_u)/N_{k(u)}$ 之和，包含其他请求的等待变化。若影响后续 T 决策还要加上费用差。原 S 的阶段回报没有显式计入这种外部影响。本轮不向每次派发复制整个 GS 的 Reward，也未替换 S 奖励。

**跨窗归因。** 设请求在第 $k-1$ 窗到达，在 $t_k$ 时尚未完成。若两种决策使其最终时延分别为 0.30、0.50 秒，它对后者相对前者的净差为 $-2/N_{k-1}$。原账只在第 $k-1$ 窗结算一次。做动作比较时要纳入这个可变差额，不能用第 $k$ 窗分母或把整段历史重新收费。终点附近也应统一尾窗和后续规则。

## 5　与当前程序的差距及下一阶段准入条件

以下按源码从 $p=0$ 编号。计分窗口 CSV 从 1 编号。更新次数是代码推导的机会数，未运行训练。

| 位置 | `71197d03` 的实际规则 | 下一阶段必须能回答 |
|---|---|---|
| [D 提案](../../agents/timing/policy.py#L203-L255)与[合法生成](../../agents/deployment/policy.py#L88-L128) | 首期均值。此后 `StrictP8` 用 896 维高斯评分，标准差 0.5，先保证覆盖再加可容纳的正分项。T 决策后仅保留实际换矩阵的样本 | 对同一状态，采样与确定性布局差多少？每次采纳与候选是否逐位一致？KEEP 后还剩何种证据？ |
| [D 更新](../../agents/timing/policy.py#L285-L333) | 从 $p=1$ 起每 8 个提案成块，已结算后折扣至块末，移动基线，剔除对数概率比绝对值大于 12 的样本。整块可能无更新 | 168 GS 最多闭合 20 块，最后 7 个提案在该段末未闭块。短块可能截断持有收益，也会计入下一布局的后果。须报告实际样本、跨度和跳过原因 |
| [T 经验](../../agents/timing/policy.py#L224-L284) | 从第一个非首期候选起决策，后继来自下次真实候选。预热约束针对更新。最早 $p=39$ 更新，168 GS 最多 17 次。$p\bmod168=167$ 置学习终止 | 336 GS 物理仍连续。算法截断与物理终止含义不同。需核对后继、跨界剩余价值和 D/S 版本 |
| [S 更新](../../agents/scheduling/policy.py#L93-L211) | 资源先验叠加 Masked Double DQN，每窗最多抽取 4096 个阶段，Replay 32768，足 64 时更新一次。记录派发版本 | 分开估计先验与训练贡献。阶段跨布局要核对原动作、两次掩码和版本。无线先超时时无派发，须专测空样本分支 |
| [结算](../../training/trainer.py#L274-L367)与[评价](../../training/evaluation.py#L1-L77) | 先更新 S，D/T 只接收已结清的较早窗。首个 D 块最早在 $p=9$ 结束时处理。尾结算不做优化。现有评价读取已保存布局与 S，只跑一个 GS | 不得将末次生效布局称为 D 的确定性推理结果，也不能用单窗评价 T。训练和城市需求入口上限均为 336 GS |

无线超时边界来自[截止处理](../../simulation/native/native_exact.cpp#L840-L858)调用 `finish_stage_sample`，开启采样且尚无派发记录时可能因缺失 pending 抛错。属于静态审查发现的待测分支，未观察到本轮故障。

**后续检验顺序**

1. **目标与费用。** 先选业务可解释的资源增量、往返变更规模和回收时长，按第 3 节推导可识别的价格范围。区分单次切换成本、长期持有成本和超时项。保留旧口径并行报告。不存在由 10 ms 一个偏好唯一确定两项价格的解。
2. **统一执行与观测。** 恢复同一决策前快照，先做 KEEP 对 KEEP 的确定性重放。核对请求身份、在途目的地、下一阶段掩码、已结账批次与队列守恒。固定日历、强静态、动态整链与学习方案用相同物理切换规则。连续冻结评价应逐次调用 D/T，独立报告命令和实际变化。
3. **独立辨认三项贡献。** 固定同一 S 检查 D 的候选及持有质量，含同数量换位和不同数量对照。固定候选和 S，对同状态 KEEP 与 REDEPLOY 分支做配对，之后各自继续同一策略。固定实际布局轨迹，再比较未训练带先验 S 与训练后 S。单独报告点云、检索、语音等业务的得失。
4. **可证伪的判定。** 若固定持有表现好而 $\Delta$ 小，检查是否旧布局也好、费用高或后续策略很快替换。若 $\Delta$ 经常显著为正但 T 拒绝，检查可见信息和决策。若同 S 下候选长期无增益，优先查 D。若只有先验就能取得大部分改善，必须把学习贡献单列。

按此前讨论，84 GS 的 D/S 准备期、每 8 小时一次准备期调整、随后联合学习、平均每 7 天分层抽一次 48 小时反事实，均保留为后续对照设计输入。准备期调整间隔为 4 GS，反事实平均抽样间隔为 84 GS，每条分支长 24 GS。采样需覆盖 KEEP 与采用，保存入样概率及外生请求指纹，不能按正收益择样。两分支使用同一请求流和可对齐的随机键，不能同步强制相同队列。观察到的两条需求和两套硬件仅用于开发，后续分离初始化、训练需求、资源、探索与 Replay 随机源，并留出独立的需求、硬件及联合组合。**本轮未批准这些实验预算，也未预设学习已有效。**

## 6　零 GS 复核

本轮按[环境复核说明](../ENV_FINAL_20261213/REPRODUCE.md)核对两套配置和 72 项回归。两次 `city-ready` 均为 READY、零事件。`city-review` 的三个输出与[原回执](../../runs/results/ENV_FINAL_20261213/verification.json)的 SHA256 一致。下方独立检算从快照读取每一位落点，重建容量、实际变化、持有费、切换费、惩罚时延和逐窗 Reward。对照日志保存精度，绝对误差容限 $10^{-8}$，时延用 ms，费用与回报用原单位。只读历史文件，不重新打包轨迹。

<details>
<summary>复现命令、口径与独立检算</summary>

项目根目录、Python 3.11、已有项目环境。原生检查使用现有构建，缺构建时按上方环境说明准备。重新执行请将 `local` 改成未使用目录。无需构建即可单独运行下方 Python 算术校验，输出应与 [checks.json](../../runs/results/REGIONAL_DST_MODEL_20261213/checks.json) 一致，浮点数按以上容差比较。

```powershell
$ErrorActionPreference='Stop'
$env:PYTHONUTF8='1'
$env:PYTHONDONTWRITEBYTECODE='1'
$out='runs/results/REGIONAL_DST_MODEL_20261213/local'
if (Test-Path -LiteralPath $out) { throw 'A fresh results path is required.' }
New-Item -ItemType Directory -Path $out | Out-Null
git rev-parse HEAD | Set-Content -Encoding ascii "$out/source.txt"
foreach ($key in 16043,16044) {
    python -B main.py city-ready --city-key $key --output "$out/regional_$key.json" > "$out/ready_$key.log"
    if ($LASTEXITCODE) { throw "city-ready $key" }
}
python -B main.py city-review --input runs/results/ENV_REGIONAL_20261213 --output "$out/review" > "$out/review.log"
if ($LASTEXITCODE) { throw 'city-review' }
python -B -m pytest -p no:cacheprovider -q tests/test_city_fair.py tests/test_city_profiles.py tests/test_city_bound.py tests/test_native_entry.py tests/test_city_mix.py tests/test_city_balance.py tests/native7200/test_city_demand.py tests/test_project_layout.py tests/test_regional_review.py tests/native7200/test_regional_links.py tests/test_city_coupling.py --basetemp "$out/regression"
```

下方程序只依赖标准库。可在根目录用 `python -B -` 读取下列代码。对应输入为交接提交所附快照和历史区域账本。最后一个检查只检验数学算例。

```python
from pathlib import Path
import csv, hashlib, json, math, statistics
root = Path('runs/results')
reg, final = root/'ENV_REGIONAL_20261213', root/'ENV_FINAL_20261213'
def read(p):
    return json.loads(p.read_bytes())
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
base = '71197d03f2cfa0aff4aa7d9814d7216f063037b4'
meta = read(final/'verification.json')
sources = read(reg/'review/paired.json')['source_sha256']
assert len(sources) == 44 and all(sha(reg/p) == h for p,h in sources.items())
csvfile = reg/'review/periods.csv'
assert sha(csvfile) == meta['recomputed_identical_sha256']['ENV_REGIONAL_20261213/review/periods.csv']
rows = list(csv.DictReader(csvfile.read_text(encoding='utf-8').splitlines()))
assert len(rows) == 240
arms = ['split_home','split_office','split_mixed','calendar','whole_calendar']
out = dict(source=base, new_gs=0, training=False, historical_files_checked=len(sources),
           paired_csv_sha256=sha(csvfile), window_rows=len(rows), groups={})
errors = []
for ref in meta['matched_profiles_services_plans_fixtures_and_native_artifacts']:
    key = ref['city_resource']
    snap = read(final/f'regional_{key}.json')
    cfg = snap['config']
    assert hashlib.sha256(json.dumps(cfg,sort_keys=True,separators=(',',':')).encode()).hexdigest() == ref['config_sha256']
    for case in cfg['cases']:
        group = f"d{case['seed']}_r{key}"
        mats = {k: {(i,n) for i,ns in enumerate(m) for n in ns}
                for k,m in case['hosts_by_stage'].items()}
        def used(m,field,n):
            return sum(cfg['services'][field+'_stage'][i] for i,j in m if j==n)
        def F(m):
            return sum(used(m,f,n)/cfg['profile'][f+'_node'][n]
                       for n in range(32) for f in ['ram','ssd'])/16
        block, daily = {}, {}
        for arm in arms:
            ws = [w for w in rows if w['group']==group and w['arm']==arm]
            assert [int(w['gs']) for w in ws] == list(range(1,13))
            prev = mats[ws[0]['layout']]
            scores, costs = [], []
            for w in ws:
                x = mats[w['layout']]
                assert {i for i,n in x} == set(range(28)) and len(x)==int(w['replicas'])
                assert all(used(x,f,n)<=cfg['profile'][f+'_node'][n]+1e-6
                           for f in ['ram','ssd'] for n in range(32))
                assert len(x^prev)==int(w['toggled']) and int(w['changed'])==int(x!=prev)
                n,done,bad = (int(w[k]) for k in ['n','completed','timeout'])
                assert done+bad==n and n>0
                p = (float(w['done_s'])+11.5*bad)/n
                h = .08*F(x)
                c = .04*(F(x-prev)+.25*F(prev-x))
                R = -10*p-h-c
                errors.extend(abs(float(w[k])-v) for k,v in
                              [('holding',h),('switch',c),('reward',R),('penalized_ms',1000*p)])
                scores.append(R)
                costs.append(h+c)
                prev=x
            block[arm]=(ws,scores,costs)
            daily[arm]=sum(scores)
        wc,rc,cc=block['calendar']
        wh,rh,ch=block['split_home']
        assert all([w['n'] for w in wc]==[w['n'] for w in block[a][0]] for a in arms)
        assert rc[:4]==rh[:4] and [int(w['gs']) for w in wc if int(w['changed'])]==[5,10]
        extra=sum(cc)-sum(ch)
        out['groups'][group]=dict(config_sha256=ref['config_sha256'],
            daily_R=daily, gain_vs_home_through_hours_after_08={
                h:sum(rc[:4+h//2])-sum(rh[:4+h//2]) for h in [2,4,8,10,16]},
            incremental_fees_vs_home=extra, break_even_ms_per_daytime_window=100*extra/5,
            extra_R_vs_mixed=daily['calendar']-daily['split_mixed'])
out['equal_group_mean_daily_R']={a:statistics.mean(g['daily_R'][a] for g in out['groups'].values()) for a in arms}
assert len(out['groups'])==4 and all(math.isfinite(e) and e<1e-8 for e in errors)
out['max_abs_error_ms_or_reward_units']=max(errors)
def J(t):
    return -4+1/(1+math.exp(-t))
g=(J(1e-5)-J(-1e-5))/2e-5
assert abs(g-.25)<1e-9
p, accepted, keep = .5,-3.,-4.
raw, centered = p*(1-p)*accepted, p*(1-p)*(accepted-keep)
assert raw < 0 and abs(centered-g)<1e-9
out['toy_logit_gradient']=dict(central_difference=g, accepted_only_raw=raw, keep_centered=centered)
print(json.dumps(out,indent=2,sort_keys=True))
```

</details>
