# REBUILD31 第五阶段 · 两周部署策略的平均时延梯度

2026-12-17 · [路线与设计记录](../../toodo.md#r31-design) · [既有完整估计](../REBUILD10/PROTOCOL.md) · [目标环境](../REBUILD30/PROTOCOL.md)

本文记录数学推导和已有结果的只读复核。第 4 节为负责人认可的 A、A 研究方向，未获实施授权。第 2、3 节给出精确结论的条件、证明及分段近似的边界。

## 1. 一次请求在多个决策期内如何记账

记 $T=168$，每个常规决策间隔为 7200 秒。只对两周计分窗内实际接纳的请求集合 $\mathcal R$ 计分。请求 $r$ 的到达与完成时刻为 $a_r,f_r$。定义 $L(s)=\sum_{r\in\mathcal R}\mathbf1\{a_r\le s<f_r\}$。令 $A(s)$ 为到时刻 $s$ 的计分在途面积。

$$
A(s)=\int_0^s L(u)\,du
=\sum_{r:f_r\le s}(f_r-a_r)
+\sum_{r:a_r\le s<f_r}(s-a_r).
$$

因此可从 [环境报告](../../simulation/native/environment.hpp) 的累计已完成时延与未完成年龄之和得到 $A$。以相邻边界差分得到 $d_t=\Delta A_t$（请求秒）和 $n_t=\Delta N_t$（实际新增计分请求数）。一个等待跨越边界的请求按实际驻留时间分摊，且只在接纳时计数一次。即使 $n_t=0$ 仍可能有 $d_t>0$。

**结清口径（方案 A）**沿用 REBUILD30 验收口径。最后一个常规动作保持到计分请求全部结清，背景业务继续竞争，计分请求数冻结。把所有尾段面积并入 $d_{T-1}$，不新增训练动作。该建议与 REBUILD10 让策略在尾段继续决策的方式有区别，训练实现尚未切换。由此

$$
D=\sum_{t=0}^{T-1}d_t=\sum_{r\in\mathcal R}(f_r-a_r),\qquad
N=\sum_{t=0}^{T-1}n_t=|\mathcal R|.
$$

评价时冻结一版策略并完整结清。按所有环境的 $\sum_iD_i/\sum_iN_i$ 报告，内部用秒，展示乘 1000 为毫秒。不同策略下忙源跳过的机会数可能不同，禁止用外生机会数替代实际计分数。中断轨迹保留未完标志，不把部分面积当终局。

<a id="reference-proof"></a>

## 2. 参考时延的定义与策略梯度定理

### 2.1 目标、样本和必要条件

设一条完整轨迹为 $\omega$，包含环境初值、外生过程、策略内部选择、实际执行和结清。$D(\omega)$ 与 $N(\omega)$ 见第 1 节。对每个待比较的策略 $\pi_\theta$，假设计分请求几乎必然结清，且

$$
A_\theta=\mathbb E_\theta[D]<\infty,\qquad
0<B_\theta=\mathbb E_\theta[N]<\infty,\qquad
J_\theta=\frac{A_\theta}{B_\theta}.
\tag{1}
$$

**统计口径。** 独立同分布地运行同一冻结策略 $m$ 次。由强大数定律，$\bar D_m\to A_\theta$、$\bar N_m\to B_\theta$ 几乎处处成立。因分母极限为正，$\sum_iD_i/\sum_iN_i\to J_\theta$ 几乎处处成立。这正是合并所有实际请求得到的平均时延。若 $N>0$ 几乎处处，则

$$
J_\theta=\mathbb E_\theta[D/N]+
\frac{\operatorname{Cov}_\theta(N,D/N)}{B_\theta}.
\tag{2}
$$

式 (2) 由 $D=N(D/N)$ 展开得到。若允许零接纳轨迹，式 (1) 仍成立，单路 $D/N$ 可能未定义。引擎在[来源忙碌时跳过请求机会](../../simulation/native/environment.hpp)，即使外生机会固定，也不能预设 $B_\theta$ 与部署无关。

### 2.2 命题一　为什么参考值取当前策略的真实平均时延

用 $\theta_0$ 表示待改进的固定策略参数，$\vartheta$ 表示待考察参数，$\lambda$ 为单位与时延相同的实数。定义期望修正成本

$$
F(\vartheta,\lambda)=\mathbb E_\vartheta[D-\lambda N]
=B_\vartheta(J_\vartheta-\lambda).
\tag{3}
$$

**命题。** 对固定 $\theta_0$，方程 $F(\theta_0,\lambda)=0$ 有且仅有一解 $\lambda_0=J_{\theta_0}$。对任意满足式 (1) 的策略，

$$
F(\vartheta,\lambda_0)-F(\theta_0,\lambda_0)
=B_\vartheta(J_\vartheta-J_{\theta_0}).
\tag{4}
$$

**证明。** 式 (3) 对 $\lambda$ 为斜率 $-B_{\theta_0}<0$ 的仿射函数。解出唯一零点并代回式 (3) 即得式 (4)。因 $B_\vartheta>0$，两侧对应的差同号。证毕。

式 (4) 同时给出两条边界。第一，负的期望修正成本严格等价于优于参考策略。第二，在任意两个候选策略之间，接纳量不同会改变差额尺度，固定参考下的成本排序不能普遍替代时延排序。单次抽样回报的符号也不能证明期望改善。

**最优值与当前值的区别。** 若全局最小值在 $\theta^\star$ 处达到，则对任意 $\theta$，$F(\theta,J_{\theta^\star})\ge0$ 且在 $\theta^\star$ 处等号成立。反过来，若 $\min_\theta F(\theta,\lambda)=0$ 且最小值达到，则 $\lambda=\min_\theta J_\theta$。两向均由式 (3) 及分母为正得到。这与 [Dinkelbach（1967）的分式规划参数化](https://pubsonline.informs.org/doi/10.1287/mnsc.13.7.492) 一致。本项目只用当前策略的零点构造局部学习方向，没有精确求解每轮全局子问题，不能沿用全局收敛结论。

### 2.3 命题二　固定参考值的偏导与原目标梯度

假设 $A_\theta,B_\theta$ 在 $\theta_0$ 可微。对式 (3) 仅就 $\vartheta$ 求偏导，固定 $\lambda_0$，得到

$$
\left.\nabla_\vartheta F(\vartheta,\lambda_0)\right|_{\vartheta=\theta_0}
=\nabla A_{\theta_0}-J_{\theta_0}\nabla B_{\theta_0}
=B_{\theta_0}\nabla J_{\theta_0}.
\tag{5}
$$

最后一步由商法则得到。由于 $B_{\theta_0}>0$，两梯度方向一致。若把参考值也跟随被求导参数变化，则 $F(\theta,J_\theta)\equiv0$，其全导数为零。因此必须区分**取值时相等**和**求导时固定**。将参考值从计算图中分离只处理求导路径，不能消除样本间的统计依赖。

### 2.4 定理　有限时域、部分观测下的实际部署路径梯度

记 $\mathcal F_t$ 为决策前完整历史生成的信息，包括此前的动作和计分增量。策略可见的 $H_t$ 为其可测函数。记 $U_t$ 为本期部署路径，包含内部随机顺序和实际二元选择。最终矩阵 $X_t$ 是路径的确定函数。给定历史和已执行路径，环境转移核不再显含 $\theta$，初值分布也与 $\theta$ 无关。末步转移包括全部自然结清。于是轨迹测度可分解为

$$
P_\theta(d\omega)=\mu(dx_0)
\prod_{t=0}^{T-1}\pi_\theta(dU_t\mid H_t)
K_t(dx_{t+1},dd_t,dn_t\mid x_{0:t},U_{0:t}).
\tag{6}
$$

这里 $x_t$ 可包含仿真器内部状态，未要求 $H_t$ 本身为马尔科夫状态。环境可将忙源、历史负载与旧请求版本的影响保留在转移中。按[现有合法生成器](../../agents/deployment/policy.py)，给定顺序 $\sigma_t$，路径概率是

$$
\pi_\theta(U_t\mid H_t)=p(\sigma_t)
\prod_{j\in\mathcal I_t}p_{\theta,tj}(u_{tj}\mid H_t,\sigma_t,u_{t,<j}).
\tag{7}
$$

$\mathcal I_t$ 是实际前缀下两个分支都物理可行的位置。单个条件概率按采取与否分别取反馈后的 $q_{tj}$ 或 $1-q_{tj}$。强制分支概率为 1，随机顺序分布与参数无关。多条路径可对应同一矩阵，对路径求期望自动计入所有顺序，无需假定 704 项相互独立。

**求导条件。** 在所讨论参数点，路径概率可微，允许将导数移入期望，所用得分与成本乘积可积，且概率为零的路径无遗漏的一阶概率质量。局部固定支持及可积导数上界是一组充分条件。当前反馈有概率截断，在边界拐点不主张经典可微性，也不以自动微分给出的单侧值替代证明。

令 $s_t=\nabla_\theta\log\pi_\theta(U_t\mid H_t)$。在上述条件下，

$$
\boxed{\displaystyle
\nabla J_\theta=\frac{1}{B_\theta}
\mathbb E_\theta\!\left[
\sum_{t=0}^{T-1}s_t\sum_{k=t}^{T-1}(d_k-J_\theta n_k)\right].}
\tag{8}
$$

**证明。** 由式 (6) 的乘积法则，对 $Y=D,N$ 分别得到 $\nabla\mathbb E_\theta[Y]=\mathbb E_\theta[Y\sum_t s_t]$。给定 $\mathcal F_t$，对路径概率求和后求导有

$$
\mathbb E_\theta[s_t\mid\mathcal F_t]
=\sum_u\nabla_\theta\pi_\theta(u\mid H_t)=\nabla_\theta 1=0 .
$$

因此任何可积且乘积可积的决策前量 $Z_t$ 都有 $\mathbb E[s_tZ_t]=0$。特别取 $Z_t=\sum_{k<t}(d_k-\lambda n_k)$，即可从每个得分项中去掉过去成本。分别代入式 (5)，令 $\theta_0=\theta$，除以 $B_\theta$，即得式 (8)。证毕。这里采用[随机计算图的似然比求导](https://arxiv.org/abs/1506.05254)与[策略梯度方法](https://papers.nips.cc/paper/1999/hash/464d828b85b0bed98e80ade0a5c43b0f-Abstract.html)，式 (8) 按本项目的有限计分窗和随机接纳分母推导。

**对 Actor 的含义。** 以成本最小化表示，$c_t(\lambda)=d_t-\lambda n_t$。以回报最大化表示，$r_t=-c_t=\lambda n_t-d_t$。后文统一使用成本记号。决策前的 Critic 基线可以从得分项中相减而不改变其期望。未来的 $n_k$ 一般受本次动作影响，不能作为同类基线删去。$\lambda$ 由目标分母决定，Critic 负责估计后续修正成本，两者职责不同。

### 2.5 命题三　首组完整交叉估计的期望

令 $m\ge2$ 条完整轨迹独立同分布，使用同一冻结策略。对第 $i$ 路定义

$$
Y_i^D=\sum_t s_{it}\sum_{k\ge t}d_{ik},\qquad
Y_i^N=\sum_t s_{it}\sum_{k\ge t}n_{ik}.
$$

由前述证明，$\mathbb E[Y_i^D]=\nabla A_\theta$，$\mathbb E[Y_i^N]=\nabla B_\theta$。用其他 $m-1$ 路完整轨迹的算术均值 $\bar D_{-i},\bar N_{-i}$ 构造

$$
\widehat g_{\rm cross}
=\frac1m\sum_i(\bar N_{-i}Y_i^D-\bar D_{-i}Y_i^N).
$$

**证明。** 系数与第 $i$ 路相互独立，故可分别拆开各乘积的期望。无需假定求和中的不同项相互独立。

$$
\mathbb E[\widehat g_{\rm cross}]
=B_\theta\nabla A_\theta-A_\theta\nabla B_\theta
=B_\theta^2\nabla J_\theta.
\tag{9}
$$

这证明原始 Actor 估计量的期望与目标梯度相差正尺度。它不保证每批都下降，也不覆盖梯度裁剪、Adam 或共享编码器上的 Critic 梯度。

**为何不用同一条轨迹先算参考再更新。** 单步决策、$N>0$ 时若令 $\widehat\lambda=D/N$，则每条样本的 $D-\widehat\lambda N$ 恒为零，即使 $J_\theta$ 随策略变化也学不到这个得分信号。停止梯度不能纠正该问题。首组采用交叉乘积，避免把有限样本比值当作无偏系数。

### 2.6 历史参考值的统计误差与方向保证

对于独立同策略完整样本，样本参考 $\widehat\lambda=\bar D/\bar N$ 在 $\bar N>0$ 时满足

$$
\widehat\lambda-J_\theta=\frac{\bar D-J_\theta\bar N}{\bar N}.
$$

右侧分子均值为零，但与分母相关，有限样本比值通常有偏。例如两种等概率轨迹 $(D,N)=(1,1),(6,2)$，单路比值期望为 $2$，合并总体目标为 $7/3$。若另有有限二阶矩，独立同策略下由中心极限定理与分母收敛得到

$$
\sqrt m(\widehat\lambda-J_\theta)
\xrightarrow{d}\mathcal N\left(0,\frac{\operatorname{Var}_\theta(D-J_\theta N)}{B_\theta^2}\right).
\tag{10}
$$

这是固定策略下的渐近陈述。若同时存在组内参数更新，整组数据混合多版策略，且并行环境通过共享更新发生依赖，不能用式 (10) 宣称上一组比值对当前版本一致或无偏。上一组总接纳量为零或仍未结清时，不能据其产生新参考。

对任意给定的 $\lambda$ 与固定 $\theta$，在当前策略的完整轨迹分布上定义 $g_\lambda=\nabla_\theta F(\theta,\lambda)$，偏导时保持 $\lambda$ 不变。由式 (5) 得

$$
\frac{g_\lambda}{B_\theta}
=\nabla J_\theta+(J_\theta-\lambda)\nabla\log B_\theta .
\tag{11}
$$

当 $\lambda>J_\theta$，最小化修正成本会额外偏向增加接纳量。反之可能偏向降低接纳量。若 $\nabla B_\theta=0$，参考误差在该点对完整期望梯度的一阶影响消失。

**推论。** 在 $\nabla J_\theta\ne0$ 时，一个保证 $-g_\lambda$ 为局部下降方向的充分条件为

$$
|\lambda-J_\theta|\,\|\nabla\log B_\theta\|<\|\nabla J_\theta\|.
\tag{12}
$$

由柯西–施瓦茨不等式，$\langle\nabla J_\theta,g_\lambda/B_\theta\rangle$ 至少为 $\|\nabla J_\theta\|(\|\nabla J_\theta\|-|\lambda-J_\theta|\,\|\nabla\log B_\theta\|)$，故严格为正。证毕。此条件只适用于完整期望方向，不给出实际训练步长、收敛率或每次更新的保证。接近驻点时，即使参考误差小也不能自动满足它。

### 2.7 固定参考下的排序反例

取两组假设数据 $(N,D)=(1000,1000)$ 与 $(900,945)$，前者平均 1 秒，后者 1.05 秒。只最小化累计时延会错选后者。取 $\lambda=1$ 时成本依次为 0、45，取偏低的 0.4 时却为 600、585。该反例用于界定式 (4) 的适用范围，与任何仿真实测无关。

## 3. 片段边界与 Critic

### 3.1 命题四　精确自举何时保留完整梯度

先固定 $\theta,\lambda$，所有片段使用同一策略在连续轨迹上采集。令 $G_t^\lambda=\sum_{k=t}^{T-1}c_k(\lambda)$、$G_T^\lambda=0$。对片段 $[a,b)$，定义精确续值 $V_b^\lambda=\mathbb E_\theta[G_b^\lambda\mid\mathcal F_b]$，终点 $T$ 已包含自然结清。对任意 $a\le t<b$，

$$
\mathbb E_\theta\left[s_t\left(\sum_{k=t}^{b-1}c_k(\lambda)+V_b^\lambda\right)\right]
=\mathbb E_\theta[s_tG_t^\lambda].
\tag{13}
$$

**证明。** $s_t$ 在片段结束时已知，故 $\mathbb E[s_tV_b^\lambda]=\mathbb E[\mathbb E[s_tG_b^\lambda\mid\mathcal F_b]]=\mathbb E[s_tG_b^\lambda]$。补上片内成本即得式 (13)。将覆盖 $[0,T)$ 的不重叠片段按各决策项求和，得到式 (11) 中的 $g_\lambda$。片段长短不一时按决策数加权合并段均值。单段只对应部分得分项，不能声称它自身无偏估计完整目标梯度。

### 3.2 单标量近似和实际 A2C

每段收集和估计时使用该段更新前的网络。令 $\tau_t$ 为剩余计分比例，仅供 Critic。保持 $\gamma=1$，以成本最小化记号定义

$$
\widehat G_t=\sum_{k=t}^{b-1}c_k(\lambda)
+\mathbf1_{\{b<T\}}\operatorname{sg}\big[V_\phi(o_b,\tau_b)\big],
\qquad
\widehat A_t=V_\phi(o_t,\tau_t)-\widehat G_t .
$$

$\operatorname{sg}$ 表示停止梯度。最后一段先结清再取零续值。Actor 最小化 $-\operatorname{sg}(\widehat A_t)\log\pi_\theta(U_t\mid H_t)$，Critic 拟合停止梯度的 $\widehat G_t$。在固定策略分布上，令边界误差 $\epsilon_b=V_\phi(o_b,\tau_b)-V_b^\lambda$，约定 $\epsilon_T=0$。代入式 (13)，并用决策前基线的零期望性质，可得本段未归一化 Actor 成本梯度的期望误差

$$
\Delta_{a:b}=\mathbb E_\theta\left[\left(\sum_{t=a}^{b-1}s_t\right)\epsilon_b\right].
\tag{14}
$$

基线误差与截断端估值误差性质不同。即使给定聚合观测的预测均值正确，该观测也未必包含完整历史中与 $s_t$ 相关的信息，式 (14) 未必为零。另由条件期望线性性，

$$
V_b^{\lambda'}-V_b^\lambda
=-(\lambda'-\lambda)\mathbb E_\theta\left[\sum_{k=b}^{T-1}n_k\mid\mathcal F_b\right].
\tag{15}
$$

因此剩余接纳量越大，同样的参考值变动对续值尺度的影响越大。这给出了组内固定参考的动机，尚不能证明按组更新参考最优。

**适用边界。** 实际方案在片段间改变策略。后续片段起点受历史版本影响，实际未来也可能由其他版本执行。式 (13) 的同策略求和条件随之失效。应分别讨论式 (11) 的参考偏差、式 (14) 的自举偏差与策略更替造成的分布差异。单纯扩大并行路数或选取 6、12 期，均不能从数学上消除这三项误差。

## 4. A、A 训练方案及待定数值设计（尚未实施）

将“组”定义为多路环境从两周起点到全部自然结清的连续运行，“片段”只定义参数更新边界。

1. **首组冻结并完成一次完整更新。** 用新环境、新网络自身的首组训练数据。沿用 REBUILD10 的独立轨迹交叉估计原理，至少两路独立同分布，收集期间参数不变。对第 $i$ 路采用其他完整轨迹的平均总时延 $\bar D_{-i}$ 和平均接纳数 $\bar N_{-i}$，用 $\bar N_{-i}\sum_{k\ge t}d_{ik}-\bar D_{-i}\sum_{k\ge t}n_{ik}$ 构造完整成本目标，再按固定正尺度归一化。独立性使未归一化 Actor 得分梯度期望为 $B_\theta^2\nabla J_\theta$。这只描述策略梯度项，不含共享 Critic 梯度、裁剪或优化器。不要将上述交叉乘积换成随机比值后仍声称精确。首组只更新一次，必须计入未来训练预算。
2. **其后每组只设置一次参考值。** 第 $q$ 组开始前计算 $\lambda_q=\sum_iD_{q-1,i}/\sum_iN_{q-1,i}$。只读上一组已完整结清的训练总量。组内所有片段使用同一常数并同步更新网络。禁止使用当段结果反算当段参考、留出评估、事后模板或未来轨迹。上一组未结清则不换参考值。首组后得到的整组比值可能混合多版策略，有限样本和策略变化均会使其偏离当前 $J_\theta$。
3. **无额外模拟或数据重用更新。** 参考只保留两个总量的统计意义，旧动作不再反向传播。每次更新后保留物理状态与历史。断点需要保存组号、片段位置、参考值、累计量、模型、优化器和随机流，避免恢复时以半组数据重新定标。
4. **第六阶段要解决的约束。** 首组交叉乘积与后续修正成本的单位不同，应让单标量 Critic 的量级衔接。以固定正请求数尺度 $K$ 为例，首组可除 $K^2$，后续每步成本除 $K$，仍需核算 $K$ 与两周请求量的关系。结合参考漂移、边界误差与训练时间选择片段长度。8 路、6 期对应每批 48 个常规动作、每组 28 次更新，12 期对应 96 个、14 次更新。首组例外。以上为候选，未获执行授权。

**判断标准。** 最终只以同一冻结策略的完整两周独立评价判断真实平均时延。训练组混合策略的均值、Critic 损失、更新次数均不可代替。若要求保留固定策略完整轨迹的精确得分梯度依据，应使用完整同策略交叉估计，并接受更低的更新频率。滞后参考方案以近似误差换取组内更新机会，尚无实测稳定性证据。

## 5. 已有数据的只读复核

来源为 [REBUILD30 交接](../REBUILD30/AI_RESEARCH_REVIEW.md) 与本地 [原始记录目录](../../runs/results/REBUILD30/paired-r1/)。使用已执行的 8 条多次切换轨迹，仅核算汇总口径。运行提交为 `84480596bb3888bead76e9af3f0a95d98297f605`。这些轨迹使用未来信息制定诊断计划，不用于训练参考值。

| 分段长度 | 单路各片等权平均 | 同期先合并八路，再对各片等权平均 | 全部面积除以全部计分数 |
|---|---:|---:|---:|
| 6 期 | 1825.36 ms | 1750.26 ms | 1740.03 ms |
| 12 期 | 1820.86 ms | 1750.02 ms | 1740.03 ms |

只取八路开头 6 期的合并面积与接纳数之比为 1080.00 ms，开头 12 期为 981.87 ms，均不能代表全程。本例中各片比值为面积除以当片接纳量，跨期未完请求使它不等于该片到达请求最终的平均时延。若各片 $n_b>0$，合并比值等于 $\sum_b(n_b/\sum_jn_j)(d_b/n_b)$。出现零接纳片段时直接累加面积和接纳数，不能丢掉该片面积。

**复核步骤**

1. 在上述本地目录读取文件名为种子后接 `-multi.jsonl` 的记录。种子从 31000000 起，步长 16，共 8 个。检查每路有 168 条常规记录、末条已结清且在途数和年龄为零，结清段不增加接纳数。
2. 每路从 $(0,0)$ 开始，取每个常规边界的累计 $(\mathrm{delay}+\mathrm{age},\mathrm{arrived})$，将第 168 个边界替换为最后结清记录。相隔 6 或 12 期取不重叠差分。
3. 分别计算表中三种汇总，单位由秒转成毫秒。八路总计 1,759,583,026.2618 请求秒、1,011,236,964 个计分请求，两种切法合并时延均为 1740.030368 ms。等权差异是同一批数据的算术结果，不能解释为训练收益或估计梯度误差的实测大小。

## 6. 现有接口与计划的差异

- [训练更新](../../training/a2c.py) 的完整比值分支拒绝非终止片段，原短段分支只累计面积，自举调用未传真实剩余比例。调整片段长度一个参数无法获得本方案。
- [轨迹采集](../../training/trajectory.py) 把在途观测和新增计分数记录与完整比值开关相连，且未完成的路会继续选择动作。若采用末布局保持，必须区分结清推进与决策采样。
- [训练入口](../../training/rollout.py) 使用静态目录构造容量检查。[网络](../../agents/deployment/model.py) 中的阶段特征、节点容量、单项容纳标记及反馈算力也需与实际环境一致。以上都是后续授权前需列明的工作，本轮均保留原样。
