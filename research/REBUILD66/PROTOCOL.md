# REBUILD66　策略梯度、评分上界和既有记录复核

[交接](AI_RESEARCH_REVIEW.md) · [研究起点 a1172bc68c7708c68d92619358529aea6964ca12](https://github.com/makaka233/edge_full_joint/commit/a1172bc68c7708c68d92619358529aea6964ca12)

本轮为理论审查，只读历史记录和训练源程序。下列单期训练公式为候选设计。原 [global_update.py](../../training/global_update.py) 仍有两期目标和段末估计。无新增运行版本或数据。

## 一　单期代理梯度

一期以真实两小时为单位，末期含自然结清。按[已确认的时域](../REBUILD65/PROTOCOL.md)，本期计分在途数 $N(u)$ 给出 $C_t=\int N(u)\,du/880200$。这是缩放后的本期成本。停算得到下界 $L_t$。不把它们读作本期完成请求的平均时延，不把失败当作一条已结清的两周轨迹。

令 $h_{tk}$ 含当期可用信息、已构造部分图及合法动作集，$a_{tk}$ 为下一条部署边或结束。路径 $\tau_t$ 至结束共 $K_t$ 步。记 $z_{tk}=\nabla_\theta\log\pi_\theta(a_{tk}\mid h_{tk})$。在当前环境状态分布固定、能观测所有动作完整当期成本的理想问题中，对有序路径的概率乘积求导可得

$$
\nabla_\theta E[-C_t]=E\left[\sum_{k=1}^{K_t}z_{tk}(b_\phi(h_{tk})-C_t)\right].
$$

条件于到达该前缀，$\sum_a\pi_\theta(a\mid h)\nabla_\theta\log\pi_\theta(a\mid h)=0$。基线在选择前计算，Actor 中停止对其求导，估计时不能先用同一条标签拟合再回填。该推导对全体动作成立，不能在按是否成功筛选之后直接套用。不同构图顺序可到达相同矩阵，取样路径的概率足以估计期望梯度，无须穷举顺序。强制终止概率为一，梯度为零。见[策略梯度推导](https://spinningup.openai.com/en/latest/spinningup/rl_intro3.html)。

保留旧单侧规则时建议使用

$$
A_{tk}=\begin{cases}
b_\phi(h_{tk})-C_t & \text{完整当期},\\
\min(0,b_\phi(h_{tk})-L_t) & \text{只观测到下界}.
\end{cases}
$$

每批 $B=32$ 张图，分路稳健处理前，Actor 和独立 Critic 的候选损失分别为

$$
\mathcal L_{\pi}=-\frac1B\sum_t\sum_{k=1}^{K_t}\operatorname{sg}(A_{tk})\log\pi_\theta(a_{tk}\mid h_{tk}),\qquad
\mathcal L_b=\frac1B\sum_t\frac1{2K_t}\sum_{k=1}^{K_t} A_{tk}^2 .
$$

$\operatorname{sg}$ 表示停止求导。基线损失只对 $\phi$ 求导。Actor 按路径求和，除以随机路径长度会改变不同图对更新的相对贡献。基线回归按图内平均，与 Actor 目的不同。32 张图来自 8 路，路内相邻期相关。没有将它们视为 32 个独立同分布样本。

停算分支可等写为 $b-\max(b,L_t)$。因此基线会影响失败反馈的强弱和是否为零。单侧回归只要求预测不低于已知下界，不能识别缺失部分的条件均值。若完全训练后的基线普遍高于下界，仍可能漏掉重要信号。单期时域省略之后的影响，单侧估计和原有分路稳健处理也改变更新。以上实现候选不能宣称对完整两周目标无偏。

## 二　统计信用与策略分解

在理想完整问题中，定义 $V(h)=E[C_t\mid h]$ 和 $Q(h,a)=E[C_t\mid h,a]$。则 $E[A\mid h,a]=b(h)-Q(h,a)$。若 $b=V$，低于当前前缀平均成本的选择期望优势为正。它给出重复采样意义下的相对贡献。一次观测没有提供替换该边后的反事实。

单步梯度条件二阶矩对标量基线的最优解在分母非零时为

$$
b^*(h)=\frac{E[C_t\|z\|^2\mid h]}{E[\|z\|^2\mid h]} .
$$

这是将 $E[(C_t-b)^2\|z\|^2\mid h]$ 对 $b$ 求导的结果。整图还含跨步协方差。故成本预测误差、中心化残差方差、梯度方差三个量应区分。[Greensmith 等](https://www.jmlr.org/papers/v5/greensmith04a.html)给出相关方差分析。本轮未引入梯度加权训练。

对 [global_graph.py](../../agents/deployment/global_graph.py) 加边分支，令 $c$ 表示继续，$m$ 为阶段，$v$ 为节点。当前联合分布可恒等分解为

$$
\log\pi(m,v\mid h)=\log P(c\mid h)+\log P(m\mid h,c)+\log P(v\mid h,c,m).
$$

结束分支只含停止概率。三项共用同一优势时，分解后的梯度与原联合梯度相同。分开统计可以区分停止、阶段取舍和同阶段选址，无须改变实际抽样。把基线按因子分别条件化需要分别满足对应的零均值条件，并另审停算反馈的偏差。[Wu 等](https://arxiv.org/abs/1803.07246)讨论因子基线，[Tucker 等](https://proceedings.mlr.press/v80/tucker18a.html)说明实际收益需独立验证。本轮不引入多基线。

## 三　旧 Actor 选边评分的可达范围

依据 [GlobalActor](../../agents/deployment/global_graph.py)、[训练器](../../training/rebuild58.py)、[配置](../../configs/rebuild58.json)和 [PyTorch 2.11 Adam](https://github.com/pytorch/pytorch/blob/v2.11.0/torch/optim/adam.py)。以理想算术分析实际的零初始化、无权重衰减、恒定学习率情形。评分 $s_{mv}=w^\top\tanh(f_{mv})+d$，向量维数 16。取同一构图前缀的两个合法位置，有

$$
|s_{mv}-s_{ju}|\le 2\|w\|_1 .
$$

设 $g_i$ 为经过稳健合并和裁剪后送入 Adam 的某坐标梯度，$t$ 为该参数实际 Adam 步数。按 [Adam](https://arxiv.org/abs/1412.6980) 的偏差修正，取 $\beta_1=0.9,\ \beta_2=0.999$，定义

$$
a_{ti}=\frac{(1-\beta_1)\beta_1^{t-i}}{1-\beta_1^t},\qquad
b_{ti}=\frac{(1-\beta_2)\beta_2^{t-i}}{1-\beta_2^t}.
$$

对 $a_{ti}/\sqrt{b_{ti}}$ 和 $\sqrt{b_{ti}}g_i$ 应用柯西不等式，有

$$
\frac{|\sum_i a_{ti}g_i|}{\sqrt{\sum_i b_{ti}g_i^2}+\epsilon}
\le \sqrt{\sum_i a_{ti}^2/b_{ti}} .
$$

初始 $w=0$。将每步位移绝对值累加，所有坐标满足

$$
|w_{T,j}|\le U_T=0.0003\sum_{t=1}^{T}\sqrt{\sum_{i=1}^{t}a_{ti}^2/b_{ti}},\qquad D_T=32U_T .
$$

合法节点数为 $n_m$ 时，联合加边分数扣去 $\log n_m$。条件于同一阶段，该校正和公共偏置抵消。对任何一个指定合法节点，

$$
P(v\mid h,c,m)\le \frac{\exp D_T}{\exp D_T+n_m-1}.
$$

同理，阶段权重正比于合法节点上 $\exp s_{mv}$ 的算术平均。任意两个可选阶段的权重比也不超过 $\exp D_T$。跨阶段单个位置比较时需保留合法节点数校正。停止头另行计算。

按 $t=1,\ldots,T$ 对上述有限和直接求值，$T=42,84,126,168$ 得 $U_T$ 约 0.015124、0.037791、0.066732、0.100631。表见[交接](AI_RESEARCH_REVIEW.md)。逐步最坏情况未必能同时取到。早期固定概率上界不能外推为整图失败率。若改变参数化、初值、优化器、步数或学习率须重算。PPO 多轮更新增加步数，比较时应将其与裁剪本身区分。

## 四　只读复核路径

- [REBUILD62 回传包](../../runs/results/REBUILD62/REBUILD62-analysis.zip) 的执行提交为 4ccf263d5eb228ba4d8f7491a39650558f8627e2。ZIP 的 SHA-256 为 c2cf3a2d9cccd15a10abfa0194db83b063e00ebeb12d39ac9e1a381748b64a50。仅本地保存。
- 读取 train/slots.jsonl 中含 lane 的记录。用 seed、period 关联 updates.jsonl 的 samples，核对 lane 及 targets[0][0] 与 cost，绝对误差小于 0.0001。对 replicas、coverage、forced 分别求和。结束总数等于图数，自由结束为 5,252 次，覆盖后增加 128,949 条边。
- 在 missing 为假的当期，记 $x=$ cost，$y=$ empty_costs[0]。按图计算普通 Pearson 相关、均方根和总体标准差。前后策略不同，混合统计只用于描述。未用旧 advantage 替代单期优势。后 84 次更新的 2,473 个已完整当期，相关 0.116，标准差从 139.92 变为 145.24。
- 433 次 missing 与 failed 一致。只在这些图检查 $y\ge x$，其中 $x$ 为当期成本下界。共 153 次对应空图第一步单侧反馈为零。此数使用旧版一期预测回代，不能视为新策略运行结果，也不等价于原两期路径全部零优势的判定。
- 分别取 eval-0、eval-84、eval-168 目录下 slots.jsonl 中含 lane 的记录，按图平均 coverage、replicas 减 coverage、stop_at_coverage。轻量阶段占净增量的计算及 [REBUILD63 固定轨迹](../../runs/results/REBUILD63/fixed/) 见[原复核协议](../REBUILD63/PROTOCOL.md)，原执行提交 68facab86b0e1131881f58d1cbfdd10fa29f13a0。
