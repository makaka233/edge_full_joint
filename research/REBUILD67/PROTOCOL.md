# REBUILD67　容量边界、条件策略和评分尺度

[交接](AI_RESEARCH_REVIEW.md) · [研究起点 089b75014503eeb59a37512ae1fa96ad628cb3b5](https://github.com/makaka233/edge_full_joint/commit/089b75014503eeb59a37512ae1fa96ad628cb3b5)

范围限既有资料复核、数学推导和设计建议。无模型推理、仿真、训练或新增运行提交。后文的检查项均需独立授权才能实施。

## 1　全网容量和既有数据

由 [resource_profile.hpp](../../simulation/native/resource_profile.hpp) 的 REBUILD47_CAPACITY 分支取七类节点。由 [scenario.hpp](../../simulation/native/scenario.hpp) 取索引 I 至少 18 GiB RAM、核验 V 至少 8 GiB RAM 和 264 GiB SSD。忽略其他阶段的占用和部分 SSD 需求以建立上界。对配额 $(R,D)$ 先取核验数上界 $v_*=\min(\lfloor R/8\rfloor,\lfloor D/264\rfloor)$。任意实际 $v\le v_*$ 均有 $i+v\le v+\lfloor(R-8v)/18\rfloor$。右端随整数 $v$ 单调不减，故可代入 $v_*$。

| 节点数 | RAM / SSD，GiB | 单节点 V 上界 | 单节点 I+V 上界 |
|---:|---:|---:|---:|
| 3 | 24 / 192 | 0 | 1 |
| 6 | 32 / 256 | 0 | 1 |
| 3 | 40 / 384 | 1 | 2 |
| 4 | 16 / 384 | 1 | 1 |
| 8 | 20 / 448 | 1 | 1 |
| 4 | 24 / 640 | 2 | 2 |
| 4 | 40 / 640 | 2 | 3 |
| 全网加权和 | | 31 | 47 |

上限不依赖节点编号。对第 $j$ 张图，保持所有已选边时 $\Delta I_j+\Delta V_j\le47-I_j-V_j$。若另行要求达到 $V'_j=31$，则 $I'_j\le16$，至少要舍弃 $\max(0,I_j-16)$ 份原有索引。逐图平均至少为 $\max(0,\overline I-16)$。这里只用 31 作解释容量的参照；策略没有这个要求。

[REBUILD62 本地回传包](../../runs/results/REBUILD62/REBUILD62-analysis.zip) 执行提交 4ccf263d5eb228ba4d8f7491a39650558f8627e2，SHA-256 为 c2cf3a2d9cccd15a10abfa0194db83b063e00ebeb12d39ac9e1a381748b64a50。分别取 eval-0、eval-84、eval-168 的 slots.jsonl。用含 lane 的行数作图数，将各 block 的 placement_counts 按位置累加。零起算索引阶段为 0、3、6、9、12、15、18、20，核验阶段分别加一。

| 版本 | 图数 | 索引累计 | 核验累计 | 剩余上界合计 |
|---|---:|---:|---:|---:|
| 0 | 116 | 2505 | 2583 | 364 |
| 84 | 62 | 1323 | 1410 | 181 |
| 168 | 118 | 2540 | 2663 | 343 |

train/slots.jsonl 同口径共 5,376 张图。首次全覆盖使用的边数为 coverage 之和 347,449。每图恰有 22 次首次覆盖一个阶段，故其余 $347449-22\times5376=229177$ 次增加已有阶段副本。这个比例只描述覆盖前至刚好覆盖的区间。未恢复不存在的逐边日志。[REBUILD63 原始对照](../../runs/results/REBUILD63/fixed/) 的运行提交为 68facab86b0e1131881f58d1cbfdd10fa29f13a0，口径见[原协议](../REBUILD63/PROTOCOL.md)。

## 2　旧打分的概率关系

设 $F_m$ 为前缀中阶段 $m$ 的合法节点集合，$n_m=|F_m|$，$M=\{m:n_m>0\}$。以下讨论条件于继续加边。按 [distribution](../../agents/deployment/global_graph.py) 的计数修正，

$$
q_{mv}\propto e^{s_{mv}}/n_m,\qquad
P(m)\propto n_m^{-1}\sum_{v\in F_m}e^{s_{mv}},\qquad
P(v\mid m)=\operatorname{softmax}_{F_m}(s_m)_v .
$$

两个阶段各有两个节点，分数原来全零。只调整一组为 $(+d,-d)$，其阶段概率为 $\cosh(d)/(1+\cosh(d))$，更优节点的条件概率为 $\sigma(2d)$。代入 $d=2$ 得 79.00% 和 98.20%。这是解析例子。原策略在自由分数下也可以实现任意正联合分布，例如 $s_{mv}=\log p_m+\log p_{v|m}+\log n_m$。拟议改动的价值在于让网络分别调整这两项，不声称扩大合法动作集合。

## 3　待确认的具体参数化

沿用 [GlobalActor](../../agents/deployment/global_graph.py) 中加和后、进入 tanh 前的 16 维联合特征 $f_{mv}$，记 $e_{mv}=\tanh(f_{mv})$，已选副本数 $k_m$，全局摘要 $g$ 为原 64 维。仅对 $m\in M$ 计算阶段表示。建议共享一个 98 到 16 的仿射层 $W$，使用所有合法节点的逐维均值和最大值，以保留总体情况和少数匹配位置的信息。

$$
h_m=\tanh W\left[g,\ \operatorname{mean}_{v\in F_m}e_{mv},\
\operatorname{max}_{v\in F_m}e_{mv},\ k_m/32,\ n_m/32\right],
\qquad u_m=w_s^\top h_m,\qquad l_{mv}=w_v^\top e_{mv}.
$$

$w_v$ 指节点打分共用的一个向量，所有节点和阶段共享，不按节点编号设参数。最大值是特征池化，不用于挑选实际节点。对每个合法位置，

$$
\alpha_m=\operatorname{softmax}_{M}(u)_m,\qquad
\beta_{v\mid m}=\operatorname{softmax}_{F_m}(l_m)_v,\qquad
\pi(m,v)=(1-p)\alpha_m\beta_{v\mid m},\qquad \pi(\mathrm{END})=p .
$$

$p$ 沿用原停止头。未覆盖时禁停，全覆盖且无边时直接停止，空行跳过归一化。两个条件分布各自求和为 1，联合表连同 END 和为 1。不得在此公式外重复扣除 $\log n_m$。以 [GlobalMask](../../agents/deployment/global_mask.py) 保证可延拓性，抽样和梯度重放使用相同掩码，见[无效动作掩码研究](https://arxiv.org/abs/2006.14171)。两个输出向量置零时，有 $\alpha_m=1/|M|$ 和 $\beta_{v\mid m}=1/n_m$，保留原条件分布。零初始化会阻断首次从这些末层传至上游的梯度，第一次验末层，此后再验上游。

对一次选中 $(m,v)$ 的动作，任意可选阶段 $j$ 及合法位置 $r$ 满足

$$
\frac{\partial\log\pi(m,v)}{\partial u_j}=\mathbf1_{j=m}-\alpha_j,\qquad
\frac{\partial\log\pi(m,v)}{\partial l_{jr}}=\mathbf1_{j=m}(\mathbf1_{r=v}-\beta_{r\mid j}) .
$$

固定共享特征时，只改变节点输出向量不影响阶段边际概率。共享编码器更新仍会影响两者。两项使用同一前缀优势，按 [REBUILD66](../REBUILD66/PROTOCOL.md) 合并路径梯度，不把一次成本变成两个独立监督信号。保留原单侧、分路和总范数保护的局限，不能保证精确识别错误选边。

## 4　评分尺度只作候选

两向量维度均为 16，输入逐维在 $[-1,1]$ 内。按[原 Adam 证明](../REBUILD66/PROTOCOL.md)，固定其余条件，某输出向量的理论分差上界与其学习率成正比。仅把两个向量学习率乘五，84 步的原上界 1.209 变为约 6.047。这个数不能当作真实分差。

为何提议五倍？采用一个明确的设计参照。假设每个坐标每步偏差修正后的 Adam 方向同号且绝对值为 1，两个候选表示在各维恰好反向饱和并与权重对齐。则 $T$ 步参照分差为 $2\times16\times T\times\eta$。若希望在 84 步这个中期检查点，参照情形下某一节点能与另外 31 个等分节点的总概率相当，需要分差 $\log31$。据此得到

$$
\eta_{\mathrm{ref}}=\log(31)/(32\times84)\approx0.001278,\qquad
\eta_{\mathrm{ref}}/0.0003\approx4.26 .
$$

选择向上取整的五倍 0.0015，两个向量使用同一尺度。此时第一次更新分差最多约 0.048。中期参照分差 4.032。这是人为选取的容量参照，不要求任何节点获得 50% 概率，也不预测真实梯度、特征对齐或收敛。与直接乘五 logits 相比，分组学习率不会在相同参数下预先放大输出梯度再改变分路限幅。它仍会改变实际参数位移和以后的行为。主要风险为后期分布过早集中、稀有关键动作无法探索。没有另加温度、熵奖励、探索下限或衰减计划。

## 5　未来一次验收应能区分的现象

若获工程授权，在同批真实前缀分开看阶段分布、阶段内选址分布、自由停止率。对至少两个候选的集合，记录相对均匀分布的总变差 $\frac12\sum_i|p_i-1/n|$，位置项按阶段概率加权，报告有选择余地的样本数。按首次覆盖前后分列。记录各阶段实际副本数、资源余量、两输出的实际分差、回放误差和梯度。按图汇总后再跨图平均，避免长图支配。偏好增强可能指向错误选择，以上仅作解释。

设 $h_t$ 为已走到本期条件下该期触发风险的概率，完整走完的概率为 $\prod_{t=1}^{168}(1-h_t)$，将结清风险计入末期，忽略行政中断。无需各期独立。若各期条件风险都为 1%，两周完整概率也只有 18.48%。此为数学示意，不能把旧训练的失败频率直接当恒定条件风险。

正式判断沿用[既有验收门槛](../REBUILD57/PROTOCOL.md)和[本轮交接中的重审条件](AI_RESEARCH_REVIEW.md)。不因得到更尖锐的概率、更少的训练失败、更大副本数或更高 reward 改写目标。不自动补跑、挑版本、改环境或加入人工规则。
