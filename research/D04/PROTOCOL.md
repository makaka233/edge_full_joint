# D04　底层诊断的复核方法

2026-12-14，分支 research/d04。使用 [e3ea265d9668de7dfefd49951e71f1b3c681535d](https://github.com/makaka233/edge_full_joint/commit/e3ea265d9668de7dfefd49951e71f1b3c681535d) 的现有程序。D03 原始执行版本为 [8af6cc87d901ec63fbd44b8f75434db3a12a91f1](https://github.com/makaka233/edge_full_joint/commit/8af6cc87d901ec63fbd44b8f75434db3a12a91f1)。以下是已完成的事后诊断记录。没有修改网络、仿真、配置、训练代码或模型文件，没有优化器更新或新策略性能试验。数学提案见 [D04 交接](AI_RESEARCH_REVIEW.md)，尚待讨论。

## 1　来源和重放

在同一检出的项目根目录使用已核验的 D01 原生构建和本地 D03 存档。复查原记录可用如下命令，输出改用未占用目录。

~~~powershell
python -B main.py audit-config --build-dir runs/results/D01/build01 --output runs/results/D04/recheck01/audit.json
python -B main.py d03 --build-dir runs/results/D01/build01 --review runs/results/D03/run01 --output runs/results/D04/recheck01/review
~~~

这两条命令审计源文件与 D03 原记录。以下为基于同一源码模块的临时数值分析步骤，未新增项目命令。原始权重、诊断库由 D03 本地存档提供，若不在本机，需按 [D03 复现说明](../D03/AI_RESEARCH_REVIEW.md) 恢复。使用 CPU 单线程，Python 3.11.7、PyTorch 2.11.0、NumPy 2.4.6。核验 [D03 清单](../../runs/results/D03/run01/manifest.json) 中 121 份文件、诊断库 SHA256、原生配置登记与需求流摘要。

读 step-13-01.json、step-14-01.json 和 training.npz。调用 [D03 已有 Tape、Trial 和 checkpoint](../../comparison/d03.py)，对 7401、8402、93151 各回放两次初始化的两臂首期。调度用 D03 的 physical.dll 导出函数 load_aware，输入为原矩阵，逐臂比对完整首期字典。6 个达到边界的状态按 placement_state 原样记录。其余 6 臂不构造第二状态。物理回放只推进原首期共 46,500 秒，第二期结果读取原记录。存档 [前缀核对](../../runs/results/D04/run01/prefix_check.json) 和 [6 份完整观测](../../runs/results/D04/run01/boundaries.npz)。后者键名是训练臂标签、下划线和 PlacementState 字段名。

## 2　第一次更新为什么可精确重构

加载各初始权重，以训练模式恢复 D03 正反提案。用 D03 的 generator(i,1,s,j) 生成 1852 维标准正态，$i$ 为初始化、$s$ 为训练需求、$j=0,1$ 为决策序号。逐位核对 12 张首装和 6 张第二期提案。令 $K_b$ 为原臂两期通过点总数，$F_b=\min(K_b,240)$，$L_b=K_b-F_b$。给定状态的均值记为 $\mu$，雅可比为 $J$，$\sigma=0.5$。省略需求下标时，每一对对启动目标的贡献可拆成

$$
A=\frac{J_0^\top\epsilon_0(F_+-F_-)}{960\sigma},\qquad
B=\frac{J_0^\top\epsilon_0(L_+-L_-)}{960\sigma},\qquad
C=\frac{\sum_{b=\pm1:K_b\ge240}J_{b1}^\top b\epsilon_1 L_b}{960\sigma}.
$$

$A$ 是首装在首期的反馈，$B$ 是第二期结果传回首装的部分，$C$ 是第二次提案自身对共用参数的影响。第二状态在两臂间通常不同。首装与第二次提案的归因须区分 $B$ 和 $C$。损失梯度 $g$ 为三对贡献之和的负三分之一。

初次 Adam 的一阶、二阶矩从零开始，偏差修正后分别为 $\tilde g$ 和 $\tilde g^2$。逐参数位移为

$$
\tilde g=g\min\{1,5/(\|g\|_2+10^{-6})\},\qquad
\Delta\theta_j=-0.0003\frac{\tilde g_j}{|\tilde g_j|+10^{-8}}.
$$

为复算浮点结果，按原计算顺序对每对损失除以 3 后累积反向梯度，用原裁剪系数，先算 $(1-0.9)\tilde g$ 和 $(1-0.999)\tilde g^2$ 再作偏差修正。所有参数代入函数式前向，不写回模型。全量参数与第 1 轮检查点逐元素比较，均无差异。启用梯度与关闭梯度时注意力推理末位舍入可不同，两次最大潜变量误差均小于 $10^{-6}$，解码一致。

[decomposition.json](../../runs/results/D04/run01/decomposition.json) 中 full 为 $A+B+C$，root_score 为 $A+B$，warm_score 为 $C$，first_period_only 与 future_on_root 分别为 $A$ 和 $B$。每个反事实都从同一初始权重出发重算一次位移。单需求行保留原三分之一系数。encoder、heads、extra_bias 只保留对应参数梯度。only_common_v 仅保留 $V$ 噪声在全一方向的投影，no_common_v 只消除此投影。其他分块也基于同一原始动作与反馈，仅分解得分函数。**这些行不是新策略的仿真结果，不能相加，也不能说明哪种更新能改善服务。**

## 3　方向敏感度与无信息对照

对每个初始模型的空历史首装，设 $J_V$ 为 896 个额外位置均值对全部参数的雅可比。令 $e=\mathbf1/\sqrt{896}$，$r_i$ 是第 $i$ 行的单位指示向量，$c_j$ 是第 $j$ 列的单位指示向量。将全部敏感度分成互相正交的四块。

$$
T=\|J_V\|_F^2,\quad C_0=\|J_V^\top e\|_2^2,\quad
C_s=\sum_i\|J_V^\top r_i\|_2^2-C_0,\quad
C_n=\sum_j\|J_V^\top c_j\|_2^2-C_0,\quad
C_{sn}=T-C_0-C_s-C_n.
$$

分别有 1、27、31、837 个维度。逐一求 896 个输出的梯度范数，不用随机迹估计。独立偏置的四块理论值为 1、27、31、837，作为数值校验。若参数扰动协方差正比于单位阵，一阶输出变化的期望平方和中有 $C_0/T$ 来自整体平移。它衡量局部几何，不等同于实际 Adam 位移占比。共同单位方向相对于其余 895 个正交方向的均方根灵敏度比为 $\sqrt{895C_0/(T-C_0)}$。见 [jacobian.json](../../runs/results/D04/run01/jacobian.json)。

无信息对照只看首装得分。固定三个实际 $K_+-K_-$，用独立的 generator(404,i,q) 生成形状为 $(3,1852)$ 的标准高斯，$q=0,\ldots,63$。用该噪声替代原噪声计算 $A+B$，与结果断开对应关系。给定三个差值，该人造梯度的条件期望严格为零。用上节公式测量空历史分数和副本数变化。此为噪声敏感度试验，不代表环境提供常数反馈，更不能据此推断真实奖励的期望梯度为零。见 [null_directions.json](../../runs/results/D04/run01/null_directions.json)。

## 4　数量探索的条件概率

对 0、1、3、6、9、12 轮冷启动，generator(404,i,1000) 生成同一组 $(512,1852)$ 标准高斯。按 [ResidualPlacement](../../agents/deployment/parallel.py) 得到见证矩阵 $W$。$E(W)$ 为非见证且单独能放进剩余 RAM 和 SSD 的位置。若其中有正分，所在列优先级最高的正分可放下。反向也成立。独立噪声下 $W$ 只由 $U,\alpha,\beta$ 决定，故

$$
P(N=28\mid W,s)=\prod_{\ell\in E(W)}\Phi(-v_\ell(s)/\sigma).
$$

逐个样本验证解码是否增加副本与上述正分事件一致。用对数正态分布函数求和再还原条件概率，对 512 份 $W$ 平均，报告均值标准误。只对 $W$ 的积分使用蒙特卡洛。另仅将 $V$ 的均值平移回第 0 轮的水平，其余分数和相对差均固定。只记录解码副本数，不执行动作。见 [extra_probability.json](../../runs/results/D04/run01/extra_probability.json)。

## 5　历史长度与历史内容

- 在 6 份第一轮实际边界上分别用对应初始化的 0、1、3、12 轮权重推理。旧布局、CPU、在途、有线、相位不变。none 表示移除唯一一期历史，other 表示用另外三条训练需求的首期统计均值替代，half 表示原历史与该均值各占一半。此处对每个固定观测做敏感度分析，后续权重没有实际到达这些状态的含义。
- 另外用已公开的四条训练需求，按原 EvolvingDemand 逐期生成 168 期外生流，前 3 期逐条摘要与原记录一致。仅保留 32 × 10 计数，不向物理引擎提交请求。[需求摘要](../../runs/results/D04/run01/history_sources.json) 与 [计数](../../runs/results/D04/run01/closed_counts.npz)。
- 每条需求取第 84、96、108、120、132、144、156、168 期末，组成 32 个重叠窗口。每个初始化统一使用该初始化的第 0 轮首装、空队列、实际相位。相同模型比较 84 期与最近 12 期、最近 1 期，保留原始时间顺序。另按 7401、8402、93151、93152 循环取下一条需求同一时段，分别替换较早 83 期或只替换末期，或各取一半。reverse83 仅逆转较早 83 期。每次以原始 84 期输入的均值矩阵为参照，报告 896 位中的变化数量、改变副本数的阶段数、绝对总数差及潜变量差。
- 此处直接给冻结网络提供反事实输入，未改变在线观测校验。截短窗口同时改变了时序长度和位置嵌入，等长替换只改变内容。旧 83 期替换与末期替换的输入尺度不同。只比较实际输出变化，不作单位信息量归因。32 个窗口并非 32 条独立需求，模型从未在多期历史上学习。不能据此给窗口长度排名或宣称时延改善。[分组汇总](../../runs/results/D04/run01/history_sensitivity.json) · [逐项记录](../../runs/results/D04/run01/history_cases.json)。

## 6　定位位置变化的来源

对第 0 和 12 轮，单独取只替换旧 83 期、只替换最新一期、只保留最新一期、逆转旧 83 期四种输入。将其潜变量按 U、阶段排序、节点排序、两个排序、全部覆盖、额外分数分块，每次仅用相应分块替换参照的连续分数再解码。共 512 个条件，复核每个完整输出差与第 5 节一致。分块之间存在相互作用，变化位数不可求和，也不等价于被改变位置完全重合。[分块记录](../../runs/results/D04/run01/block_effects.json)。

六个检查点每个初始化分别考察空历史和各自第一轮实际到达的边界观测。共 12 个冷启动及 36 个边界重读，只有 6 个不同的真实边界。对每个均值矩阵记录 U 中单独满足存储的正分位、通过原判定的位数、首份覆盖使用的不同节点数。另在每个冷启动按 generator(404,i,2000) 生成 256 份 1852 维扰动，对比全部扰动与仅扰动节点排序时，相对均值改变首份节点的阶段数。平均逆序率对全部 496 对节点计算，公式为标准正态在负分差绝对值除以根号二倍标准差处的累积概率。记录的是排序与内部覆盖，不等价于最终部署变化或迁移次数。[覆盖筛选](../../runs/results/D04/run01/coverage_filter.json) · [排序与噪声](../../runs/results/D04/run01/rank_noise.json)。
