# REBUILD50 · 文献核对与离线复核

2026-12-19　[返回单文件交接](AI_RESEARCH_REVIEW.md)　审查版本 d81eee7ea64e7db5ac315790a86dce04eccf288d。本轮没有更改代码、训练、重放仿真或调整线上参数。下述容量值来自本轮对话中此前完成的离线推导，本次整理时复核历史统计并汇总保留的容量结果。原始记录与[本地汇总](../../runs/results/REBUILD50/audit.json)不进 Git。

## 一、已有研究如何处理本项目遇到的问题

| 问题与原始来源 | 文献方法 | 本项目采用范围 |
|---|---|---|
| [Schroeder、Wierman、Harchol-Balter，NSDI 2006，Open Versus Closed](https://www.usenix.org/legacy/events/nsdi06/tech/full_papers/schroeder/schroeder_html/index.html) | 比较开放、闭环及部分开放的负载，响应时间与调度策略收益都会受负载模型影响 | 用外生实际请求做配对。旧版是外生机会经有限源过滤，不能逐项等同于文中每种闭环模型，也不能把旧版调度收益直接外推 |
| [Google MediaPipe 实时检测](https://developers.google.com/edge/mediapipe/solutions/vision/object_detector?tab=Python)和 [MLPerf Inference 规则，Server](https://github.com/mlcommons/inference_policies/blob/master/inference_rules.adoc) | 前者忙时可跳帧，后者使用泊松查询流 | 说明两种选择各有应用条件。选择开放式取决于本项目要比较相同需求下的部署、调度与分配。MLPerf 的尾延迟门限和吞吐目标不迁入 |
| [Poularakis 等，Joint Service Placement and Request Routing](https://arxiv.org/abs/1901.08946) | 联合考虑服务放置、请求路由、存储、算力与通信约束 | 支持全系统联合容量检查。论文目标和网络结构与本项目不同，不据此推定 18/27 或 2.5/5/10 为已验证最优参数 |
| [Mao 等，SIGCOMM 2019，Decima](https://web.mit.edu/decima/)及[作者论文章节](https://people.csail.mit.edu/hongzi/content/publications/hongzi-mao-phd-thesis.pdf#page=102) | 用相邻事件的时间间隔乘在系统内的作业数构造完成时间反馈 | 沿用面积思想。这里固定计分到达窗口并逐请求自然结清，直接用有限和积分恒等式。若除以策略决定的实际结清时长，会改变目标 |
| [Mao 等，ICLR 2019，输入驱动环境的方差降低](https://arxiv.org/abs/1807.02264) | 针对外生输入引起的高方差，推导依赖外生输入的基线 | 开放到达消除策略对分母的影响，需求和资源随机性仍存在。优先用相同外生轨迹配对评估，未批准引入额外基线或未来信息 |
| [Pavse 等，ICML 2024，STOP](https://proceedings.mlr.press/v235/pavse24a.html) | 在无界排队网络中研究不稳定动作的信用分配，用 Lyapunov 成本塑形及状态变换改善学习 | 认可学会稳定和继续优化的区别。不能由两周结清推出无限时域稳定。未引入成本塑形、辅助奖励或人为切换 |
| [Intervention-Assisted Policy Gradient，2024 技术报告](https://arxiv.org/abs/2404.04106) | 在队列过大时借助已知稳定策略干预 | 会影响谁学会了承载的归因，本项目不引入专家接管、过滤布局或控制器兜底 |
| [Mnih 等，多步 Actor-Critic](https://proceedings.mlr.press/v48/mniha16.html)、[Schulman 等，GAE](https://arxiv.org/abs/1506.02438)、[Pardo 等，时间限制](https://arxiv.org/abs/1712.00378) | 分析多步回报、估计偏差与方差、真实时域终点与训练截断的区别 | 本项目采用同步采样，四期是更新间隔。普通段末用价值，真实终点归零。没有文献证明四期、8 路或 λ=1 必然最优 |
| [van Hasselt 等，PopArt](https://arxiv.org/abs/1602.07714)及[多任务 PopArt](https://arxiv.org/abs/1809.04474) | 动态归一化价值目标并补偿输出层。多任务工作另行平衡不同任务的更新量级 | 只暂认单标量 Critic 的尺度处理。不能把各环境各自标准化后的优势直接作为等请求权重的梯度，也不复制多任务权重设计 |
| [Greensmith 等，JMLR 2004](https://www.jmlr.org/papers/v5/greensmith04a.html) | 研究策略梯度控制变量，价值预测与最小方差基线有区别 | 同时检查 Critic 原单位误差和策略梯度方差，不以价值损失下降替代策略效果 |

**对 A、A、B 的修正说明**　面积奖励有逐轨迹恒等式。四期更新是估计选择。剩余长度归一化加 PopArt 是本项目待检验的组合，不能从论文推出组合有效。若 $V=H U$，则最小化平均价值误差平方相当于对累计价值误差平方赋 $1/H^2$ 的权重。共享网络下这种加权可能改变拟合偏好。若末期有长尾，$H=1$ 时目标仍可能很大。更新 PopArt 统计量时保持原始输出只是瞬时等价，不保证 Adam 下一步等价。应在算法定型前核对新旧统计快照、输出层、优化器矩、段末目标和终态处理。

## 二、现有实测的复核步骤

在项目根目录只读使用下列本地记录。各对照均不训练、不重新选择种子。以下三批样本不能混为一次实验。

1. [REBUILD49-analysis.zip](../../runs/results/REBUILD49/REBUILD49-analysis.zip) 的 SHA256 为 a625031ceb6af45288e0c21555760ad5e9af49ec245877ab00b5b023d1dd6cc2。核对 run.json 中 source_commit、summary.json 中更新与评估数。对每线 groups.json 前四组同序号合并，逐条断言 arrived 等于 completed。记 $N=\sum arrived$、$L=\sum skipped$，报告 $L/(N+L)$ 与 $\sum delay\_s/N$。三线 updates.json 各取共同前 198 次，按 actor_clipped、critic_clipped 求和，按 centered_head_variance 总和除以 raw_head_variance 总和。仅是当前段两个输出头的跨路诊断。
2. [REBUILD47](../../runs/results/REBUILD47/) 的 eval-000、eval-084、eval-168 各取 group-001.json。匹配环境种子、全部 168 期 frame_sha 与 audit.fingerprint。使用最终 report 与最后一条 audit.marks 统计计分数、跳过数与时延。率的分母为轨迹条数乘 1209600 秒，尾段不延长任务产生窗口。
3. [REBUILD30 原始文件](../../runs/results/REBUILD30/paired-r1/) 的 manifest.json 的 SHA256 为 dfd5548386787961213e3604ace57f6b986b3ae8c00a47f68b11a8f5f0a1886a。8 种子从 31000000 到 31000112，步长 16。每种子 R0 至 R5 的最终记录核对外生指纹及 offered。每种子 15 对，共 120 对，比较真实时延与 $\sum_k(M_k/\sum_jM_j)(D_k/N_k)$，其中 $M_k$ 为外生机会数，$N_k$ 为实际接纳数，$D_k$ 为业务累计时延。例为 31000000 的 R0、R4，实际 4.195、4.005 秒，固定业务权重后 4.460、4.691 秒。取前 168 期的累计 offered 和 accepted 逐期差分，分别沿区域或业务求和，比较最大值索引，平局按原编号。窗口和布局共享轨迹，频率不是独立样本下的概率估计。

## 三、容量与结清推算的复核方法

**输入。** 使用[原容量记录的字段说明](../../tests/analyze_rebuild30.py)与[历史协议](../REBUILD30/PROTOCOL.md)。按 manifest 校验每份 bin，按阶段 × 节点读取 22×32 个字节，保持既有编号。每期 params 的前 32 项为算力，零基切片 112 至 134、134 至 156（右端不含）依次为计算量和数据量。每期以外生机会增量除以 7200 得到区域与业务速率。这里使用全部机会作为开放负载，绝不以 accepted 代替。

**分流松弛。** 每类业务按有序阶段建流，第一层从对应区域的任一接入点出发，后续从前一阶段所在节点出发，只允许到已部署节点。约束各区域业务源总流等于需求，各中间节点入流等于出流。每条流向目标节点计入阶段计算量，沿原预设路径逐跳计入输入数据量，首层还向接入点计无线输入。所有业务共享同一节点与链路预算。最小化统一容量倍率 $\rho$，使每个资源上的总需求都不超过 $\rho$ 倍实际容量。合并两周时按业务及相同工作量、数据量帧分组保留工作需求，各组共用累计资源容量，放松先后顺序。此前使用 SciPy HiGHS 双单纯形，核对原始可行性与对偶目标，容差 $10^{-6}$。未生成策略动作。

| 本地汇总标识 | 外生负载 | CPU | 有线 Gbps | 两小时缺口 / 8064 | 两周缺口 / 48 | 逐期全通过 / 48 |
|---|---:|---|---|---:|---:|---:|
| oldds | 100% | 12/18 | 1/2.5/10 | 5773 | 30 | 0 |
| oldds | 70% | 12/18 | 1/2.5/10 | 2121 | 8 | 13 |
| candds | 70% | 12/18 | 2.5/5/10 | 709 | 3 | 24 |
| balancedds | 100% | 18/27 | 2.5/5/10 | 659 | 3 | 30 |

统一缩放需求时用线性齐次性缩放 $\rho$，不等于重新生成独立泊松轨迹。两周合并和逐期通过均只说明理想分流没有排除可行性。数值没有测量时延、最优性或学习收益。新带宽量级可参考 [Cisco 多速率以太网规格](https://www.cisco.com/site/us/en/products/collateral/networking/switches/c9350-series-smart-switches/c9350-series-smart-switches-ds.html)，具体配额是仿真假设。

**尾段下界。** 对固定布局，按阶段从零递推 $B_{k,t}=[B_{k,t-1}+N_{s(k),t}w_{k,t}-7200\sum_n x_{nk}F_{n,t}]_+$。允许独占相关 CPU。末期保持最后资源帧，取 $\max_k B_{k,168}/\sum_n x_{nk}F_{n,168}$ 得到秒数下界。若从某边界起将以后相关节点的全部算力用于旧任务，累计仍不足以消化这个下界，且期间又产生至少 $2^{24}$ 个请求，则必有未完成旧请求遇到循环槽冲突。增加 0.01% 算力复核后，31000048、31000080、31000096 的 R5 仍有此风险。固定差布局保持两周不能代表实际每两小时重部署的 Agent-D。

**本地汇总字段。** groups 各行依次为轨迹数、接纳数、跳过数、跳过率、合并秒数。clipping_and_variance 依次为更新数、Actor 与 Critic 裁剪数、方差比。pairs 依次为配对数、时延低且接纳少、重加权排序反转。hotspot_mismatches 依次为区域、业务。容量表为既有推算汇总，没有逐周期求解器输出存档。
