# EXP122 Agent-D 源码、动作表达及历史资源使用审计

本文件是系统诊断的 D 分报告。没有修改 D/S/T、解码器或物理环境，没有启动训练，没有推进新增物理 GS。不能把本报告的零 GS 矩阵实验当作物理收益实验。后续同状态物理干预由主协议另行登记。

## 1. 已经确认与尚未确认

1. **D 确实学习过，不能称其没有有效梯度。** 两个成熟 EXP115 D 各有 672 次实际更新、5376 个真实采样动作。重读全部历史 DS 日志后，权重变化和同状态更新前后矩阵变化均存在。
2. **D actor 不直接观察实时 CPU/链路积压。** 实际输入是需求、物理静态属性、旧布局和已知用户计划。日志记录的实时资源快照没有送入原 actor。因而在这些输入完全相同而队列不同的状态下，D 的动作分布必然相同；是否导致当前性能差距仍需物理干预。
3. **成熟 D 的部分阶段控制已经饱和且局部动作无效。** Seed17 在预登记的三个状态中，全部 28 个阶段 CPU 偏好和冗余控制均有 `abs(tanh)>0.95`；p85、p168 中这两类共 112 个单坐标正负 0.5 扰动全部不改变矩阵。该结论是这些局部状态的表达/探索证据，不是整个可达空间的证明。
4. **高副本主要由成熟策略的 optional 控制产生，并非 decoder 强制最低副本数很高。** Seed17 三状态均值矩阵为 625/652/617 副本，其中 fractional transport 支持仅 49/41/44 个；零 latent 参考解码为 75/66/69。零 latent 不是随机初始化网络，support-only 不是建议部署政策，两者都未物理执行。
5. **部署成本差主要是持有成本，不是切换成本。** P1 相对 P4 成本差中，持有差占 Seed13 的 95.98%、Seed17 的 98.45%。因此不能把“重新部署次数多”直接当作高成本主因。
6. **尚未证实 D 动作空间不能表示 P4，尚未证实删除低使用副本必然改善时延。** P1 Seed17 平均 E2E 比 P4 低 20.78ms；额外成本可能部分购买了真实时延收益。D 的局部饱和、较高未使用比例与真实收益之间还不能画等号。

## 2. 工程身份与零 GS 协议

本轮研究起点由主报告核验为项目负责人恢复的 EXP116 源码。零 GS 运行时 Git HEAD、每个直接依赖的 SHA256、成熟模型及历史文件 SHA256 已写入 [r2 协议](../../runs/results/EXP122/d_zero_r2_protocol.json)。

成熟模型均只读：

| 模型 | 文件 SHA256 | D 参数摘要 |
|---|---|---|
| EXP115 multi seed20261113 `models/last.pt` | `657162537f6e0d59d6fb8a5953013e35f6248126f6c19baa3812a50ceb1220ad` | 见 r2 `models[0].hash`，加载后与 checkpoint 内摘要一致 |
| EXP115 multi seed20261117 `models/last.pt` | `07dc7039ff1a56c9204016019e003488fad6da21d0136fea0b45f44449b139c3` | 见 r2 `models[1].hash`，加载后与 checkpoint 内摘要一致 |

两个正式 `test.0` 需求身份固定，各取 p1、p85、p168。这里只恢复外生需求和旧矩阵，不推进事件模拟器；输入不含实时队列是能够这样重建的源码依据。六状态需求均与历史一致，p1 保存的完整输入/均值逐元素一致，六个均值候选矩阵均与历史 `candidate_matrix` 逐 bit 一致。候选矩阵不同于 T KEEP 时实际在用的矩阵，此处没有混淆两者。

每个状态：均值 1、同均值关闭 optional 的支持分解 1、零 latent 1、92 坐标分别 ±σ 共 184、32 个预登记 Gaussian 样本，共 219 次；六状态 1314 次。所有样本使用原 `case.decoder`，Gaussian RNG 为 `stable_seed('EXP122',seed,period,'D-draws')`。σ=0.5，实际 decoder 是 **link-priced**，没有替换为 cpu-only。

完整成功的 r2 用时 17.75 秒，新增物理 GS=0，新增学习更新=0，所有 1314 个矩阵均满足阶段覆盖与原 RAM/SSD 约束，没有 coverage fallback 或 inventory reroute。输出保存完整潜在动作、矩阵 hex、各阶段/节点复制数和 RAM/SSD 使用。uniform-dispatch CPU、最近访问传输等字段明确标为 **proxy**，不是 `finish_pf` 的实际结果，也不是最优值。

工程失败保留：r1 完成 Seed13 p1 的 219 次解码后，在 p85 发现原日志只在首期保存 `placement_observation`，因 KeyError 停止。r2 修正日志可用性检查，没有换状态/种子，继续要求每状态需求和候选矩阵精确复现。全轮总解码调用为 1533（r1 219+r2 1314），均为零 GS；[失败记录](../../runs/results/EXP122/d_zero_r1_failure.json)与首期产物保留。补充历史绘图功能时还出现一次 Python 括号语法错误，未读写实验结果或消耗物理预算，修正后运行成功。

r2 执行源码原样归档为 [d_zero_r2_executed.py](../../runs/results/EXP122/d_zero_r2_executed.py)，SHA256 为 `65fc3172016623395e58cb399ebde384b22cf6a4357307ea507670c344fbb677`，与 r2 协议完全一致。最终脚本仅在此基础上补充历史提取、绘图和边际诊断选样入口。

## 3. 实际 D 输入、网络与执行

源码位置：

| 项目 | 源码 | 实际设计 |
|---|---|---|
| 基础输入 | `edge_d/world.py:57 pair_features` | 每阶段—节点 19 个字段 |
| 用户计划 | `edge_d/user_lifecycle.py:84 UserPlan.summary` | 已知计划在偏移 0/1/3/6 的总人数+4区域人数，共20维；不是未来随机请求实现 |
| 最终 actor | `edge_joint/lifecycle_learning.py:11 PlannedPlacementPolicy` | 28×32×39 输入；全局8+每阶段3，共92均值 |
| 阶段聚合 | `edge_d/placement.py:48 StructuredPlacementPolicy` | 共享39→16 tanh；节点维mean/max拼32；共享32→3 |
| 全局聚合 | `edge_d/placement.py:25 PlacementPolicy.aggregate` | 全部阶段节点的39字段mean/std/max拼117，117→32 tanh→8 |
| 采样/执行 | `edge_joint/adaptive_training.py:356` 起 | 训练均值+固定σ噪声；推理均值；之后原合法 decoder |
| 调用边界 | `edge_joint/matched_service.py:159 ds_episode` | 每个8GS独立物理回合每GS重采布局，回合末更新D；T状态摘要强制不变 |

19 个基础字段包括阶段工作量、输入/输出数据、RAM/SSD需求（5），节点 CPU/RAM/SSD（3），该节点/全网/区域对该阶段需求（3），旧部署 bit、每阶段和每节点旧副本比例（3），旧布局 RAM/SSD 占用（2），服务总需求、节点总需求、全网总需求（3）。它们会改变随需求变化的输入，也包括 S 所见合法布局的结构；但没有 `sim.cpu`、`sim.wired` 的剩余工作、真实 dispatch、资源分配率或队列年龄。

源码在 `adaptive_training.py:278` 起可以抓取 `live` 和 `signal` 用于审计；`extra_signal` 初始为 None，只有 `cfg.d_observation!='original'` 才送入 actor。实际配置为 `original`，不能因为日志里有资源字段就认定 D 使用了这些字段。D 的 value baseline 会读粗粒度 `macro_state`，这不等于 actor 可据该信息改变部署。

网络共 **4779 参数**：global 4040，stage 739。阶段 head 参数共享，但每阶段的物理/需求输入不同；不能据共享参数就断言输出完全相同。节点维聚合和少量偏好标量构成结构性动作限制，具体是否排除高质量布局尚未证明。

## 4. 92 个动作实际控制什么

`edge_d/placement.py:124 decode` 采用固定随机场与潜在控制量生成完整矩阵：

- `z0,z1,z2,z3` 分别控制 locality、CPU speed、接入负载、资源 footprint 的全局优先级权重；有固定 Gaussian 排名扰动。
- `z7` 控制 fractional transport 的容量上限：`ceiling=global_lb+max(0,1-global_lb)*sigmoid(z7)+1e-5`。
- 28 个阶段各3个控制，先经过 tanh：locality、CPU preference、redundancy。前两项调整 transport priority，locality和redundancy还调整 optional 分数。
- `z4,z5,z6` 分别控制 optional 基础密度、locality偏好、阶段总工作量偏好。
- 原 `link_priced` 还从 fractional 流估计链路利用，计算平方利用代价的边际，再修正 transport priority。它使用 demand 和 route 的流量代理；不能等同于真实事件队列或 `finish_pf` CPU 分配。

LP 保证每阶段总 offered work 按节点容量进行 fractional 分配，随后取非零支持；若 RAM/SSD 超限，会按原 inventory coordination 禁止冲突坐标再求解；原 fallback MILP 选择每阶段一个合法副本。optional 分数为：

\[
o_{kn}=-3.5+z_4+(0.35+z_5)\ell_{kn}+z_6\tilde w_k
        +\eta_{kn}+\tanh(u_{k,local})\ell_{kn}+\tanh(u_{k,red}),
\]

其中 `eta` 为固定 logistic 随机场。optional 正分候选按分数排序，在 RAM/SSD 容量内逐个加入。该步骤不再按真实 S 调度和共享 CPU 执行重算可用容量。因此 **transport 支持的容量证书不是最终完整布局在学习型 S 下的性能保证**，但这不是物理环境失去 CPU 约束：后续真实模拟器仍执行原共享 CPU 规则。

本轮没有新增人工副本上限、CPU掩码或修复流程。`include_optional=False` 仅用于说明原 decoder 两部分的组成，未进入物理执行或正式比较。

## 5. 训练目标与信用数学

原周期 reward 在 `adaptive_training.py:540` 为：

\[
r_j=-10\bar L_j-C^{hold}_j-C^{switch}_j,
\quad d_j=end_j+8s.
\]

`bar L_j` 是第 j 个24秒窗口到达请求，在原评分期限 `d_j` 下的平均惩罚 E2E。`reward_net=reward_raw`，D 此处没有额外改权。

`credit_targets`（552行）按**评分截止是否晚于动作时刻**纳入信用：

\[
G_i=\sum_{j:d_j>start_i}\gamma^{j-i}r_j,\quad \gamma=0.99.
\]

所以它不是简单地只加 i 以后到达的请求；前一期尚在评分期限内的 cohort 也会进入（例如 `gamma^-1*r_(i-1)`）。这一设计照顾了跨期延迟结算，不能指控它完全丢弃前一期未完成请求。已结算/与动作无关部分也会包含在样本里，属于潜在方差问题，不自动意味着策略梯度有偏。

D 为固定方差 Gaussian score-function 梯度：

\[
z_i\sim N(\mu_\theta(s_i),0.5^2 I),\quad
A_i=G_i-V_\phi(x_i),\quad
L_D=-\frac1{8}\sum_i\gamma^i\log\pi_\theta(z_i|s_i)(A_i-b_i).
\]

`b_i` 是持久的8个位置offset，使用完当前回合后才按 `1/16` EMA 更新；它是动作无关方差控制，不是修改环境 reward。所有92个维度分享真实标量回报，但每坐标的 `(z_i-mu_i)/sigma²` 不同；正确表述是**没有显式的每副本/每阶段反事实信用**，而不是“所有坐标梯度一样”或“完全没有信用”。没有 D Replay、目标网络或通过 decoder 的可微梯度。

D 用 Adam lr=0.003，梯度 global norm clip=5；每8个采样布局更新一次。value 采用 SmoothL1 loss、Adam lr=.001。必须注意 `adaptive_training.py:140`：实际 `macro_mode='redeploy'` 时，Gate 的12→32 tanh隐藏层和策略头冻结，**仅32→1 value头共33个参数训练**。不是完整可训练 MLP critic。`macro_state` 12维包括总需求、负载、已有模拟器标志、阶段容量压力mean/max、需求变化、活跃请求积压、最大有线积压、旧复制密度、RAM/SSD峰占用和回合位置。

D 的8GS回合是显式物理终点，尾部按8秒结算；没有跨该终点的 bootstrap。源代码不支持把 EXP115 D 的真实目标描述成完整168GS连续 T 控制下的回报。这个训练分布差异已经存在；EXP117～120方向的负面证据意味着不能单凭差异就再次宣称延长持有训练必然解决问题。

## 6. 动作敏感性实测

| 种子 | 周期 | 均值复制数 | transport支持 | optional新增 | 184坐标方向中矩阵不变 | Gaussian平均Hamming | 32样本唯一矩阵 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 20261113 | 1 | 376 | 59 | 317 | 85 | 73.47 | 32 |
| 20261113 | 85 | 377 | 59 | 318 | 100 | 79.00 | 32 |
| 20261113 | 168 | 366 | 59 | 307 | 98 | 72.38 | 32 |
| 20261117 | 1 | 625 | 49 | 576 | 120 | 85.47 | 32 |
| 20261117 | 85 | 652 | 41 | 611 | 130 | 60.09 | 32 |
| 20261117 | 168 | 617 | 44 | 573 | 131 | 70.34 | 32 |

Seed13 的28个阶段 CPU 偏好全部饱和；Seed17 的28 CPU偏好和28冗余偏好全部饱和。Seed17 p85/p168所有CPU偏好和冗余偏好的单坐标±σ扰动不改变最终矩阵。与此同时，global optional z4±σ依然能够改变数十副本：例如 Seed17 p85 的652变为627/668，Seed13 p1的376变为345/411。可见“全部动作没有作用”不成立；更准确的是**部分阶段细粒度控制被压缩，宏观密度控制仍很活跃**。

六状态的 Gaussian 均值 Hamming 60～85 bits，最大单样本达153 bits。这证明训练随机布局与均值推理布局有实质位置差异，但没有检验哪一种物理结果更优，本轮不调整采样方式。

跨期候选确实变化：Seed13 p1→85 Hamming217、p1→168为230；Seed17为135、148。这里需求、旧布局输入均变，同时 decoder 自身直接读需求，不能将全部变化归因于 actor 学会了需求适应。也不能说 D 无法改变布局。

图：[单坐标改变矩阵](../../runs/results/EXP122/d_coordinate_hamming.png)、[支持分解和采样差异](../../runs/results/EXP122/d_replica_and_sampling.png)。原始矩阵与资源统计见 [r2全结果](../../runs/results/EXP122/d_zero_r2_results.json)，六个 `d_zero_r2_state_seed*_p*.json` 可单独读取。

## 7. 从真实168GS历史日志看部署资源效率

本节复用正式 P1/P4 `test.0`，相同成熟 S 和请求身份；D矩阵、部署时机均不同，所以目前差异不能直接全部归给 D。

| 种子/方法 | 平均复制数 | 从未被选的曾存在stage-node对 | 未被选副本窗口比例 | E2E ms | 持有费 | 总费 |
|---|---:|---:|---:|---:|---:|---:|
| Seed13 P1 | 378.68 | 196/650 | 60.59% | 374.5662 | 13.3321 | 13.4785 |
| Seed13 P4 | 368 | 72/368 | 53.86% | 357.0606 | 10.5890 | 10.6205 |
| Seed17 P1 | 637.97 | 251/815 | 57.87% | 332.2217 | 20.4968 | 20.6938 |
| Seed17 P4 | 356 | 24/356 | 36.17% | 352.9984 | 9.8546 | 9.8839 |

“副本窗口比例”分母为所有在用副本×24秒窗口，分子是该窗口没有任何新阶段调度选择它的暴露。统计同时保留每个stage-node的累计暴露、调度次数和被选窗口数。不同动态策略曾暴露的联合集合不同，故“从未选对数”也不能独立当作效率排名。

不能把未被选判为无价值：短窗口中备用覆盖、其他需求阶段、节点负载转移均可能赋予价值；移除副本还可能改变 S 的归一化/dueling 排序。因此这里只识别值得做边际干预的对象。

CPU记录也不支持“更多复制必然使所有节点负载更高”：Seed13 P1/P4全节点平均利用分别 .15067/.14404；最繁忙节点9在P1平均 .66896，在P4反而 .80552。Seed17平均 .23170/.23233，P1/P4节点9分别 .89676/.92511。共享CPU压力在节点之间重分布；必须结合路由/并发，而不是用总复制数推断CPU竞争。

两种子 P1−P4 总费用差分别2.857998、10.809879；持有费差2.743101、10.642210。P1更多实际切换对总差的解释份额很小。Seed13 P4同时更快更便宜；Seed17 P1更快而更贵，不能宣称P4全面胜出。

[历史逐期原始曲线](../../runs/results/EXP122/d_historical_raw_curves.png)完全保留每个真实GS；[原始统计](../../runs/results/EXP122/d_historical_usage_r2.json)含CPU/链路逐节点、逐边积压/利用，阶段调度、布局、费用、P99/截尾等。

## 8. 历史D更新是否只是空转

全部672个DS回合逐个根据 EXP115 原协议列表读取，不筛除负面样本：

| 指标 | Seed13 | Seed17 |
|---|---:|---:|
| D实际更新 / 动作样本 | 672 / 5376 | 672 / 5376 |
| 梯度超过clip=5的更新 | 660 | 612 |
| 更新前后同状态锚矩阵平均Hamming | 3.45 | 3.75 |
| 锚矩阵没有改变的更新 | 100 | 87 |
| 全程value MAE | 17.27 | 16.92 |
| 全程扣除offset后actor绝对残差 | 2.29 | 2.30 |
| 最后50更新value MAE | 14.01 | 13.05 |
| 最后50更新扣offset后actor绝对残差 | 2.18 | 1.73 |
| 首50回合原reward均值 | -4.4889 | -5.2640 |
| 末50回合原reward均值 | -3.7944 | -3.5865 |

这些事实反驳“D参数根本不动”；也提示 critic 留下较大绝对误差，位置offset承担了主要均值校正。梯度裁剪频繁不是自动故障证明：Gaussian的92维求和和回报尺度本来就可能使范数偏大。首尾训练reward改善也不是独立因果验证，外生需求和S策略在变，不能仅凭此宣称收敛。

数据：[完整逐更新、逐回合原Reward](../../runs/results/EXP122/d_training_history.json)。图：[历史学习原始曲线](../../runs/results/EXP122/d_historical_learning_raw.png)，每个8GS回合独立绘制，T训练期间留空，没有连接为虚构连续队列。

## 9. 提交给主实验的副本边际干预选样

固定规则只读取历史动态P1 p1..32：一直存在32窗、累计stage dispatch=0、p32仍存在、初始布局存在且删后仍有阶段覆盖；按节点前32窗平均CPU利用率降序、stage/node升序打破平局。之后固定副本，不用未来Reward挑选。

| 种子 | stage,node（零起始） | 历史前32窗CPU均利用 | 初始矩阵该阶段副本删前→后 | 释放RAM/SSD |
|---|---|---:|---:|---|
| 20261113 | 1,16 | .235989 | 17→16 | .3125 / .6102221 |
| 20261117 | 8,14 | .552640 | 20→19 | .1564941 / .2300646 |

主实验将使用新增 `D0_KEEP_S` 的p33/p113实际快照，两个时刻的基准矩阵均为初始D矩阵；只改变这一个bit，覆盖和RAM/SSD已检查，真实CPU容量、请求期限不变。**历史动态P1的低使用只是有偏选样线索，不等于新静态轨迹的实际过去使用，也不是删除有益的真值。** 主实验仍须检查其实际使用和边际收益。

正确输入：[d_marginal_selection_static_initial.json](../../runs/results/EXP122/d_marginal_selection_static_initial.json)，包含原/删后矩阵及身份。较早的 `d_marginal_selection.json` 是按动态P1快照准备的矩阵，已被新文件替代，保留记录但不得用于新静态分叉。本报告未执行任何删除物理干预。

## 10. 当前可证伪的后续方向

| 问题 | 证据层次 | 最小下一步 | 何时停止该方向 |
|---|---|---|---|
| 某些阶段控制局部失去作用 | 单坐标→矩阵的确定性因果已证实；收益未证实 | 先比较同静态执行下成熟D初始矩阵和P4；若D布局存在稳定劣势，再检查是否需要更灵活阶段节点控制 | 若静态D质量不差，或更细控制不带来物理收益，不能据饱和强行重构D |
| actor无实时队列反馈 | 源码信息屏蔽已证实；损失幅度未识别 | 同需求/旧布局但不同真实队列下，测试候选价值是否明显变化、现actor是否需要区分 | 若候选收益对该遗漏信息不敏感，不应为增加维度而修改输入 |
| 高持有成本中可能存在低效冗余 | 高optional/低使用已证实；冗余边际价值未识别 | 上述固定副本两状态合法单bit干预，报告请求及其他请求变化、费用和尾部 | 若删后变差或收益随负载变号，不能推导通用删除/副本限制 |
| value能力及方差控制不足 | 冻结隐藏层、残差、裁剪比例已证实；训练提升未识别 | 如前述因果实验支持D为主要来源，再仅改变critic表达做匹配样本、预算对照 | 若critic误差下降而独立物理reward不改善，不晋级 |

当前没有足够证据认定整个D可达空间无法表达高效部署；不建议仅凭92<896重构。也不重启已经停止的EXP117～120训练方向。主实验结果应决定哪一条值得进入新的算法研究。

## 11. 复现与交接

从项目根目录执行：

```powershell
# 使用新身份复现零GS解码，拒绝覆盖同名结果
python -B -m scripts.exp122_d_audit --attempt reproduce1
# 首次生成历史学习提取（已有结果时明确拒绝覆盖）
python -B -m scripts.exp122_d_audit --history-only
# 由已完成r2与历史数据重绘四张图
python -B -m scripts.exp122_d_audit --plot-only
# 首次登记新静态轨迹边际对象；已存在时拒绝改变选择
python -B -m scripts.exp122_d_audit --select-marginal
```

本报告和脚本未提交独立Git commit，交由主研究员统一提交到本轮诊断分支。模型文件前后SHA与参数digest均不变；冻结源码与资源表前后SHA一致，详细检查在r2结果。D actor、optimizer、Replay均未调用任何写回接口。没有新增best/last模型，也没有须暂停或恢复的训练进程。
