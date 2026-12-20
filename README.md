# 边缘计算仿真与部署

**[REBUILD111 · 当前部署仿真环境](research/REBUILD111/AI_RESEARCH_REVIEW.md)**　全网总量不变，重新分配节点内存和存储。32 个空节点均可放下至少一项完整业务，其中 7 个可以任选八项中的一项。使用 `training.environment.load_library()` 加载当前引擎，在项目根目录执行 `python -B -m training.deployment rebuild111` 可核对配额与部署限制。[构建与复核](research/REBUILD111/PROTOCOL.md)。

**[REBUILD110 · 子服务资源需求调整](research/REBUILD110/AI_RESEARCH_REVIEW.md)**　S1、S4、S8 的索引和核验采用较小参考库。原配额对照保留在 `python -B -m training.deployment rebuild110`。[构建与复核](research/REBUILD110/PROTOCOL.md)。

**[REBUILD68 · Agent-D 阶段取舍与节点选址](research/REBUILD68/AI_RESEARCH_REVIEW.md)**　[远端协议及结果复核](research/REBUILD68/PROTOCOL.md) · [配置](configs/rebuild68.json)。已完成 168 次更新，正式验收未通过。三版冻结均 0/8 结清，终点已产生的时延对应两周合并均值下界 8.316 秒。触发 Agent-D 整体重审条件。

**[REBUILD62 · Agent-D 首次完整学习验收](research/REBUILD62/AI_RESEARCH_REVIEW.md)**　[远端 Windows 同步、预检、启动、恢复和回传](research/REBUILD62/PROTOCOL.md)。沿用 REBUILD58 算法和 REBUILD61 的 2、4、8 Gbps 引擎。已完成 168 次更新，验收未通过。三版冻结策略各 8 条轨迹全部因持续严重积压提前停止，无法计算完整两周时延。

**[REBUILD60 · 高效连续时间引擎与全网验收](research/REBUILD60/AI_RESEARCH_REVIEW.md)**　[独立构建、测试和复现协议](research/REBUILD60/PROTOCOL.md) · [分配与虚拟时间推导](research/REBUILD59/PROTOCOL.md)。验收已结束，积压仿真提速。短窗新 CPU 分配慢于均分，两周动态诊断仅 3 组完整配对，均未达 5%。REBUILD58 部署验收由负责人停止，REBUILD60 未训练。

**[REBUILD58 · 开放环境全局部署与同步 A2C](research/REBUILD58/AI_RESEARCH_REVIEW.md)**　[构建、复核、首次验收与恢复](research/REBUILD58/PROTOCOL.md) · [配置](configs/rebuild58.json)。全局选边生成一张合法矩阵，真实计分面积奖励，八路四步更新。使用 `python -B -m training.deployment rebuild58 status` 只读查询本轮本机进展。新旧引擎、断点及部署策略互不混用。

**[REBUILD49 · Windows 三种子并行长训](research/REBUILD49/AI_RESEARCH_REVIEW.md)**　[拉取、运行、恢复与回传](research/REBUILD49/REPRODUCTION.md) · [配置](configs/rebuild49.json)。使用修正后的 REBUILD48 策略，每个种子各 1008 次更新，七版冻结评估。入口为 `python -B -m training.deployment remote49 check --jobs 3`。本机离线检查通过，真实训练由负责人在服务器启动。

**[REBUILD48 · Agent-D 匹配策略与回报修正](research/REBUILD48/AI_RESEARCH_REVIEW.md)**　[算法定义](research/REBUILD48/DESIGN.md) · [工程复核与运行说明](research/REBUILD48/PROTOCOL.md) · [配置](configs/rebuild48.json)。本机完成 156 次更新后按要求停止。重放修正已通过离线复核，未完成冻结评估，原断点已清理。

**[REBUILD47 · Agent-D 新配额首轮训练](research/REBUILD47/AI_RESEARCH_REVIEW.md)**　[运行与恢复](research/REBUILD47/PROTOCOL.md) · [配置](configs/rebuild47.json)。已完成 168 次更新和三版冻结评估，终版合并时延 5.810 秒。[验收记录](toodo.md)保留了学习结果和选址问题。其余对照及诊断已取消。

**[REBUILD46 · Agent-D 算法定稿](research/REBUILD46/AI_RESEARCH_REVIEW.md)**　[设计与接口审查](research/REBUILD46/DESIGN.md) · [待批准的首次验收方案](research/REBUILD46/PROTOCOL.md)。联合添加与结束、分支回报校正、四期真实回报三项已确认。尚未修改运行版。

**[REBUILD45 · Agent-D 整体重构设计](research/REBUILD45/AI_RESEARCH_REVIEW.md)**　[联合部署决策与梯度推导](research/REBUILD45/AGENT_D.md) · [复核和验收建议](research/REBUILD45/PROTOCOL.md)。REBUILD44 配额已认可。新策略与训练估计器为设计提案，未修改运行版或启动实验。

**[REBUILD44 · 放宽全网部署约束](research/REBUILD44/AI_RESEARCH_REVIEW.md)**　[七档配额和定量依据](research/REBUILD44/SYSTEM_CAPACITY.md) · [复核说明](research/REBUILD44/PROTOCOL.md)。候选使索引与核验的联合副本上限从 36 提至 47。仅完成理论核算，未修改环境或运行实验。

**[REBUILD43 · Agent-D 动作与学习信号审查](research/REBUILD43/AI_RESEARCH_REVIEW.md)**　[策略表达和内部梯度](research/REBUILD43/ACTOR_REVIEW.md) · [全网容量与配对记录](research/REBUILD43/PROTOCOL.md)。已证明现有构造器覆盖全部合法矩阵，核查副本分布与学习信号。仅研究文档，未改动算法或运行实验。

**[REBUILD42 · Agent-D 优化目标与时间影响](research/REBUILD42/AI_RESEARCH_REVIEW.md)**　[数学推导](research/REBUILD42/DECISION_MODEL.md) · [离线复核](research/REBUILD42/PROTOCOL.md)。已核查 REBUILD30 的连续切换记录与 REBUILD41 的部分训练回传。保留两周合并时延，区分当期部署、后续影响和价值估计误差。本轮无代码或实验变更，以下保留各轮当时的记录。

**[REBUILD41 · Windows 服务器并行长训](research/REBUILD41/REPRODUCTION.md)**　[交接](research/REBUILD41/AI_RESEARCH_REVIEW.md) · [验收协议](research/REBUILD41/PROTOCOL.md)。三个独立种子各从零训练 1008 次更新。引擎与 R0 随分支提供。先运行 `python -B -m training.deployment remote check --jobs 3`。仅需回传 `REBUILD41-analysis.zip`。工程已核验，真实训练待负责人启动。

**[REBUILD40 · Agent-D 大规模训练前研究](research/REBUILD40/AI_RESEARCH_REVIEW.md)**　复核冻结策略行为、结清段稳定性和长训成本。当前提案尚未实施，最近可运行版本为 REBUILD39。

**[REBUILD39 · 阶段独立评分与短段同步 A2C](research/REBUILD39/AI_RESEARCH_REVIEW.md)**　首次学习筛查通过，终版时延仍为固定 R0 的 2.87 倍。[执行与接手](research/REBUILD39/REPRODUCTION.md) · [判据](research/REBUILD39/PROTOCOL.md)。下文保留各轮当时的记录。

**[REBUILD38 · Agent-D 阶段选择与位置表达能力](research/REBUILD38/AI_RESEARCH_REVIEW.md)**　第二阶段三项训练选择已确认。第三阶段给出评分末层候选，尚未实施。

**[REBUILD37 · Agent-D 训练算法与更新频率](research/REBUILD37/AI_RESEARCH_REVIEW.md)**　在线参考时延、短段同步 A2C 与优势估计候选方案。仅理论研究，尚未实施。

**[REBUILD36 · Agent-D 决策时间尺度与跨期信用分配](research/REBUILD36/AI_RESEARCH_REVIEW.md)**　两周统计目标与短步训练估计的理论推导。当前可运行版本 REBUILD35 已停训。本轮仅文档。

**[REBUILD35 · Agent-D 工程重构与首次学习验收](research/REBUILD35/AI_RESEARCH_REVIEW.md)**　按 [REBUILD34 设计](research/REBUILD34/AI_RESEARCH_REVIEW.md)实现逐列部署图、完整回报和单遍路径 PPO。新配置及运行说明见[复现记录](research/REBUILD35/REPRODUCTION.md)。下文保留历史版本用法。

[研究目标和引擎基准](research/REBUILD02/AI_RESEARCH_REVIEW.md) · [研究记录](toodo.md) · [环境验收](research/REBUILD03/AI_RESEARCH_REVIEW.md) · [部署验收](research/REBUILD04/AI_RESEARCH_REVIEW.md)

现有连续时间离散事件环境含 32 节点、104 条有向链路、8 类服务、22 个阶段。Agent-D 在首次请求前及每 7200 秒的决策边界提交完整布局。CPU、无线和有线分配器及固定调度规则不变。未实现 Agent-T。

## REBUILD32 · Agent-D 联合图网络与两周学习验收

[工程与学习报告](research/REBUILD32/AI_RESEARCH_REVIEW.md) · [运行协议与单次部署](research/REBUILD32/PROTOCOL.md) · [配置](configs/rebuild32.json) · [网络](agents/deployment/joint.py) · [训练目标](training/joint_update.py) · [离线复核](tests/analyze_rebuild32.py)

新部署网络读取每路当前资源和预设有向路由，在物理图、服务链与部署位置之间传递消息，按原条件生成器输出一张合法矩阵。单标量 Critic 单独接收参考时延和剩余计分比例。每两小时部署一次，首组 8 路完整更新，随后每 12 期同步更新一次。入口沿用 `python -B -m training.deployment`，需显式指定 `--config configs/rebuild32.json` 及本轮构建。未更改旧版默认配置。

工程验收与 29 次正式更新已完成。8 对留出环境的合并时延从 6265.71 降至 6227.66 ms，改善 0.61%，4 对改善、4 对恶化。终点 Critic 的完整剩余成本预测误差高于零预测。当前证据不支持已稳定学会优质部署的结论。运行提交 [ffa62f8f2bc5caaa0d04d144211e244f5f662633](https://github.com/makaka233/edge_full_joint/commit/ffa62f8f2bc5caaa0d04d144211e244f5f662633)。

## REBUILD30 · 14 天随机资源与连续重部署

[验收报告](research/REBUILD30/AI_RESEARCH_REVIEW.md) · [冻结协议与复现](research/REBUILD30/PROTOCOL.md) · [资源参数](simulation/native/resource_profile.hpp) · [验收脚本](tests/verify_rebuild30.py) · [离线复核](tests/analyze_rebuild30.py)

8 个环境、64 条连续轨迹、10752 个计分期全部结清。逐环境最强固定布局合并时延 1967.96 ms，至多一次切换 1822.86 ms，多次切换 1740.03 ms。两种计划均使用未来固定记录作诊断后独立重放。时延仍偏高，阶段间传输占主要部分。随机资源和 REBUILD29 需求仅在验收构建中启用，正式环境与智能体保持原配置，未训练。

## REBUILD29 · 多业务相关跨区需求

[验收报告](research/REBUILD29/AI_RESEARCH_REVIEW.md) · [冻结协议与复现](research/REBUILD29/PROTOCOL.md) · [验收脚本](tests/verify_rebuild29.py) · [离线复核](tests/analyze_rebuild29.py)

八条自然周、六张布局共 5922 期，全部结清。14 次长期事件的同类业务跨区转移均值为 30.21%。七个断点中两周切换获益，事后择优相对逐周最强固定合并改善 2.64%，原四张布局为 1.31%。候选仅在验收构建启用，未训练，正式环境保持 REBUILD25。

## REBUILD28 · 六变量联合需求与周内重部署

[验收报告](research/REBUILD28/AI_RESEARCH_REVIEW.md) · [冻结协议与复现](research/REBUILD28/PROTOCOL.md) · [验收脚本](tests/verify_rebuild28.py) · [离线复核](tests/analyze_rebuild28.py)

八条自然周、四张全网布局共计 3908 期，全部结清。21 次切换中一次满足持续改善判据，事后择优路径较逐周最强固定合并改善 0.311%。长期事件前后的区域和业务份额平均转移 8.27% 和 13.46%。候选需求只在验收构建启用，正式环境仍沿用 REBUILD25。

## REBUILD27 · 全网需求强度与异构性

[验收报告](research/REBUILD27/AI_RESEARCH_REVIEW.md) · [协议与复现](research/REBUILD27/PROTOCOL.md) · [配对验收](tests/verify_rebuild27.py) · [离线复核](tests/analyze_rebuild27.py)

正式环境沿用 REBUILD25。两种新增需求仅在验收构建启用。增强需求后，四个受验固定布局均无法在所有周内保持 5% 以内的可改善空间。与逐周最强固定相比，事后选择第 72 小时的保持或切换路径，A、B 汇总分别改善 0.94% 和 0.80%。没有训练或修改智能体。

## REBUILD25 · 全系统参数验收

[整套参数](research/REBUILD24/SYSTEM_PARAMETERS.md) · [验收结论](research/REBUILD25/AI_RESEARCH_REVIEW.md) · [协议与复现](research/REBUILD25/PROTOCOL.md) · [验收脚本](tests/verify_rebuild25.py) · [离线复核](tests/analyze_rebuild25.py)

本分支采用视觉与空间感知目录和 1、2.5、10 Gbit/s 网络。原路径不变，路径时间由新带宽计算。新旧存档不兼容。正式构建保留固定调度和原分配器。验收专用构建另有全网对照，断点与正式版隔离。原训练权重和按旧目录编写的验收用例请配合其对应历史版本使用。

164 条轨迹均已结清。16 条固定布局自然周的合计平均时延 529.54 ms，有线占 44.37%。12 次切换均未达到持续改善判据，原有线规则在 64 组配对中均慢于均分。当前分支为已验收的研究候选，尚未定为长期训练基准。

## REBUILD14 · 多业务交叉资源竞争

[研究交接](research/REBUILD14/AI_RESEARCH_REVIEW.md) · [冻结协议与复现](research/REBUILD14/PROTOCOL.md) · [验收脚本](tests/verify_rebuild14.py) · [离线复核](tests/analyze_rebuild14.py)

全网资源总量不变，调整部分节点和 S5、S6、S7 核心阶段的部署需求。六张矩阵中，16 条日轨迹有 7 条前后最快布局发生变化。80 次真实切换有 7 次降低全天时延，最大后 16 小时收益为 1.31%，未达到 5% 的持续收益标准。两条自然周逐段事后选优仅比最强固定布局快 0.022 ms。旧版断点与新引擎隔离。未训练。完整本地记录可用 `python -B tests/analyze_rebuild14.py` 复核。

## REBUILD13 · 通用部署与局部部署真实时延验证

[研究交接](research/REBUILD13/AI_RESEARCH_REVIEW.md) · [协议和复现](research/REBUILD13/PROTOCOL.md)

复用 REBUILD12 的引擎和轨迹，比较 C、C7、C6 和 CU。CU 与 C 相差 6 个二元位置，两条自然周合并时延从 159.89 降到 146.34 ms。C6 和 C7 在 4 条日轨迹上发生排名反转，CU 在全部 360 个两小时区间仍然领先。第 8 小时从 CU 出发的 48 次切换均使全天均值上升。结果只覆盖四张固定矩阵和已有情景。未修改环境或训练智能体。

## REBUILD12 · 需求变化与重新部署收益

[研究交接](research/REBUILD12/AI_RESEARCH_REVIEW.md) · [参数与配对协议](research/REBUILD12/PROTOCOL.md) · [离线复核](tests/analyze_rebuild12.py)

调整部分服务数据量和既有需求过程的参数，保持物理规则、资源表、固定 S 与分配器。两条 S7 增长轨迹中，保持 C 的区间时延上升 11.17% 和 16.07%。从同一状态换到其他四张矩阵的 64 次比较均未改善全天时延。C 在两个自然周的 168 个两小时区间均领先。动态部署价值验收未通过，尚不能由五张矩阵推断所有合法部署的表现。未训练。新旧存档隔离，有完整本地结果时可用 `python -B tests/analyze_rebuild12.py` 复核。

## REBUILD11 · 动态部署价值验证

[研究交接](research/REBUILD11/AI_RESEARCH_REVIEW.md) · [配对协议](research/REBUILD11/PROTOCOL.md) · [离线复核](tests/analyze_rebuild11.py)

五张固定布局中，C 的两条七天轨迹合并平均时延为 155.14 ms，低于 base 的 169.71 ms。12 条日轨迹从第 8 小时的共同状态切换，48 个分支均未优于保持 C。结果支持优化部署质量，尚未证明长期变化后需要重新部署。复用 REBUILD10 引擎和固定 S，未训练智能体。已有本地记录时用 `python -B tests/analyze_rebuild11.py` 复核。

## REBUILD10 · 部署学习与按请求平均的时延目标

[研究交接](research/REBUILD10/AI_RESEARCH_REVIEW.md) · [数学定义、构建与复核](research/REBUILD10/PROTOCOL.md) · [本轮配置](configs/rebuild10.json)

同一组 24 对留出轨迹的平均请求完成时延由初始 886.95 ms 降至第 16 次更新的 531.03 ms，第 32 次回升至 660.25 ms。终点比初始低 25.56%，18 对改善。短窗已有收益，稳定改进、跨期估值及长期决策尚未通过验收。

沿用 REBUILD09 的有限需求源环境和固定 S。每条轨迹自然结清，按实际请求总数汇总。每批八条独立轨迹用于交叉估计，Actor 使用标准单标量 Critic 基线。新增历史平均在途数，剩余计分比例只进入 Critic。REBUILD10 观测长 13160，原 7016 个数值位置保留。旧版配置继续使用原接口和相应版本的二进制文件。

本轮复用 `python -B -m training.deployment`，指定 `--config configs/rebuild10.json`，使用 `runs/results/REBUILD10/engine.dll`。历史各轮入口、默认配置、存档和权重以当轮版本为准。保留本地完整结果时，执行 `python -B tests/verify_rebuild10.py` 离线核对动作、目标和配对结果，无需重新运行环境。

## REBUILD09 · 有限需求源与部署时延验证

[研究交接](research/REBUILD09/AI_RESEARCH_REVIEW.md) · [构建、验证与结果口径](research/REBUILD09/PROTOCOL.md) · [验收脚本](tests/verify_rebuild09.py)

每个来源最多一个在途请求。比较策略时固定外生条件，统计实际产生并结清的全部计分请求。场景参数与旧版不同，旧模型、布局和存档不可直接沿用。原有命令行、DLL 接口和固定 S 保留。历史各轮的构建与运行说明适用于对应版本。

8 张固定布局 × 4 个需求种子均完成四小时计分和自然结清。只减少 S7 第 19 阶段的副本时，全网均值从 167.71 到 176.53 再到 312.03 ms。多瓶颈布局的全网均值为 2.62 s，其中 S2 均值为 13.14 s。该轮仅验证环境，训练成本与实际请求数的关系见 REBUILD10。

已保留本地结果时，以下命令只读核验，不推进仿真。

```powershell
python -B tests/verify_rebuild09.py verify runs/results/REBUILD09/paired-r1
```

## REBUILD08 · 分离整体部署倾向与相对评分

[研究交接](research/REBUILD08/AI_RESEARCH_REVIEW.md) · [使用和复核](research/REBUILD08/PROTOCOL.md) · [配置](configs/rebuild08.json)

原 `training.deployment` 入口指定 `--config configs/rebuild08.json`，引擎和结果在 `runs/results/REBUILD08/`。通过一个可学习标量控制可容纳位置的平均评分，保留阶段间和节点间的分差。继续使用单矩阵抽样和原物理环境。部署器自动从权重识别评分方式。省略配置仍沿用旧版入口，复现时须显式选择本轮。

对本地运行使用 `python -B -m tests.verify_rebuild06 train-r1 eval-init eval-last --center` 和 `python -B -m tests.verify_rebuild07 --center` 进行离线核验。

本轮训练、评估共 320 个常规周期都没有全选或新增 CPU 硬缺口。冻结留出时延由初始 151.22 ms 升至 155.86 ms。该版本作为防止全选的研究对照，尚未通过低时延学习验收。

## REBUILD07 · 单矩阵抽样与独立阶段偏置

[研究交接与局限](research/REBUILD07/AI_RESEARCH_REVIEW.md) · [复现与核验](research/REBUILD07/PROTOCOL.md) · [配置](configs/rebuild07.json)

训练、评估和单次部署均在原命令中指定 `--config configs/rebuild07.json`，引擎与结果目录为 `runs/results/REBUILD07/`。省略该参数会使用 REBUILD06 配置。每个决策只执行一张合法矩阵。新增阶段偏置从零学习。抽样规则根据同阶段已选择的节点算力调整后续概率，其效果需与训练贡献分开报告。

对已保存的本地快照使用 `python -B -m tests.verify_rebuild06 train-r1 eval-init eval-last --feedback` 复核实际动作和回报，再用 `python -B -m tests.verify_rebuild07` 检查各前缀的误差界、算力缺口、部署一致性与两组冻结评估。

两版均完成 24 条短窗评价，平均时延由 152.20 ms 降至 143.83 ms。第 14 版在 48 个常规决策中接受了所有自由位置，不能将改善解读为按需选址能力已经通过验收。

## REBUILD06 · 连续训练、评估与部署

[交接与实测结果](research/REBUILD06/AI_RESEARCH_REVIEW.md) · [使用和复现](research/REBUILD06/PROTOCOL.md) · [上轮积压诊断](research/REBUILD05/AI_RESEARCH_REVIEW.md)

从项目根目录执行 `python -B -m training.deployment --help`。运行前将已验收或新构建的引擎放在 `runs/results/REBUILD06/engine.dll`。每个运行名使用独立子目录，原始结果和权重留在本地。

| 入口 | 使用方式 |
|---|---|
| `train` | [短窗](configs/rebuild06.json)全程结清后更新，[七天配置](configs/rebuild06_week.json)连续分段。通过 `--until-update`、`--until-boundary` 或 `--seconds` 限制运行 |
| `evaluate` | 用 `--weights` 加载冻结权重，独立于训练需求。全部窗口结清后才报告按请求汇总的均值 |
| `--verify` 和 `--resume` | 在训练或评估子命令中核对本地可信断点或继续原运行 |
| `deploy` | 从一个有效边界的 NPZ 观测生成一张合法矩阵。连续执行用 [Deployer.act](agents/deployment/inference.py) 保持随机流 |

正式策略保留随机顺序和条件采样。单次决策不重抽、不修复。覆盖与 RAM、SSD 可行性由解码器保证。**本轮检查点仍出现严重积压，未通过稳定运行验收。** 16 个短窗内第 7 版与第 14 版平均请求时延分别为 19.14 秒和 27.15 秒。

## REBUILD04 · 一次同步更新

从项目根目录按[复现协议](research/REBUILD04/PROTOCOL.md)构建 DLL 并运行测试。部署训练使用同一原生环境。入口 `python -B -m training.deployment` 仅运行两条轨迹各 12 步，最多更新一次。计分窗为 84 个常规周期，首批结束时不报告最终平均时延。只用 `--verify` 可复核已有断点，不推进仿真。

| 模块 | 职责 |
|---|---|
| [observation.py](agents/deployment/observation.py) 与 [model.py](agents/deployment/model.py) | 有效历史、两层有向消息传递、共享编码及独立 Actor 和 Critic |
| [feasibility.py](agents/deployment/feasibility.py) 与 [policy.py](agents/deployment/policy.py) | 剩余覆盖可行性、条件采样与确定性决策 |
| [environment.py](training/environment.py) | 绑定原有动态库和只读场景接口 |
| [a2c.py](training/a2c.py) 与 [deployment.py](training/deployment.py) | 多步成本、同步更新、限步运行与检查点 |
| [deployment.json](configs/deployment.json) | 固定首批种子和参数 |

## REBUILD03 · 仿真引擎

| 源文件 | 责任 |
|---|---|
| [scenario.hpp](simulation/native/scenario.hpp) | 目录、节点容量、原有拓扑与预设路径 |
| [native_exact.cpp](simulation/native/native_exact.cpp) | 物理引擎、布局校验、固定 S 与原命令行入口 |
| [demand.hpp](simulation/native/demand.hpp) | 区域需求演化、用户身份与设备、连续时间到达 |
| [environment.hpp](simulation/native/environment.hpp) | 周期推进、历史观测、时延核算和恢复 |
| [native_api.cpp](simulation/native/native_api.cpp) | 原引擎底层接口和 REBUILD03 环境动态库接口 |

### Windows 环境单独复现

在项目根目录执行。需要 Zig 0.13.0 或可用的 C++17 工具链。Python 仅用于从外部检验 DLL，使用标准库。下列命令使用项目机器上已有的 Zig。其他机器可将 `$zig` 改为本地可执行文件路径。每个目标只编译列出的单个翻译单元。

```powershell
$res = "runs/results/REBUILD03"
New-Item -ItemType Directory -Path $res -Force
$zig = ".\runs\results\NATIVE_7200S_WINDOWS\toolchain\ziglang\zig.exe"
$env:ZIG_LOCAL_CACHE_DIR = "$PWD/$res/zig-local"
$env:ZIG_GLOBAL_CACHE_DIR = "$PWD/$res/zig-global"
& $zig c++ -std=c++17 -O2 simulation/native/native_exact.cpp -o "$res/engine.exe"
& $zig c++ -std=c++17 -O2 -shared simulation/native/native_api.cpp -o "$res/engine.dll"
& $zig c++ -std=c++17 -O2 tests/rebuild03.cpp -o "$res/verify.exe"
& "$res/verify.exe" $res
python -B tests/test_rebuild03_dll.py $res
& "$res/engine.exe" --periods 1 --seed 17 --matrix "$res/reference.bin" --out "$res/example-seed17.jsonl"
```

验收程序从研究记录 3.8 的静态算例生成 `reference.bin`。它仅用于验证环境。实际部署由外部提交，程序不会替调用方选取首装。布局为 704 个连续字节，按阶段再按节点排列，每个字节只能为 0 或 1。二值、覆盖、RAM、SSD 校验全部通过后才替换旧布局。

## 运行与计分

- 生成模式用 `--periods M` 指定纳入计分的前 M 个两小时周期。`--matrix` 提供单张外部固定布局。每个边界及最终结清时写一行 JSON。未结清时 `mean_s` 为 `null`。跨轨迹用完成时延总和除以总请求数。
- 达到计分窗口后保持正常到达和决策，直至原批次完成。命令行 `--tail-periods` 指定额外允许推进的周期数，默认 1，取 0 可核验预算耗尽。退出码 4 表示仍未结清，同时保存 `输出文件.state` 和 `输出文件.state.demand`。用相同种子、窗口和布局，指定 `--resume 原输出文件.state` 和新的 `--out` 继续。
- 原有限输入模式使用 `--in`、`--matrix`、`--end` 和 `--out`。输入行为小端 `double t, int64 id, int64 user, int32 access, int32 service`，编号连续从零开始并限制在 int32 输出范围内。输出仍为逐行 13 字节的 `int32 id, uint8 status, double finish`。该模式排空给定请求，仅供有限输入核验。
- 旧 A/B 整表布局、28 行矩阵、旧检查点与旧接口调用约定不兼容。历史回归输入仍保留在 `tests/fixtures/`。旧版复现使用 REBUILD02 的 Git 版本。

## 在线动态库接口

调用者持有 `rebuild03_create(uint64_t seed, int periods)` 返回的不透明指针，失败返回空指针。所有环境函数使用 C 调用约定，首个参数为该指针。不得与低层 `fast_*` 句柄混用。

| 函数及其余参数 | 约定 |
|---|---|
| `rebuild03_observe(double* out, size_t length)` | 长度 7016。返回有效历史段数 0～24，失败为负。仅在未终止的决策边界读取 |
| `rebuild03_step(const uint8_t* matrix, size_t bytes)` | 长度 704。返回 0 表示下一边界仍需决策，1 表示计分已结清，−1 表示矩阵或句柄不合法，−2 表示执行失败 |
| `rebuild03_report(double* out, size_t length)` | 长度 7，依次为秒时刻、计分到达数、完成数、未完成数、完成时延和、未完成年龄和、最终均值。未结清均值为 NaN。返回 0、1 或负值分别表示未终止、结清或错误 |
| `rebuild03_save(const char* path)`、`rebuild03_restore(const char* path)` | 在未终止边界保存，使用同一种子及窗口的新句柄恢复，成功返回 0。两个存档文件须配对保留 |
| `rebuild03_destroy()` | 释放句柄，返回 void |

观测从第 0 项起依次为 6144 个实际到达率、704 个旧布局值、32 个节点 CPU 工作秒数、32 个在途目标计算工作秒数、104 个链路当前跳工作秒数。到达率按最近 15 分钟在前、接入点 0～31、服务 0～7 排列，最多保留 6 小时。缺失历史与首次旧布局用 NaN 标记。禁止将缺失段视为实测零到达。报告仅用于评价，不向策略暴露评价批次标签。

存档保存物理引擎状态，恢复时重放同一种子下的外生生成器以重建身份、时钟和观测历史，耗时随已运行时长增长。仅在相同代码、平台、编译器和标准库下使用可信存档。
