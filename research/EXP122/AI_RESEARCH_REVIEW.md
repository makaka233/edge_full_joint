# EXP122：EXP116系统级诊断与性能差距归因

本轮类型：源码审计、历史证据复核、冻结策略因果诊断；不进行强化学习训练，不实施算法改进。2026-12-05，UTC+8。

> 当前为执行中的交接稿；新增物理结果尚未全部完成。最终状态、完整数字与保护后验将在全部登记任务结束后更新。不得把本文未完成部分作为已验证结论。

## A. 当前已经确认的结论

系统确实学过，但现有训练不能称为完整D/S/T闭环联合优化。D/S在8GS独立世界中每期换布局并学习；T在另外的168GS连续世界中学习，而D/S冻结。T学到的KEEP后果没有回流到D/S的学习经验。

当前证据不支持把所有劣势归咎于T。成熟T在部分历史需求上有效；两个种子的动态部署收益方向也不同。应区分“后续D布局是否好”“T是否接纳得对”和“新布局下S怎样使用资源”。

P1相对P4的高费用主要来自持续持有的资源占用，而非重新部署次数。两个正式种子成本差中的持有部分分别约96%和98%。副本数本身不足以解释费用或性能：异构节点上的相对RAM/SSD占用及阶段资源大小同样重要。

P3的主要资源排序信息并没有被S完全遗漏。S现有观察足以还原其聚合估计；需要检验的是学到的排序和目标是否有价值，而不是简单增加这些已存在的输入。S会学习本请求后续阶段，但没有直接学习对其他请求的外部影响。该目标缺口是源码事实，其对约1ms差距的具体贡献必须由物理对照界定。

## B. 工程起点、模型与数据身份

进入本轮时实际执行了 `git status --short`、`git branch --show-current`、`git rev-parse HEAD`、`git log -5 --oneline`。起点为负责人已完成的 `rollback/exp116`，HEAD `d2f6cbbd4ab0b5c76926d367660ff846935b577a`。这是保留历史成果后的源码回退提交，不是凭实验编号猜测版本。

EXP116原提交通过既有回退证据恢复为 `5dabc081f7ed7a7a67bce2bf984e6b87430451fc`，远程恢复点 `backup/exp116-recovered`；432项恢复源码与目标匹配。原EXP116相对EXP115添加比较适配，并未重新设计D/S/T。本轮再次比较 `edge_d/edge_joint/edge_s/scripts/exp115_train.py` 与EXP115正式分支 `8a00af7285533d33826b3cba3da1b70122990601`，差异为空。

本轮没有擅自reset/merge其他分支。在此起点建立 [research/system-level-diagnosis](https://github.com/makaka233/edge_full_joint/tree/research/system-level-diagnosis)。冻结诊断执行提交为 **`672e79871cdbb3c807f3301961e91f67b7f76410`**。此前EXP117新增的runtime、checkpoint、timing_physics等模块不在当前执行链；历史报告/模型只读保留，不重新沿用其算法。

|对象|实际身份/检查|
|---|---|
|EXP114物理|`resource_tables.json`、配置及原引擎纳入SHA保护；实际`cpu_allocator=finish_pf`|
|成熟Seed13 last|`runs/results/EXP115/multi/seed20261113/models/last.pt`；SHA `657162537f6e0d59d6fb8a5953013e35f6248126f6c19baa3812a50ceb1220ad`|
|成熟Seed17 last|相同目录结构seed20261117；SHA `07dc7039ff1a56c9204016019e003488fad6da21d0136fea0b45f44449b139c3`|
|学习次数/种子|D672、S43008、T3214；5376个实际D动作，7056训练GS|
|正式P1/P3|`runs/results/comparison_evaluation/eight_scenarios/jobs/baseline.{proposed,deterministic}.{seed}`，完整168GS|
|正式P4|`runs/results/comparison_evaluation/static_placement/jobs/seed{seed}`及原solution；不重新求GA|
|Seed13外生请求|64344条；identity `b6eedb086df2c6357a149aa0421d402cda5af13a2631d32337f49f35392099f9`|
|Seed17外生请求|117361条；identity `fb12e986e95d73761f4e7d1dab94c8515fa4a95a5af3f0ae64623f90ec241054`|

六份正式请求账本均解压后逐项比较，不只相信摘要。请求身份是按原顺序的`[id,user,arrival,service,access]`，compact JSON、无末尾换行的SHA256。上级旧`comparison_evaluation/summary.json`只是8GS工程记录，未混作正式结果。已有14项未跟踪文件保持原状，清单见`engineering_identity.json`。

## C. D/S/T实际算法架构

|项目|Agent-D|Agent-S|Agent-T|
|---|---|---|---|
|输入及时刻|布局决策前28×32×39；19个阶段/节点/需求/旧布局字段+20已知生命周期计划字段；无实时CPU/链路队列|每次请求阶段ready、动作预留前32×24；当前/在途CPU、链路、阶段、合法mask、下一阶段代理、年龄|每期开始73维状态+1剩余时域，共74；旧/候选资源与压力统计、当前队列统计、需求变化/部署年龄/计划|
|输出执行|92维Gaussian潜在动作：8全局+28×3阶段偏好，经原link-priced合法decoder一次生成28×32矩阵|合法节点中的Q最大值，真实承载本阶段；串行后继再决策|KEEP/REDEPLOY二选一；只能接受原D唯一候选，不能改矩阵|
|网络|4779参数；global117→32→8、stage共享39→16→池化32→3|18306参数；节点24→64→64，均值全局池化，dueling价值/优势头|2979参数；74→32→16，dueling两动作|
|更新|Gaussian score-function；sigma=.5；Adam .003、clip5；每8采样更新；值函数只有33参数线性头更新，hidden冻结|Masked DDQN、Huber、Adam .0003、clip10；每GS8批×128；目标网络软更新tau=.01|DDQN、Huber、Adam .0003、clip5；每8GS至多16更新；目标每64更新硬同步|
|经验|on-policy 8GS回报，无D Replay；位置EMA offset降方差|FIFO25000，限制年龄128GS；后继为同一请求下一阶段；每期可影响后续决策|最多20000；实际1670；当前D/S版本过滤，batch64有放回|
|训练/推理|训练每GS随机采样；评价均值解码，候选可能长期保持|训练epsilon探索、评价epsilon0；都加资源先验|训练epsilon .2→.05，评价argmax；训练D/S冻结|
|影响|改变S合法集合、通信位置和CPU竞争，产生T候选|真实调度决定资源使用和D/T观测后果|改变布局持有时间和队列；这一后果只在T阶段学习|

详细24列/74维区段、源码行号及完整超参见[S审计](S_AUDIT.md)、[D审计](D_AUDIT.md)、[T及联合审计](T_JOINT_AUDIT.md)。主要执行入口是`edge_joint/matched_service.py:Learners,ds_episode,frozen_evaluation`、`scripts/exp106_physics.py:execute`、`scripts/exp088_run.py:observation,step,settle`，未替换为EXP117的新运行时。

### 原目标与内部信用

设宏观期t到达的请求数为N_t，按原`end+8s`截止计分的惩罚时延和为P_t，持有及切换费用为C_t：

\[
R_t=-10P_t/N_t-C_t.
\]

原始环境Reward按期均值计算；论文完成E2E按真实完成请求加权。两者不能互换。尚未完成请求的最终时延不会提前使用；跨期归账保留原评分deadline。

D使用`adaptive_training.credit_targets`，包含动作发生时尚未到评分deadline的前期cohort，而非只看本期：

\[
G_i^D=\sum_{j:d_j>s_i}.99^{j-i}R_j,\quad
L_D=-\frac18\sum_i.99^i\log\pi_\theta(z_i|s_i)[G_i^D-V_\phi(x_i)-b_i].
\]

b_i是仅由过去回合更新的位置控制变量。D对原环境Reward没有另改权重，但优化的是8GS有限世界、每期重部署的行为分布；并非完整自主T控制的168GS目标。全部动作坐标共享回报，不代表各坐标梯度相同；缺的是明确的阶段/副本边际信用。Gate.hidden在redeploy模式冻结，只训练value头33参数，是值表达限制的事实，尚不是已经证明的性能根因。

S对正常完成阶段采用

\[
r^S_{i,k}=-(t^{finish}_{i,k}-t^{ready}_{i,k})/1s,\qquad
y=r^S+.99(1-done)Q^-\bigl(o',\arg\max_{legal}Q(o',a)\bigr).
\]

因此它学习本请求的折扣剩余阶段耗时，而不是整个系统下一调度事件的价值。阶段折扣与宏观折扣不是同一时间尺度。解析反例：两条剩余耗时为(1,0)与(0,1.005)，真实E2E前者更小，而.99折扣偏好后者；此为目标不等价的数学例子，不冒充真实物理样本。动作对其他请求的外部性没有直接进入S奖励。

S最终Q=神经网络Q+资源先验。以u表示CPU现有/在途工作的清空代理、v表示路径已有工作和本次传输、c为独占计算，先验按`−log(1+u+v+c)`居中排序，P3按`max(u,v)+c`排序。两者不是同一公式，也都不是finish_pf的最优真值。P3聚合分数可从S的0/5/8/16/17/18列恢复，不能归因于缺失这些信息。

T对实际延迟结算的请求惩罚**总和**采用

\[
u_t=-C_t/C_0-\widetilde P_t/P_0,\quad\gamma_T=1,\qquad
y_t=u_t-b+(1-done)q^-\bigl(x',\arg\max q(x',a)\bigr).
\]

原始C0/P0为Seed13 `11.2700717/32207.7654`，Seed17 `16.8900347/31067.5005`；初始部署费用不由T选择，排除于T效用，首期请求仍正确结算。b=−2/167只是有限时域坐标居中，同状态各动作加相同量，不改变动作排序。真正的不等价来自请求总和对周期均值、相对成本归一化及折扣时域。历史8对同需求T/固定2h中，8对T的归一化效用更好，但4对原Reward更差，已有真实排序冲突；不能简写成“所有与时延有关所以目标一致”。

## D. 零GS与历史量化诊断

D：两种子p1/p85/p168共6个已见状态，需求及均值候选逐bit复现；1314次成功合法解码，另保留r1失败前219次。Seed17均值625/652/617副本，原transport支持49/41/44，optional新增576/611/573；零latent对照75/66/69。因此decoder不强制数百副本，但不能由零latent更稀疏推断其性能更好。Seed17全部28个CPU偏好和28个冗余控制饱和；p85/p168这两类112个±.5扰动全不改变矩阵。Gaussian32样本仍全不同，平均Hamming60–85，说明局部阶段控制压缩与全局布局仍可变化同时存在。尚未证明P4矩阵不可达。

D真实历史每种子672更新/5376采样；梯度裁剪660/612次，末50更新value MAE约14.01/13.05，位置offset后actor绝对残差约2.18/1.73。不能称D没学，也不能仅用MAE断言继续训练无效。

S：全量检查4份checkpoint各25000条Replay，Seed17 best/last网络相同，不能算两份独立证据。last在线/目标选点分歧3.204%/3.344%，与先验分歧12.944%/11.56%；S与P3观察重建代理分歧9.340%/7.712%。不同checkpoint的Replay分布不同，不据此宣称时间上的排序改善/退化。Replay只覆盖最近约18个D/S GS，所选节点CPU/传输代理≥.5s没有样本；1344个DS回合截尾与末端未学习样本均为0。严重积压下的适应能力没有被这些训练样本证明。

正式S日志497708次决策全部检查，合法在线Q最大值与实际选择一致；分歧14880/182158=8.1687%、29345/315550=9.2996%。在线/目标的差异或小Q间隔不是动作真实regret。两例历史同状态S/P3各占优一次，不将P3当监督标签。

S状态确有信息压缩：finish_pf按每个job剩余工作分配，而观察主要是数量/总量。两组(.2,.8)与(.5,.5)剩余工作具有相同聚合，给新任务的CPU份额却不同。P3同样忽略这项分布，所以这项结构事实不能独自解释P1–P3差距。

T：候选与当前队列的节点/阶段对应关系被统计量压缩；其节点压力代理已经加总同节点多阶段工作，不能指控它完全没考虑共享CPU。正式stable的在线/目标动作分歧为11/167、23/167，真实后继需物理比较。Replay确实按当前D/S版本过滤；但更新启动用总池大小判断，D/S更新后的第8GS只有7个本版本样本仍开始batch64重复采样，每个T.alt世界126次更新使用不足64条本版本经验。最终D/S版本只有167条T经验，不能把3214总更新当最终版本覆盖。

## E. 联合训练和非平稳性

|阶段/种子|GS|D更新|S更新|T更新|物理后果进入学习|
|---|---:|---:|---:|---:|---|
|DS.base：630×8|5040|630|40320|0|D/S；T全部状态不变|
|T.base：8×168|1344|0|0|2546|T；D/S全部冻结|
|DS.alt.0：21×8|168|21|1344|0|仍每GS换布局，T不执行|
|T.alt.0：1×168|168|0|0|334|新D/S版本下T适配|
|DS.alt.1：21×8|168|21|1344|0|仍未使用T持有后果|
|T.alt.1：1×168|168|0|0|334|最终冻结D/S版本|

D→S反馈存在：新布局改变合法节点，S真实调度并更新。S→D反馈也存在：D回报来自正在学习的S实际后果；D actor读的是静态资源/需求/旧布局而非实时队列。D/S→T存在：每个T世界针对当前冻结D/S重新收集经验。**T→D/S学习反馈缺失**：T世界不收集D/S学习经验，下一DS世界重置且仍强制每GS重部署。

因此EXP115支持“D/S共同学习、T分阶段适配后兼容执行”，不充分支持“自主T、D、S在同一长期物理过程闭环共同优化”。这并不证明换成任意联合框架就会更好，也不支持把各模块时延差简单相加。

必须保留EXP117反证：仅改T信用的两个200GS对照，一个独立holdout完全相同，另一个E2E约534ms恶化到2584ms、截尾0→1490。目标冲突真实存在，但单改T奖励已经不能作为无条件解决方案。EXP119/120失败方向不在本轮继续训练。

## F. 已登记物理诊断及状态

完整协议为[PROTOCOL.md](PROTOCOL.md)，机器可读身份为[physical_protocol.json](physical_protocol.json)。物理预分配1183GS、硬上限1200GS；不自动重试/补种子/扩大预算。成熟模型全冻结、每个任务独立进程，所有输出在`runs/results/EXP122`。

两个原P1前缀至p7/p6之前，共11GS，已通过布局、动作、费用、队列及已评分Reward的严格复现；全状态cloudpickle恢复后物理指纹一致。正常窗口24秒；只有完整世界p168进行原8秒末端结算。分叉追加的是带真实外生流的普通下一窗口，绝不清队列或加tail。

D1两条完整世界：成熟初始D矩阵168GS不变、同成熟S，与原P4静态布局对照。D2复用8组T/固定2h，再加入初始KEEP。S整体控制：重放P1布局及命令但使用P3；P4固定布局也换P3，检查部署条件依赖。T同状态p7/p6，KEEP/接纳D候选后保持，报告1/4/12GS。单副本p33/p113，原布局与合法删除一副本，报告1/4/8GS。S由p2..16真实分歧按预定压力类别首次选样，比较同一次合法节点干预，后续仍用原S。

短期H指标在H+1普通窗口结束时立即保存：惩罚时延使用原deadline，真实完成E2E仅用当时已知完成；不从13GS末回算1GS未来完成。另计上一期尚未结算cohort的影响及额外执行窗口费用。压力分类缺失则如实报告缺失，不换阈值补样。

### 当前已完成的静态结果

|种子|原P1动态E2E ms|初始D全KEEP E2E ms|原P4静态E2E ms|初始D KEEP总费|原P1总费|
|---|---:|---:|---:|---:|---:|
|20261113|374.566243|357.810182|357.060576|13.468913|13.478473|
|20261117|332.221724|341.463659|352.998394|20.520788|20.693809|

两条静态世界请求身份完全匹配、截尾0、没有新梯度。Seed13动态更新整体相对初始KEEP慢16.756ms；Seed17则快9.242ms。这是完整部署更新执行的条件效应，包含后续D候选、时机和S/队列交互，不是D或T独立贡献。Seed13固定每2h也374.363ms，不能将大部分退化简单归因于自主T。

## G. P1相对P3/P4性能劣势的归因

本节将在完整固定布局S对照及同状态分叉结束后补齐逐种子数值。当前不能将未完成实验写成已识别结果。

## H. 最终归因表及下一阶段决策

将在完整物理证据审核后填写；当前仅确认结构事实，不提前宣布任何改进成功或失败，也不启动长训。

## I. 原始曲线、复现与交接

零GS及历史图：`d_coordinate_hamming.png`、`d_replica_and_sampling.png`、`d_historical_raw_curves.png`、`d_historical_learning_raw.png`；S图在`s_audit/`。历史独立8GS训练回合不连接成一条伪连续轨迹。完整物理图由`exp122_report.py`生成，原Reward逐GS、不平滑、不删负峰。

```powershell
# 从唯一项目根运行；已完成任务应核验后跳过，不重跑历史正式结果
python -B -m scripts.exp122_run
python -B -m scripts.exp122_diagnosis pause
python -B -m scripts.exp122_run --resume
python -B -m scripts.exp122_diagnosis status
python -m pytest tests/test_exp122_diagnosis.py -q
python -B -m scripts.exp122_s_controls
python -B -m scripts.exp122_report --self-test
python -B -m scripts.exp122_report --require-complete
```

暂停信号在完整世界真实GS边界保存，不人为终止物理任务；短分叉在整个任务结束后暂停。失败作业不自动重试；账本保留已尝试GS，必须先调查。模型无新best/last：本轮只读成熟EXP115，物理恢复快照在`snapshots/`，不能当新训练模型。

主要证据：`protected_before.json`、`engineering_identity.json`、`run_source.json`、`physical_protocol.json`、`physical_budget.json`、`physical_attempts.jsonl`、`jobs/*/summary.json`、`schedule_selection.jsonl`、`snapshots/*.pkl`。大文件保留本地并登记SHA，GitHub备份源码/协议/报告及轻量证据。现有EXP114/115、EXP117–121及P1–P5/S1–S8成果保护后验待本轮结束执行。

下一位研究员首先查看`launcher.json`和`physical_analysis.json`的完成状态，再看原始请求/模型身份；不要根据摘要标题推断任务已完成，不要复用已见开口声称独立泛化，不要自动启动训练。
