# EXP091 — 任务平均时延预算下的有限时域部署时机学习

登记日期：2026-11-29（北京时间）。基准 `5174aca20f8b8e8b0a62214a775b4ad92afaca12`，分支 `exp091-constrained-timing`。这是事前执行协议，不是成功报告。

## 目标与不变项

只训练新的 T。EXP081/B/GS5040 的 20261113、20261117 两个完整成熟 D/S 配对分别冻结；D、S online、S target 初末张量哈希必须一致，target 初始化遵循 EXP088 推理投影契约。沿用 EXP086 需求生成器、原 CPU finish_pf、有线分配、最短路、任务队列、瞬时切换及唯一合法 28×32 D 候选。32 节点、28 阶段、3500 用户；实际 CPU/RAM/SSD 从 EXP090 合同和运行链比对，不用早期参数替代。

macro=7200s，micro=24s，tail=8s，failure_penalty=10s。失败请求仍按原 `deadline-arrival+10` 计分；超截止晚完成不抹去原截尾。holding_weight=.08，每小时率 .04，按归一化 footprint 持有；switch/removal_ratio 不改。这些是资源代理，不称能耗或货币，不乘300。

无 Gate 旧权重、旧 Replay/监督标签、PPO、候选池、强制动作、保持下限、资源配额、奖励权重搜索或联合训练。旧实验和未用最终流保持只读。新数据+共同有限目标是两臂共同基础，不能称单一系数的因果试验，也不能认定旧覆盖已经被证明是失败主因。

## 时域、观测和随机流

所有世界 H=168GS，在 GS168 停新增到达并执行原8s有限尾部，真正 terminated；无GS169。普通训练批次/块不清队列或终止。p1 BOOTSTRAP；T 决策 p2…168。

复用53维可观测摘要，仅加 `h_norm=(169-p)/167`，p2=1，p168=1/167，terminal=0。54→32→16 ReLU dueling Q；不可给输入剩余需求驻留、未来任务、2h终局均值或分支收益。记录完整审计状态不等于将隐藏生成器字段送入 T。受限摘要的 Markov 充分性未证明，不能将 h 恒置1宣称持续控制。

各配对18case：shared_collect6、closed_train8、train_calibration2、development1、confirmation1。种子前缀 `EXP091-v1`，population/scene/decoder/behavior 和 network/sampling 键预登记。shared/closed 用 train、校准/开发用 fixed、确认用 holdout 语义；A/B 同配对共同外生case。confirmation只登记键，条件满足前不创建其请求。注册校验历史 EXP086–090 登记及已存记录中的键，包括旧未用流，不能发生碰撞。

## 共享行为（不是在线T规则）

以下区间为闭区间、单位GS；提交槽b保持L槽，到b+L才R。超出168的计划自然截断。

|case|预先固定的行为计划|
|---|---|
|c0|每槽R|
|c1|每次提交后均匀保持6…18槽|
|c2|每次提交后均匀保持36…60槽|
|c3|初始后一直KEEP|
|c4|先6…18，再108…144，之后6…18|
|c5|先6…12，再144…156，之后6…18|

由独立behavior RNG一次生成并封存全部计划；c5可计划到p169而不执行。no-op保留，真实年龄不重置，命令年龄另计。每世界p=[13,25,49,85,121,157]各K/R一普通24s分支，完整fork物理状态和ctx、共用唯一候选、同外生流，不推进主状态，无tail、done=False。只取已结算前cohort信用和各自真实下一动作前状态，下一h依原世界递减。每配对共享1002事实+72分支=1074条；开口仅36个，不把两臂计为两个独立起点。

## 信用与单位

cohort i 的绝对截止为 `24*i+8`。`P_i=sum(penalized_delays)`、`N_i=arrivals`、`legacy_delay_cost_i=delay_weight*P_i/N_i`（空cohort为0）；与deadline变量分开命名。

p2…167释放p−1；p168同时释放167、168。p1费用c1包含holding和初始switch，是T不控制的常数，但完整物理评价仍计入。

仅按各配对六条共享事实完整世界封存：C0=总资源费均值；P0=全部惩罚时延总和均值；A0=负原Reward累计和均值。须有限正数，不读分支、校准、开发/确认调尺度。

- A：`u=−(c_p+released_legacy_delay_cost)/A0`。
- B：`u=−c_p/C0−lambda*released_P/P0`。
- 全路径验证 `sum uA=(sum original Reward+c1)/A0`；`sum uB=−(Ctotal−c1)/C0−lambda*Ptotal/P0`。
- 不使用 EXP088 的 `.99 r_train`，不重复 EXP087 prior 修正。原Reward、内部训练u、任务均值分别保存。
- 完成均值分母是完成数，惩罚均值分母是到达数；绝不将完成时延和全部到达预算相减。

Replay存原components、obs/next_obs、action/done、period/h、world/source、两种年龄、collection序号/pair_id、需求变化、队列和候选身份；每批按当前lambda重算u。末事实done=True、next_obs终止占位，不产生GS169。

## DDQN和共同有限数值居中

A/B共享新初始化张量、空Adam；lr=.0003、batch64、Huber beta1、clip5、uniform Replay20000、无年龄淘汰、gamma=1，常规每64更新硬同步。

只在1002共享事实转移上求 `bA=mean(uA)`，`bB(lambda)=−mean(c/C0)−lambda*mean(released_P/P0)`；后者只依lambda仿射变化，均值不滚动。

网络q表示 `Q=q+h*b`。DDQN：`a*=argmax q_online(next)`；`y=(u-b)+(1-done)*q_target(next,a*)`。终止仍减b，gamma=1无 `b/(1-gamma)`。float64验证映射、TD残差和完整167步常数差。相同起始h、固定lambda的排序不变；不是给KEEP加奖励。lambda改变后warm start保留online和Adam，目标需继续学习，不宣称跨lambda是同一个Q的收敛曲线。

## 更新预算、控制器与检查点

共享每臂2048次更新、完全同minibatch索引；B lambda=1。随后8个闭环world、4块×2，每臂自有Replay。epsilon在前1002个闭环T决策从.20线性降.05，之后.05；评价0。每世界p=[25,73,121]各K/R单步；先选实际动作，再分支，分支不进入另一臂。

每8条新事实转移更新8批，余数跨世界/块，分支/校准/共享不推进时钟。1336新事实→1336更新。每臂总3384、常规同步52、前3块末共同额外同步3；最终Replay2458。顺序固定事实、K分支、R分支。共13536正式更新；最多8次丢弃副本工程优化器步另计。

每块末冻结当时策略，在同一对train_calibration世界各评价一次；2h每case只跑一次。共四次校准，重复case不是独立场景。`g=sum_two_cases(P_B−1.01*P_2h)/(2*P0)`，核对同到达流/人数。lambda0=1，eta=100，范围[0,20]。前三块 `clip(lambda+100*g)`，第四块只报告建议、不应用。两臂都在前三块边界sync target。lambda变化不由development反馈，2h参照不进入TD或在线观测。

开发检查点I(0)、P(2048)、M(4个闭环world后、第二块lambda更新前)、F(8world后统一last)。各配对一个新development世界，4简单基线2h/24h/KEEP/p13；I物理权重与行为完全相同可一次轨迹显式alias，两臂目标元数据分别保留。I/P/M/F均绑定当时lambda/scales/b和权重；不选择best替代F。

## 评价和确认条件

主1%开发约定非SLA：完成任务均值与全请求惩罚均值均≤同世界2h的1.01倍；censor_rate/drop/tail后残留不增；实际变化与后续switch严格下降，总资源费不增。同时完整展示0/.5/1/2%、P95/P99、原严重槽、工作积压和旧含P99/severe的1%门槛。

仅当两个B F开发世界都满足基本目标且各有≥24h已观察真实保持段（完整或足够长右删失）时，自动开启两个新confirmation，运行4基线+A/B last共12条；不再更新/选模。否则保持未用并报告负/部分结果，不更改门槛。

按所有完成段统计保持，右删失单列，记录≥24/48/72h数量和时间覆盖，前半/后半/末24h行动与年龄分析终点效应。若主要仍2–4h，明确日尺度目标未达到。简单方案回顾最低费用不能拼成在线算法。两个配对少量case不作统计非劣或普遍泛化结论。

## 物理预算及恢复

上限116完整轨迹19488GS+336分支GS=19824GS、928s尾部。确认关闭上限17808GS、832s尾部。精确复用I节约两完整轨迹：无恢复时预期102/114完整世界、17472/19488总物理GS（确认关闭/开启）。节约额度不追加试验。所有尝试/中断重算先记账，耗尽即停止；正式更新attempt也设13536硬上限，无法无损恢复则报告缺口，不扩大预算。

使用运行锁与原子文件。物理checkpoint每8GS及p1/168保存完整env/sim/ctx、下一prepared、已发放components、agent/target/Adam/Replay/RNG/更新时钟；分支各臂完成立即缓存。闭环世界中断回到最近原子状态，同时回滚Replay/网络/余数，重复物理计入总预算。预训练每128更新checkpoint，发生恢复重算同样计入梯度attempt上限。controller原子保存两臂及已应用lambda块号，校准缓存绑定真实policy，避免重复lambda应用。

执行依赖/模型/外生case/规则/终止/目标/scales/lambda均绑定身份；显示函数可重画不重跑物理。首次正式共享轨迹用于fork/信用/restore和测速，无额外物理烟测。正式训练初估物理约5.1小时但非承诺，首轨迹/首块更新progress ETA；后台独立运行，不要求持续人工轮询。程序自动汇总报告、图和可选GitHub备份。

## 入口与交付

`python scripts/exp091_run.py --phase all --backup`

`--phase collect --first-only` 只执行第一条正式共享世界（后续all复用，不是预算外烟测）。register/collect/pretrain/train/evaluate/report可分阶段；report零物理。源码/协议/报告/compact/图/轻量证据在本分支备份，原始账本/状态和大Replay留本地并写manifest。单报告 `research/EXP091/AI_RESEARCH_REVIEW.md`。不ZIP、不改默认分支、不开始EXP092。

方法边界：[Time Limits in Reinforcement Learning](https://proceedings.mlr.press/v80/pardo18a.html)支持区分有限终止与采样截断；[Reward Constrained Policy Optimization](https://arxiv.org/abs/1805.11074)提供约束惩罚研究依据。本轮不是上述算法原样复现，其理论保证不能套用到本实验。
