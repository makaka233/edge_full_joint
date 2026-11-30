# EXP097 首次持久部署联合训练

完整授权任务保存于TASK.md。本协议在任何物理推进前封存。基准aa7fbbf6e5fc2f6280f3fbd0c8ee614016f2ccdf。t_only与joint同源T/DS、同世界、同探索；固定λ=1.806951360332051，T内部arm=B，b0沿EXP096。source last与完整resume逐项核验。S恢复真实target/Adam/version/actions；D保留权重而新建Adam(3e-4,clip5)。旧Replay封存，每世界T活跃167条；S更新块活跃Replay空起、按完成前缀顺序恢复容量25000/年龄128/batch128/每GS8次的PeriodUpdates语义。

4 train、1 validation、3 test，用stable_seed('EXP097-v1',part,index,key)；population/scene/decoder/d_noise/sampling独立键；D每槽noise键从world d_noise和period派生。T继续源独立behavior/sampling RNG，两臂相同来源，各自推进；S行为按原每槽schedule键、epsilon=.05，两臂同键。D训练sigma=.5，评价均值；T新增决策epsilon=.20−.15*min(1,d_new/501)，评价0。全部case和键在protocol.json登记并与EXP093–096隔离。

采集世界内D/S/T/B不更新。专用external_collection适配只开放真实经验记录，不改变旧调用默认守卫/物理机制。S保存每槽已完成前缀，保留pending；tail前缀后end_replay新增有限终止记录单列不入PeriodUpdates。dispatch collection_step从5040续增，版本为真实采集版本。第一训练两臂同流/同候选/同动作/同评分精确核验。

D使用全部168实际采样候选（含KEEP），从保存的动作前f重算Gaussian log_prob，完整未来return-to-go，费用含BOOT，cohort惩罚只释放一次。baseline B初始化(169-p)*(-1/167−λ/167)，先用B_old完成唯一一次actor更新，再EMA /16；不用Gate旧offset或T候选Q当baseline。执行账本与score-function信用分开。

先验证before/2h_original_DS。w1采集及各334T更新，joint做D1+S最多1344；w2采集T更新，验证t_only/joint/2h_joint_DS，按时间决定2/4分支。2分支直接测试；4分支再消费w2做DS、w3采集T及DS、w4只采集T，验证后测试。最后T必须在最终DS下完成适配。每个fresh世界七策略：before/t_only/joint/2h_original_DS/2h_joint_DS/24h_original_DS/24h_joint_DS。跨DS不强求相同BOOT，同DS须相同BOOT，全策略核验外生流。

主锚点原DS的2h：三世界任务加权两均值≤1.01倍；逐世界censor/drop/terminal/severe不增加、完成率不下降；合计实际变化/switch严格减少、total不增。同DS2h透明诊断但不叠加新门槛。比较joint对t_only绝对时延/费用及两版24h。U_all_eval=-total/C0-P/P0，跨DS不减不同首槽c1。best在2/4验证按可靠、时延可行、费用/违规、较晚顺序选完整配对，last固定测试。

4分支37轨迹6216GS，梯度有效上限6707（D3/S4032/T2672），EMA3；2分支30轨迹5040GS，上限2681（D1/S1344/T1336），EMA1。物理硬上限6552GS，梯度尝试6771，额外仅必要重做。活动总10800秒，含实现和收尾并受原12小时总余量约束。w2验证后按实测物理秒/GS、DS块和T块耗时×1.25及600秒收尾预留决定分支，不读取质量；始终保留3528GS测试。若2分支也不能完成则停止、报告缺项。

恢复：T每16步保存；D+B同一原子事务；S每前缀保存模型/优化器/RNG/游标与日志偏移，active replay从不可变分片按同顺序重建、不反复保存巨量数组。未提交尝试照计预算；已提交块不重复。独立监督、运行锁、仅管理自身子进程。报告/图/compact及哈希上GitHub，权重与S分片本地保留、不ZIP。

命令：`C:\tool\python\python.exe scripts/exp097_run.py --phase all`，同命令恢复；`--phase report`只重建报告。必要零GS核验通过后自动运行，不追加smoke/物理分叉/训练世界/超参变体/下一实验。
