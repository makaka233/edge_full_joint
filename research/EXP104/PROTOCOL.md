# EXP104：恢复已验证时域的交替学习

基准 `7d3388a7c08702ec90968dedd3f8b331197d7bfc`；独立分支 `exp104-alternating-learning`。既有未提交历史文件保留，不纳入本轮提交。

Seed20261113，完整恢复EXP102核验过的成熟EXP093 D/S和EXP100 fixed_lambda T；源文件SHA256、配置、优化器、Replay、随机状态和新案例随机键写入 `runs/results/EXP104/protocol.json`。不调用旧register/train，不改旧结果。

阶段A完全复用EXP093 `adaptive_training.episode`、`PeriodUpdates`、`update`：21个独立8步真终止训练回合；每回合D及原价值基线1次、S64次。原gamma=.99及原截止信用计算，回合内队列连续，回合末8秒tail，不调用连续D bootstrap。训练索引从原630继续到651，S经验时钟不清零；需求来自同分布EXP104新随机键，不能将与EXP102/103的差异称为bootstrap单因素因果效应。

阶段A固定2h评价168步，精确复用EXP103评价需求。预登记稳定条件：完成和惩罚任务均值均≤成熟初始1.01倍；Reward总和≥初始Reward总和−0.01×|初始Reward总和|；censor/drop/terminal/severe不增加、完成率不下降。P99保留诊断，不加阈值。未通过则阶段B关闭，停止本轮物理工作。

阶段B直接复用EXP100 `run_episode`：最新D/S全部状态冻结，成熟T以既有epsilon日程、lambda=1、固定训练尺度、gamma=1和54维有限时域观测继续学习。一个168步连续回合，每8步进行经验更新，167事实转移支持334次T更新。保留原合法Replay和Adam，不重置target，不按评价调整lambda。随后在相同评价需求分别固定2h、自主T各运行168步。

阶段B判据：相对最新D/S固定2h，两项任务均值≤1.01倍，逐项可靠性不恶化；实际变化与后续switch严格减少、总费不增加。完整展示原Reward和P99，不用费用或utility改善替代性能验收。

正式物理计划840步：A训练168+A评价168+B训练168+B两评价336。另独立8步可丢弃D/S烟测，合计848步，硬上限900步。烟测与每个A训练回合各有8秒tail，四条168步完整轨迹各8秒tail，计划208秒tail。正式新增D/基线各21、S1344、T334；烟测D/基线各1、S64、T0另计。不追加调参、种子或长训，未用额度不填满。

源结果只读。完整检查点在每个A真终止回合及完整B回合原子保存；中断前缀与失败尝试始终计账，无自动重跑。只接受协议、模型、配置及阶段一致的完整恢复。评价不改变训练参数、优化器、Replay或RNG。

本次固定评价场景已被历史实验观察，属于共同条件下的受控性能比较，不是新的泛化检验。只有A/B均正面才实现后续从零分阶段入口；本轮不启动该大规模训练，不据短期表现宣称长期收敛。

一键：`C:\tool\python\python.exe scripts/exp104_run.py --phase all`；报告：`--phase report`；备份：`--phase backup`。本地模型与完整账本不上传、不ZIP。
