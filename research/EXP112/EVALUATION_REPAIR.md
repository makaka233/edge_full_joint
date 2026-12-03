# EXP112 独立评价控制修复

本次续行属于原EXP112，不新增科学实验。原协议、训练算法、Reward、模型结构、用户计划、随机键、26000 GS尝试上限保持不变。

原停止发生于2026年12月3日01:36，Seed13的`test.1.keep`已执行168步和正常8秒tail，但评价结束后的持续严重性能判据错误地阻断了其余评价与Seed17。有限严重负Reward、截尾、积压和未完成请求应作为评价结果保留，不能作为继续其他对照的准入条件。

## 修改与身份

- EXP112长回合的持续严重失效停止规则仅用于训练；原底层训练检查不变。
- 所有策略的评价统一保留失败，不针对KEEP或24h过滤结果。非有限数、原物理守恒检查及模型、场景身份错误仍中止。
- 原`protocol.json`不改写；`evaluation_repair/revision.json`登记原协议哈希、修改文件前后哈希及受限覆盖规则。恢复继续验证原检查点身份；源码例外仅限明确登记的三个控制/报告文件。
- 新检查点及结果另记执行修订身份，D/S科学版本身份保持不变，避免因控制代码变化使原Replay失配。
- 原停止、完成回执、尝试记录及修复前完整检查点保存在本地`evaluation_repair/original/`，不上传权重或大型账本。

## 零物理恢复

一次性恢复入口限定Seed20261113、`test.1.keep`及原错误类型。核验已提交完整结果的归档哈希、待提交评价的168个计费步、正常tail、完整请求归属及同流哈希、原Reward和时延/可靠性/成本复算、D/S与T身份。完整学习状态（含优化器、target、Replay和RNG）恢复前后摘要须一致，预算及梯度计数不得增加。

审核通过才将已有结果加入`last`完成集合。不重新执行KEEP评价，不重新训练Seed13。审计实际结果写入`evaluation_repair/recovery.json`；若核验失败，入口停止，不启动重复物理执行。

## 原计划续行

```powershell
C:\tool\python\python.exe scripts/exp112_run.py --phase repair-evaluation
C:\tool\python\python.exe scripts/exp112_run.py --phase resume
```

先完成Seed13场景2、3，再执行Seed17独立随机初始化的完整原计划。暂停和恢复继续使用`--phase pause`、`--phase resume`。不自动重试新的训练安全失效或工程异常。

原`stopped.json`保留历史意义，最新状态查看`progress.json`及`completion_receipt.json`。完成后原报告和轻量备份入口自动生成两种子的完整结果；实际性能是否通过独立于执行是否完成。主报告生成时自动加入本次修复及零GS恢复说明。
