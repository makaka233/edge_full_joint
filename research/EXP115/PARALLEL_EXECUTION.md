## 经用户授权的四进程执行修订

原预登记科学协议和随机键保持原文件身份。仅将四个方案/种子任务的串行执行改为四个独立Python进程；每进程PyTorch/BLAS均使用1个计算线程，不使用线程池共享仿真对象。算法、奖励、物理环境、模型、Replay采样、更新次数、阶段顺序和评价矩阵不变。

串行执行于完整DS.base.304结束后暂停：Seed20261113分阶段方案已训练2440GS，D/价值基线305次、S19520次、T0次。总物理尝试3560GS全部完成，包括112GS独立烟测及1008GS初始化评价。原完整last保持字节哈希不变，保留优化器、target、Replay及全部RNG。下一项DS.base.305在物理执行前暂停，有零尝试审计证明，不重做已完成回合。

四进程分别拥有进程内ARM、世界适配函数、模型和随机状态，独立写各方案/种子目录中的physical_budget.json、attempts.jsonl、gradient_attempts.jsonl、progress.json、stopped.json与检查点。完整物理恢复的预算戳也使用本任务账本，不受其他进程推进干扰。共享用户计划缓存使用有界跨进程文件锁，JSON采用原子发布；监督进程是总预算和汇总进度的唯一写入者。

每个分阶段任务分配12264物理GS，每个聚合任务10584GS，独立烟测112GS，仍共45808GS。预算46400GS不变；额外592GS保留，不自动分配、不自动重试。任一工程错误会要求其他进程在各自安全边界暂停并保存；普通有限评价性能失败继续保留。

原停止记录、累计账本及修改前源码保存在runs/results/EXP115/parallel_revision/；revision.json记录前后源码哈希，migration.json记录账本逐项重建与完整学习状态指纹，checks.json记录四进程并发及零GS恢复核验。历史协议不覆盖，模型不改名或重新初始化。

一键恢复命令保持不变，修订后启动四个独立进程：

```powershell
C:\tool\python\python.exe scripts/exp115_train.py --phase resume --arm both
C:\tool\python\python.exe scripts/exp115_train.py --phase pause
C:\tool\python\python.exe scripts/exp115_train.py --phase report
```

根目录progress.json列出四任务进度及并行ETA；完成时刻取各任务剩余时长的最大值，不将串行估计机械除以4。模型和大型请求账本仅保留本地。并行只改善执行方式，不代表学习验收已经通过。
