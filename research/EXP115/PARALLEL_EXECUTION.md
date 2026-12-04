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


2026-12-03 23:19:26完成四进程启动核验。首次启动因聚合方案日志目录尚未建立而中断；分阶段Seed13在此期间完成的24GS合法训练保留，累计2464GS、D308次、S19712次。修复启动目录准备和部分启动后的安全暂停后重新启动。证据见 `runs/results/EXP115/parallel/startup_verified.json` 和 `parallel_revision/launch_fix_audit.json`。没有重复已提交梯度，也没有共享进程内仿真全局变量。


### Windows文件读取中断与受审计恢复

2026-12-03 23:22监督进程读取聚合Seed17预算文件时遇到暂时性PermissionError，触发了其他任务的安全暂停。分阶段Seed13已完成2520训练GS，D及价值基线各315次、S20160次、T0次。两个未完整保存物理状态的评价前缀分别消耗78和79GS；原日志保存在各任务的 `failed_attempts/io_read_pause/`，失败计算不从预算中删除。

修订仅为Windows暂时性文件共享错误增加有界读取重试，并使冻结评价在完整168步及原8秒结算后响应普通暂停。损坏JSON、持续权限错误、物理与身份异常仍停止。训练的完整状态保存机制不变，不修改物理、Reward或学习算法。

经过登记后重新执行Seed13的 `val.DS.315` 和Seed17的 `val.init.T`，逐项核对原前缀的请求、动作、部署、Reward及信用。新增157GS占用原592GS工程恢复余量，使总尝试为45965GS，仍低于46400GS硬上限，剩余435GS未使用。证据见 `parallel_revision/io_read_repair/` 及两个任务的 `recovery/`。
