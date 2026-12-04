# EXP115预登记与复现协议

基线EXP114冻结提交4dfa0f09ba6f3ae36051d461569cc5615d089cd6。保护全部旧环境、模型和结果；本轮只适配训练入口。

两种子20261113/20261117；每方案每种子7056训练GS。分阶段方案D/S独立8步真实终止训练630回合，冻结D/S训练T的8×168步，再两轮21×8 D/S和168步T交替。T在连续回合内每8步更新，队列不清空。聚合方案882×8步D/S训练，全程固定2h，无T网络、优化器、Replay或时机决策。

不声称相同GS等于相同模块学习机会。分阶段每种子D/价值基线672、S43008、T3214次；聚合D/价值基线882、S56448次。真实S调度及阶段经验数量按实际记录，两种方案每请求调度次数不同。

两组织使用相同外生训练父场景、用户计划和每计划周期请求随机键。聚合方案将连续父场景切为8步独立物理回合，但需求过程从父场景相应位置开始；只重置物理队列，不更改用户计划、负载分布或请求随机流。长回合与短回合尾部结算机会不同，属于已登记训练组织差异。双方初始630个D/S回合完全配对。评价均为完整168步共同外生流。

D复用结构化Gaussian策略、合法解码器、小型既有价值基线及原信用/优化器。S复用Masked Dueling Double DQN及资源先验；聚合19维保留当前阶段语义，删除下一阶段字段，资源先验通过原字段映射计算。D/S原Reward=-10×period_mean-C，gamma=.99；分阶段T原归一化-C/C0-P/P0，lambda1、gamma1、74维观测，现版本Replay。每种子C0/P0仅由自己的5040步D/S训练计算，随后冻结。随机网络允许原资源先验与冷启动，不读取成熟权重。

固定验证：分阶段D/S 0/315/630、初始完整D/S/T、T 0/4/8、两轮altDS/altT；聚合D/S 0/315/630/672/882。672次D更新点用于学习机会分析。best按自身推理模式固定验证原Reward最大、并列取较晚；测试不用于选模、停止或调参。

四个测试场景：稳定3500、增长4500、下降2500、区域波动，均168步。两方案均测试initial、5040GS中间策略、last、best；分阶段另评价最终D/S固定2h辅助对照。中间测试在预定检查点即时执行，不保留大量中间权重，不用结果影响后续训练。best仅作辅助，last为主。

正式训练28224GS、固定验证5376GS、测试12096GS、烟测112GS；计划45808GS、硬上限46400GS。额外592GS仅供明确登记的工程恢复，不自动重复物理尝试。正式训练正常tail共25856秒，烟测32秒；T烟测80步为非终止前缀，不额外tail。每步24秒代表性物理窗口对应2小时宏观周期，不是现实两小时的全部请求。

工程失败或非有限数、守恒和身份错误停止并记录；沿用EXP112 T训练连续16个已结算严重/大截尾且积压增长停止规则。有限评价失败完整保留，不停止其他对照；不因为普通时延或Reward波动调整计划。失败不自动换种子、重启或改算法。

恢复：D/S仅完整8步回合边界原子保存；T保存完整物理队列、pending、模型/优化器/Replay/RNG及预算戳。拒绝检查点后存在未提交物理/梯度工作时自动重复。独立评价只复用完整、身份一致结果；不完整评价必须登记工程恢复。last/best与必要pending/current恢复文件独立保存在组织/种子目录。

原始图逐GS、不平滑、不删负峰、不同物理回合断线。原始训练Reward、固定验证与独立测试分开。请求加权完成/惩罚时延、P99、可靠性、资源/费用、模型更新量分别报告。分阶段相对自身最终D/S固定2h保留两项1%时延及逐场景可靠性要求；两系统设计差异包含部署、调度、内部通信及部署时机，不能只归因于某一因素。

执行顺序：零GS预检→一次112GS工程烟测→Seed13两方案→Seed17两方案→报告/归档。不加载历史模型，不自动追加训练。

```powershell
C:\tool\python\python.exe scripts/exp115_train.py --phase prepare
C:\tool\python\python.exe scripts/exp115_train.py --phase preflight
C:\tool\python\python.exe scripts/exp115_train.py --phase smoke
C:\tool\python\python.exe scripts/exp115_train.py --phase train --arm both
C:\tool\python\python.exe scripts/exp115_train.py --phase pause
C:\tool\python\python.exe scripts/exp115_train.py --phase resume --arm both
C:\tool\python\python.exe scripts/exp115_train.py --phase report
```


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
