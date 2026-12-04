# 协同边缘计算：当前主工程

物理基准为 **EXP114**，两种服务组织与训练协议来自 **EXP115**。本分支是工程解耦，不改变Reward、KKT、任务队列、部署解码或学习算法。EXP116暂停，本轮没有启动正式训练。

|方案|物理语义|学习模块|
|---|---|---|
|分阶段服务冗余部署与动态任务调度|28×32合法部署；逐请求逐阶段调度；自主KEEP/REDEPLOY|D/S/T|
|完整服务聚合部署与动态任务调度|10×32合法部署；每请求一次整体计算；无内部阶段通信；固定2小时部署|D/S，无T|

32节点、52无向链路/104有向资源、10服务、28原始阶段、2500～4500动态用户。每GS为24秒代表性物理业务窗口，对应2小时宏观周期，二者不能混同。

## 安装与零GS核验

从项目根目录执行，使用当前Python环境，无机器专属路径：

```powershell
python -m pip install -r requirements.txt
python -m edge_joint --phase prepare --output runs/results/mainline
python -m edge_joint --phase check --output runs/results/mainline
python -m unittest discover -s tests -p test_mainline.py -v
python -m unittest discover -s tests -p test_original_fidelity.py -v
```

`prepare`只登记协议，`check`不推进物理时间。普通运行只需要正式源码与`configs/frozen/`，不读取历史EXP结果目录。

## 烟测与明确启动

```powershell
# 隔离烟测112GS；不把烟测权重用于正式训练。
python -m edge_joint --phase smoke --output runs/results/mainline

# 以下命令会正式训练，本轮维护没有执行。
python -m edge_joint --phase train --arm multi --seed 20261113 --output runs/results/mainline
python -m edge_joint --phase train --arm mono --seed 20261113 --output runs/results/mainline
# 明确需要两方案、两种子时：
python -m edge_joint --phase train --arm both --output runs/results/mainline
```

`multi`、`mono`仅为命令行组织类型，分别对应表中两种完整方案。两种子为20261113、20261117；每方案每种子训练7056GS。相同GS不代表D/S更新机会相同。

适配包含进程内全局状态；CLI在**独立子进程**中依次执行任务，不在同一进程用多线程混跑。不会自动启动四进程并发。

## 暂停、恢复、冻结评价和报告

```powershell
python -m edge_joint --phase pause --output runs/results/mainline
python -m edge_joint --phase resume --arm both --output runs/results/mainline
python -m edge_joint --phase report --output runs/results/mainline

# 新目录内评价现有成熟模型，源模型只读，不更新参数；执行168GS。
python -m edge_joint --phase evaluate --arm multi --seed 20261113 --scenario 0 --checkpoint runs/results/EXP115/multi/seed20261113/models/last.pt --output runs/results/frozen_evaluation
```

聚合评价改用`--arm mono`及相应checkpoint。暂停在安全边界保存：D/S为完整8步回合，T为完整物理步；冻结评价在完整回合后暂停。暂停完成前不要关机。恢复检查模型、target、优化器、Replay、RNG、物理状态与已记账执行量；不自动重试不一致的失败工作。

包装入口为`./run.ps1 --phase check`，Unix为`bash run.sh --phase check`。当前电脑要求PowerShell脚本签名，未签名的`.ps1`会被系统拒绝；请直接运行上面的`python -m edge_joint ...`命令，本轮不改变系统执行策略。默认入口不再指向EXP019。

## 当前源码

- `edge_joint/experiment.py`：阶段、预算、固定验证、测试、任务提交。
- `edge_joint/matched_service.py`：两方案适配、模型、D/S训练；聚合不创建T。
- `edge_joint/service_engine.py`、`physical_checkpoint.py`、`timing_physics.py`：T连续环境、结算和物理恢复。
- `edge_joint/runtime.py`、`checkpoint_io.py`、`runtime_io.py`：冻结配置、统计、持久化与进程锁。
- `edge_joint/adaptive_training.py`及已有依赖：原D/S算法。
- `edge_d/user_lifecycle.py`、`long_demand.py`、`calibrated_demand.py`：生命周期和需求。
- `edge_d/placement.py`、`resource_catalog.py`：合法部署和资源适配。
- `edge_d/_engine/edge_rl/physics.py`、`cpu_allocation.py`：原事件引擎与资源分配。
- `comparison/monolithic_service/environment.py`：聚合物理语义，共用底层引擎。
- `edge_joint/reporting.py`：原始逐点曲线；回合断线，不平滑或删除失败。

## 历史成果与维护证据

详见[工程清理报告](research/ENGINEERING_CLEANUP/AI_RESEARCH_REVIEW.md)及[冻结配置来源](configs/frozen/identity.json)。

清理前远程恢复分支为`backup/pre-engineering-cleanup-20261204`，提交`8a00af7285533d33826b3cba3da1b70122990601`。历史脚本已退出活动目录，本机归档在`runs/archive/legacy/engineering_cleanup_20261204/`，[路径索引](runs/archive/PATH_INDEX.csv)记录迁移。

历史`runs/`解除当前分支跟踪，**没有因此删除本地文件**。EXP115四个正式模型及结果仍在`runs/results/EXP115/`。旧实验应使用历史提交，不混用当前源码。

此前独立、经授权的磁盘清理已删除部分EXP112大型模型/账本；源码不能恢复原始二进制。本轮不声称这些历史数据全部存在。

维护证据位于`runs/results/ENGINEERING_CLEANUP/`；它证明工程等价和可运行性，不代表新的收敛或性能提升。
