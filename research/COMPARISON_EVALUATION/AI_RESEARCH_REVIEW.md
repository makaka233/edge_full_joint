# 只读评价隔离与确定性任务调度：独立交接报告

日期：2026-12-04（北京时间）。基准：`engineering/minimal-mainline`，`93ce8d11e7a907ab031db7dd63fc8dfaf8fe7742`，开始时本地与远程一致。开发分支：`comparison/deterministic-scheduling`。执行源码逐文件SHA256见[封存协议](../../runs/results/comparison_evaluation/public/protocol.json)。归档提交见本目录 `GITHUB_BACKUP.md`。

## 结论与边界

**本轮实现验收通过。** 已实现独立只读评价入口和具有明确文献出处、公开近似假设的确定性节点选择。完成两种子×两方案×8GS，共32GS物理尝试，新增D/S/T梯度均为0。没有启动正式训练、168步完整对比、静态部署或八场景实验。

**这不是论文原算法的逐项原样复现，也不是正式性能比较完成。** 原论文采用容器可用时间，本项目采用共享CPU和动态资源分配，二者不等价。这里保留MECTF的完成时间组合结构，以当前已承诺工作量估计虚拟工作清空时间。适配的长时间性能与误差尚未验证；成熟D/T没有针对该调度器重新训练。

## 一、文件和成果保护

修改前封存11,550个文件，合计13,709,823,125字节，包含原有已跟踪源码、配置、EXP114及EXP115现存结果、best/last和完整学习状态。执行后逐文件重新计算SHA256，**变更0项**。不是只核对时间戳或文件大小。

- [完整保护清单](../../runs/results/comparison_evaluation/public/protected_files.json)
- [执行后复核](../../runs/results/comparison_evaluation/public/protected_after.json)
- 原始封存清单SHA256：`961a3f0618cedd04eac5507de6653e6319335d4052ba0d9ecfd994b87cc6257f`。
- 本轮未修改 `configs/frozen/`、生产训练入口、KKT、事件仿真、Reward、EXP115模型及结果。既有未跟踪文件也没有清理或提交。

实际加载EXP115分阶段方案对应种子的last，而非best：

| 种子 | 本地文件 | SHA256 |
|---|---|---|
|20261113|`runs/results/EXP115/multi/seed20261113/models/last.pt`|`657162537f6e0d59d6fb8a5953013e35f6248126f6c19baa3812a50ceb1220ad`|
|20261117|`runs/results/EXP115/multi/seed20261117/models/last.pt`|`07dc7039ff1a56c9204016019e003488fad6da21d0136fea0b45f44449b139c3`|

## 二、复用关系与隔离设计

新增运行源码仅在 `comparison/`：

| 新文件 | 职责 |
|---|---|
|`comparison/evaluate.py`|预登记、零GS核验、独立进程编排、预算和结果身份核验；无训练选项|
|`comparison/readonly_evaluation.py`|冻结检查点恢复、只读推理代理、调度回调、写入守卫、完整状态前后核验|
|`comparison/deterministic_scheduling/method.py`|纯数值节点选择，无仿真器与未来事件入口|
|`comparison/deterministic_scheduling/test_method.py`|手算、掩码、并列、因果输入及非法物理量测试|
|`comparison/deterministic_scheduling/__init__.py`|方法导出|
|`comparison/evaluation_report.py`|仅从真实结果汇总、绘图与生成轻量归档|
|`comparison/protect_results.py`|新输出目录首次使用前封存源码、成熟模型和历史结果SHA256，不覆盖已有清单|
|`comparison/deterministic_scheduling/README.md`|文献对应、假设和局限|

依赖方向为 `comparison → edge_joint/edge_d/edge_s`；主训练入口没有新增对comparison评价代码的依赖。环境创建复用 `matched_service.world`，D/T观察复用 `timing_physics.observation`，普通24秒物理窗口和真实终点使用 `timing_physics.step`，跨窗结算及快照使用 `physical_checkpoint`，没有复制推进循环或KKT实现。

每种子每方案独立子进程；进程级全局环境适配不跨方案共享。源码命令从项目根目录启动，运行结果、计划、随机运行状态、检查点及临时工作文件分别落在 `jobs/<方案>.<种子>/`。子进程写入审计拒绝向其专属目录以外写文件。

完整学习状态哈希包含D、价值基线、S及其target/优化器、D优化器、T及target/优化器、版本化Replay、训练计数、采样RNG、行为RNG和全局RNG。额外核对网络模式、参数梯度标志和已有梯度。四项运行均前后相同；源检查点前后SHA相同。原模型历史更新计数D=672、价值基线=672、S=43008、T=3214保持不变。

原方案复用原S的 `team_q` 与masked argmax，包含原资源先验；仅绕开会增加训练动作计数的外层包装，实际调度次数单独审计。确定性方案不调用S推理：S网络前向守卫触发即报错。Tensor反向传播、Adam步进和梯度记账也均拒绝调用。S完整状态仍保留，T版本描述没有被改写成新训练版本。

## 三、原论文与必要物理适配

依据：Chen, Du and Zhu (2024), *Mobility-Aware Task Offloading and Resource Allocation in UAV-Assisted Vehicular Edge Computing Networks*, Drones 8(11),696。[官方全文及DOI](https://www.mdpi.com/2504-446X/8/11/696)，第4.4节、公式(32)–(33)。

原式结构为 `ECT=max(TT,EAT)+ET+DT`。本实现的TT为沿固定有向路由逐跳求和的 `(当前剩余链路工作+阶段输入量)/链路容量`；EAT替代量为 `(当前CPU剩余工作+已分配在途CPU工作)/CPU容量`；ET为阶段CPU工作/容量；DT为0。精确并列按合法节点编号升序。无线入口已在首次调度前执行，不重复计算。

论文的平均容器启动/等待时间和平均容器计算速度，不能直接等同于本项目共享资源。工作量除容量具有当前负载清空的物理含义，但不是实际独占等待时间。在途任务到达时刻、后续新请求和共享资源变化可能导致误差。链路估计也只是当前工作量近似。详细公式、单位与限制见[方法说明](../../comparison/deterministic_scheduling/README.md)。

没有加入容器启动延迟、车辆/UAV位置、移动预测或返回传输；没有修改任务顺序、部署规则、资源费用或物理执行。估计器只接收不可变数值快照，不接收事件堆；不推进事件、不运行候选节点反事实、不读取未来真实完成时延。

## 四、预登记及零GS验证

固定使用EXP115的 `test.0` 两种子原外生键和用户计划，仅截取最初8个普通窗口，不按表现选择新场景。此场景已属于历史测试，本轮仅用于工程复现，不能称为未见场景泛化验收。

计划32GS，硬上限64GS。按原方案两种子先运行并核对历史证据，再运行确定性方案。严格浮点比较容差 `atol=1e-10, rtol=0`；请求身份、动作和部署使用精确比较。

[零GS记录](../../runs/results/comparison_evaluation/public/zero_gs.json)覆盖：4项纯方法测试、两种子完整检查点恢复、全部28阶段合法选择、28×32矩阵RAM/SSD合法性、32节点/104有向链路、原S推理与随机流逐项一致、只读代理序列化、零事件完整物理状态往返、完整学习状态及模式不变。

原方案实际8GS前缀还与工程清理保存的9GS物理证据比较：前8窗的请求、T动作/Q值、候选/执行矩阵、阶段节点调度统计一致；已完成截止结算的前7个请求批次Reward、E2E和费用一致。没有把历史第9窗才完成的结算提前移到新第8窗。[Seed13](../../runs/results/comparison_evaluation/public/baseline.20261113.json)、[Seed17](../../runs/results/comparison_evaluation/public/baseline.20261117.json)。

## 五、实际短测结果

每次运行物理推进192秒，代表8个2小时宏观周期的业务窗口；并非逐秒模拟16小时。第8批的截止评分时刻为200秒，故仅前7批已结算；没有补8秒tail。E2E按真实请求分子/分母计算，Reward保留原环境每窗定义。

| 种子 | 调度 | 全部到达 / 已评分 / 待评分 | 已评分请求完成及惩罚E2E(ms) | 完成P99(ms) | 原Reward均值 | 截尾/严重负Reward/drop |
|---|---|---:|---:|---:|---:|---:|
|20261113|原学习型S|2815 / 2371 / 444|346.278916|504.454819|-3.547507|0 / 0 / 0|
|20261113|确定性适配|2815 / 2371 / 444|344.235191|495.602668|-3.527788|0 / 0 / 0|
|20261117|原学习型S|6215 / 5615 / 600|403.286107|614.237692|-4.149707|0 / 0 / 0|
|20261117|确定性适配|6215 / 5615 / 600|402.965043|597.562630|-4.145542|0 / 0 / 0|

四项已评分请求完成率均为100%。当前物理前缀末端仍在途的请求依次为1、1、11、10个，它们不是伪造的终局失败。444/600是整批待截止评分请求数，其中多数已经真实完成，不能与在途数混淆。完整快照与未评分行均保留。

两方案按 `(请求ID, 用户ID, 到达时刻, 服务, 接入节点)` 逐条完全配对，计划身份一致。Seed13各8094次合法阶段选择，其中1934次节点不同；Seed17各17519次，其中11676次节点不同。确定性方案合计25613次选择，学习型S前向次数为0。原方案前向次数恰好等于实际调度次数。所有实际阶段顺序核验通过。

8个物理窗口的部署与费用：

| 种子/调度 | 第2～8步T动作（0 KEEP，1 REDEPLOY） | 持有费 | 后续切换费 | 前缀末CPU剩余工作 |
|---|---|---:|---:|---:|
|13/原S|0,0,0,0,0,0,0|0.639474|0|0.909387|
|13/确定性|0,0,0,0,0,0,0|0.639474|0|0.909387|
|17/原S|0,1,0,0,1,0,0|0.975164|0.003920|8.291129|
|17/确定性|0,0,1,0,0,1,0|0.976357|0.003560|6.908344|

Seed17的T动作时刻也随真实调度反馈发生变化，没有人工保持其动作相同。两方案的后续物理状态、候选和队列可以自然分化；不能宣称每次节点选择面对相同物理状态。Seed17确定性方案在已评分7窗的总费用0.918892，略高于原方案0.918036，因此不能仅凭短测时延较低宣称全目标优势。

资源工作守恒最大绝对残差小于 `1.8e-11`，容量分配最大残差小于 `5.7e-14`。均通过原引擎约束。CPU工作与链路工作单位不同，未将它们相加冒充任务数。

![逐点原Reward及请求E2E](../../runs/results/comparison_evaluation/public/raw_reward_e2e.png)

![物理前缀资源与在途请求](../../runs/results/comparison_evaluation/public/physical_prefix.png)

图按种子分面，不跨独立回合连线；所有真实点保留，未平滑、裁剪或删除失败样本；第8批未评分区域明确留空。底层逐点分子分母见 [raw_scored_cohorts.json](../../runs/results/comparison_evaluation/public/raw_scored_cohorts.json)。

## 六、工程问题、恢复与预算

1. 零GS序列化发现只读代理在反序列化填入属性前触发 `KeyError('original')`。修正为正确的AttributeError探测语义，保留失败记录，完整往返通过；无物理消耗。
2. 第一项原方案Seed13已完成8GS后，摘要尝试读取未评分第8批尚不存在的 `requests` 字段而失败。物理结果和完整状态都已落盘，学习状态未变化。仅修正摘要从真实 `arriving_users` 统计到达数量，并通过限定恢复入口校验快照、原协议、完整结果和attempt账本后补交摘要。**没有重跑这8GS，没有额外梯度**。原failure和旧协议继续保存。[恢复证据](../../runs/results/comparison_evaluation/public/proposed.20261113.publication_recovery.json)。

实际开始物理执行为16:46:29，最后物理窗口结束16:50:36（北京时间）。四次推进实测约5.68、11.99、5.00、11.71秒，合计约34.38秒；整个工程流程还包括模型读取、零GS恢复、存储和哈希核验，不能把物理推进耗时当成全部墙钟。

总尝试32GS、完成32GS，全部失败尝试已包含，无重复记账。没有消耗剩余32GS。四份完整快照随后再次成功加载并核对物理与学习身份，增加GS=0：[快照恢复证据](../../runs/results/comparison_evaluation/public/snapshot_restoration.json)。

## 七、复现入口与后续完整评价

依赖使用项目现有Python环境（torch/numpy/matplotlib/cloudpickle），从项目根目录执行；不依赖特定机器的Python绝对路径：

```powershell
python -B -m comparison.protect_results
python -B -m comparison.evaluate --phase prepare
python -B -m comparison.evaluate --phase preflight
python -B -m comparison.evaluate --phase run
python -B -m comparison.evaluate --phase report
python -B -m comparison.evaluate --phase verify-protection
```

当前结果目录已完成，`run`核验已完成receipt后跳过，不重复物理执行。源码身份不符或存在未审计失败时拒绝自动重跑。原先已处理的摘要错误只对应以下受限入口，现已完成，不应再次调用：

```powershell
python -B -m comparison.evaluate --phase recover-publication --seed 20261113 --method proposed
```

后续**单个168GS确定性评价**的准确命令如下，仅提供入口，本轮没有执行。必须在用户下一阶段明确启动时使用独立目录和新预算，不占用本轮剩余额度：

```powershell
python -B -m comparison.protect_results --root runs/results/comparison_evaluation/full168_seed13
python -B -m comparison.evaluate --phase prepare --root runs/results/comparison_evaluation/full168_seed13 --periods 168 --limit 168 --seeds 20261113 --methods deterministic
python -B -m comparison.evaluate --phase preflight --root runs/results/comparison_evaluation/full168_seed13
python -B -m comparison.evaluate --phase run --root runs/results/comparison_evaluation/full168_seed13
python -B -m comparison.evaluate --phase report --root runs/results/comparison_evaluation/full168_seed13
```

此时按 `periods=168` 进入原真实终点并执行原8秒tail；协议中的prefix说明描述默认8步短测，不适用于168步终点。若后续要两种子两方案完整配对，需单独登记672GS，不能把单项168GS预算扩充为四项。完整模式尚未实际验证，本轮不声称其长时结果已通过。

## 八、可独立接手的证据位置

- 本地原始结果：`runs/results/comparison_evaluation/jobs/<方案>.<种子>/episodes/`；完整请求身份、逐次调度数据、快照均在相同job下。
- 本地快照：`states/<方案>.<种子>.resume.pkl`，包含真实未完成任务和资源队列；不是摘要JSON重建的队列。
- 轻量GitHub证据：`runs/results/comparison_evaluation/public/`，只提交协议、摘要、物理窗口统计、原始曲线、哈希与恢复凭据；不含模型、完整请求账本和大型快照。
- 未实施：168步正式比较、跨场景泛化、针对确定性调度的D/T匹配训练、静态部署和八场景工程。本轮到此结束。
