# REBUILD173 · 全连接条件部署策略与真实任务训练

2026-12-26，在项目主入口实际构建并启动第一版 Agent-D。训练执行提交为 [9e70770f75f3e8e1177765d7b59f9521ecb456e7](https://github.com/makaka233/edge_full_joint/commit/9e70770f75f3e8e1177765d7b59f9521ecb456e7)，分支 `rebuild/REBUILD173`。后续交接和只读复核脚本不改变本次正在运行的训练代码。日志及清单见[执行日志](../AGENTD_EXECUTION_LOG.md)与[未完成工作](../AGENTD_BACKLOG.md)。

## 首次接手

在仓库根目录读取本机运行状态。原始轨迹、编译产物及模型不上传，以下文件仅在本机结果目录可用。

```powershell
$dir='runs/results/REBUILD173/train_fresh01_seed17301'
Get-Content "$dir/events.jsonl" -Tail 6
Get-Content "$dir/manifest.json"
Get-ChildItem "$dir/*.pt"
Get-Content runs/results/REBUILD173/fresh01_17301.err -Tail 20
```

2026-12-26 10:06:41 UTC 从随机初始化开始，初始进程号32204。训练命令如下。不要在已存在同名运行时重复启动。

```powershell
python -B -u -m training.deployment train --seed 17301 --tasks 2 --threads 4 --run fresh01
```

一次更新对应一个完整168周期任务，两个任务之间沿用本次学习得到的参数。首个环境种子3001665494。训练不读取任何历史模型、部署或回归夹具。启动时先写 `init.pt`，每个周期写轨迹，结清、反传、联合候选检查之后写 `task001.pt` 等参数和优化器快照。`updated` 的 `accepted` 标志才表明策略是否改变。程序当前没有跨进程的半任务续跑命令。若中断，保留全部证据并以不同 ID 从零重跑，不把未观察尾部作为零成本。

## 实施范围

- [合法前缀](../../agents/deployment/legality.py)通过7类资源的16128位覆盖计数动态规划判断可延续性。后缀判定只需要每个未覆盖阶段的一份见证，因为移除冗余不会增加占用。所有真实阶段仍由策略单独选择，可在完成覆盖前选冗余。每个节点的22个位置连续生成，节点和节点内阶段顺序独立随机。训练保持实际顺序、动作和掩码。
- [物理层](../../agents/deployment/physics.py)保留完整24窗、有效标志、接入区域、业务、阶段链、节点和链路身份、物理属性、路由、上一矩阵、跨期剩余状态和上一期物理反馈。704个元素和3296个物理坐标分别形成64维实体表示，每个实体读取全部256条需求历史。4个16维关系通道经点积与tanh形成完整关系张量。每个坐标分别累积此前部署和未部署的状态，保留704位三态直通。资源身份调制逐坐标期望与条件差读出。
- [条件策略](../../agents/deployment/policy.py)在每个自由位置对完整物理期望和差异逐坐标加权，叠加自身偏置、前缀及剩余容量产生的基础倾向。强制位仍写入前缀。只执行实际生成的矩阵。[长期学习](../../agents/deployment/learner.py)分离价值网络与策略参数。使用真实剩余回报、逐前缀物理监督、完整矩阵KL及候选成本代理下降检查。只有候选通过时才更新实际行为策略。校正通路已实现，初始关闭。总计257907个可训练参数。
- [仿真桥](../../simulation/agentd_env.py)按编译器、源码和宏重新构建本轮引擎，使用原有固定调度、动态资源与开放需求。现用反馈依次为704个本期新分派计数、2288个实际进入各有向链路的Mbit、136个资源忙秒和168个期末剩余秒。物理监督分别使用固定线性单位1e4、1e6、7200、7200。更新后出现的观测不能进入同一动作。旧任务保留当前阶段目的地，下一阶段按当时布局分派。
- [训练循环](../../training/agentd.py)对每次部署记录计分请求未完成数量对时间的积分，同时检查其与完成时延和未完成年龄之和一致。新宏取消保护截断。第168次动作后冻结最后布局，在开放背景需求下等待全部原始计分请求完成，尾账并入最后一个成本，末周期物理反馈仍只计7200秒。最终时延截止于最后服务阶段完成。主入口保留离线 accounting 子命令。

## 证据和解释边界

[复现协议](PROTOCOL.md)列出构建、测试、随机种子、更新预算及消融。运行证据位于 `runs/results/REBUILD173/` 下。

| 文件或目录 | 已核验事实 |
|---|---|
| [regression01.log](../../runs/results/REBUILD173/regression01.log) | 16项通过，另1项旧夹具快照测试默认关闭。含原生真实结清、小系统穷举、因果重放、梯度与更新回滚。 |
| [native-feedback-smoke.log](../../runs/results/REBUILD173/native-feedback-smoke.log)、[legacy-clock-regression.log](../../runs/results/REBUILD173/legacy-clock-regression.log) | 新模式真实时钟及旧模式保护分支原生回归通过。 |
| [重载环境专项](../../runs/results/REBUILD173/native_smoke_173271_c7bf9d3a.jsonl) | 末边界164113笔积压，持续开放至仿真55467.72秒，1776572笔计分请求结清。仅测试物理边界。 |
| [integration01](../../runs/results/REBUILD173/check_integration01_seed17391/events.jsonl)、[integration02](../../runs/results/REBUILD173/check_integration02_seed17391/events.jsonl) | 第一次3个候选均拒绝。调整学习率后，同样1745829笔完成，两周期重放最大误差3.58e-7，联合更新平均矩阵KL为0.00057193。短任务与正式训练隔离。 |
| [正式清单](../../runs/results/REBUILD173/train_fresh01_seed17301/manifest.json)、[逐期日志](../../runs/results/REBUILD173/train_fresh01_seed17301/events.jsonl) | 含源码指纹、DLL指纹、真实部署哈希、周期成本、结清与候选检查。 |
| [前32周期独立复核](../../runs/results/REBUILD173/train_fresh01_seed17301/audit32.json) | 从种子重建初始参数逐张量完全一致。7127个自由决策的原始部署、顺序和掩码重现，最大logit误差2.39e-7以内。 |

只读复核脚本 [audit.py](audit.py) 重建行为网络，不执行环境和学习更新。使用 `weights_only=True` 并为版本元数据显式声明 PyTorch 自带的 TorchVersion 类型。第一任务的观测前缀已出现严重积压与恢复。单个种子和任意阶段的机制检查均不能证明稳定承载、高阶规律、泛化或长期收益。还需核验跨期旧副本的常驻资源语义，独立校准校正项，开展同预算对照与留出场景评价。

## 首个真实任务结果

2026-12-26 10:15:38 UTC 完成第一次正式参数更新。训练用时约538秒，包括约507秒采样与结清、20秒反传和10秒候选检查。168个周期累计完成148014272个计分请求，未完成归零，真实总时延35121096534.69952请求秒，含88447941.26请求秒尾账。初始策略平均时延237.281825秒，最高周期末积压256092笔。全体结清不能证明持续承载能力。

- [首任务独立重放](../../runs/results/REBUILD173/train_fresh01_seed17301/audit168.json)复现全部168张矩阵、掩码与顺序，37832个自由位的最大logit误差2.98e-7。
- 首个联合候选通过，平均每张矩阵 KL 0.000357801，95%分位0.000558838，最大logit变化0.00798035。更新前Critic均值−0.02497，实际归一化剩余成本均值209.847。四组物理条件差相对零预测的分数均为负。继续关闭后缀校正。当前数值来自初始网络。
- [更新参数差](../../runs/results/REBUILD173/train_fresh01_seed17301/first_update_delta.txt)及[第二任务的独立复核](../../runs/results/REBUILD173/train_fresh01_seed17301/audit_task2_first3.json)确认更新后的模型生成了第二个环境种子251504329上的实际部署。前三期693个自由位的最大重放误差1.79e-7。继续查看事件流中的第二次结清、候选与结束状态。独立场景时延差不能单独证明改进。
