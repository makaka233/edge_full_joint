# 工程清理、依赖解耦与最小主工程交接

本轮完成当前主线解耦、历史文件归档及有界等价性验收。没有启动正式训练，没有实施EXP116八场景，也没有新增算法或比较方案。**本轮结果是工程验收，不是新的学习收益或收敛结论。**

## 版本、范围与保护

- 清理前EXP115实际本地和远程HEAD：`8a00af7285533d33826b3cba3da1b70122990601`，不是假定较早的EXP115提交。
- 已建立并核验远程恢复分支：[`backup/pre-engineering-cleanup-20261204`](https://github.com/makaka233/edge_full_joint/tree/backup/pre-engineering-cleanup-20261204)，指向上述提交。
- 清理分支：[`engineering/minimal-mainline`](https://github.com/makaka233/edge_full_joint/tree/engineering/minimal-mainline)。交付提交及远程核验凭据见本目录`PUBLICATION.json`。
- EXP114冻结提交保持`4dfa0f09ba6f3ae36051d461569cc5615d089cd6`。
- 开始时未发现运行中的训练；未启动任何正式训练。本轮新物理尝试181GS，其中180GS完成、1GS失败；上限240GS。
- 初始Git状态、未提交补丁及受保护文件清单保存在本轮结果目录。已有的日志/备份回执修改、两个历史stopped.json删除及未追踪用户文件未被伪称为本轮研究修改。
- EXP116代码、结果和研究目录在本轮开始时已经撤回，无法复现当时错误。结论是**原因未确定**，不从文件数量推断根因。

`protection_after.json`核对16,136个现存EXP112/最终验收、EXP114、EXP115文件的大小和mtime，全部不变；18个关键EXP115模型/完整状态SHA256与前次保护清单完全相同。本轮没有删除任何模型、请求账本或物理快照。

必须披露：此前单独经授权的磁盘清理已删除部分EXP112及更早实验的大型二进制和账本。这发生在本轮之前；Git代码不等于原始二进制备份，不能声称这些已删除数据仍可原样恢复。EXP114/115现存成果受保护，本轮没有扩大删除范围。

## 具体整理结果

1. 将EXP115实际调用的通用功能移入正式包，普通训练/评价不再导入`exp112_engine → exp107_engine → exp105_common → exp104/100/088...`链。
2. 冻结配置存放`configs/frozen/`，不再为构造环境读取EXP043/112/113/114结果协议。`world.json`和`experiment.json`保持原样，按原顺序应用已冻结适配。
3. 279个历史脚本、旧测试和旧比较入口移至本机`runs/archive/legacy/engineering_cleanup_20261204/`；额外289个已跟踪历史`research/*/raw/`证据文件同样归档，约213.01MiB。原研究报告、协议与关键结论保留。
4. 9,227个历史`runs/`产物退出当前Git跟踪，归档索引继续跟踪。本地文件仍在原目录；没有修改历史提交或运行Git垃圾回收。
5. 根README、PowerShell/Unix入口现在指向`python -m edge_joint`。两方案可分别启动，结果隔离；聚合方案始终没有T。
6. 未经核验的未追踪文件（如旧绘图脚本、用户工作区、未追踪研究笔记）保留，未混入提交。没有为了清理整齐而删除未知依赖。

逐文件路径、SHA256和恢复提交见`archive_manifest.json`、`archive_data_manifest.json`及`runs/archive/PATH_INDEX.csv`。本机归档不作为普通Python导入路径；旧实验应从远程恢复点获取完整对应版本，不混用新旧运行入口。历史报告内的旧链接未逐篇改写，查阅归档数据时按索引或远程历史提交解析，避免改写历史结论。

精简前Git跟踪10,284文件、3,834,227,938字节（约3.57GiB），其中脚本240、runs条目9,228。精简后主清理提交569文件、约30.42MiB，包含保留的历史报告与本轮轻量证据；准确清单见`counts.json`，随后发布回执另计。这里统计的是版本化活动工作树，不是.git历史体积或整台磁盘占用。本地旧数据归档保留，不宣称释放了相同数量的磁盘空间。

## 运行时结构与来源

|当前模块|职责|原来源|
|---|---|---|
|runtime.py|有效配置、环境构造、统计及数值辅助|EXP093配置、EXP100/104/105共用函数|
|matched_service.py|两组织模型、D/S训练、资源/计划适配|EXP115原实现，替换导入与持久化入口|
|service_engine.py|T延迟结算、版本化Replay、预算和结果提交|EXP105/107/112原流程|
|timing_physics.py|动作前特征、原事件窗口推进|EXP084/085/088原函数|
|physical_checkpoint.py|真实队列/回调/RNG快照、连续T执行|EXP106实际运行与恢复代码|
|checkpoint_io.py / runtime_io.py|持久化、进程锁、有限IO重试|EXP112/115已验证机制|
|experiment.py|阶段、固定评价、独立测试与事务提交|EXP115正式执行顺序|
|validation.py / reporting.py|零GS、隔离烟测、真实原始曲线|EXP115检查和绘图能力|

提取来源的原文件行范围和SHA256见`extraction_sources.json`。移除的是旧实验目录读写、报告导入、故障专用分支和运行入口依赖，不是重新设计物理或学习算法。

迁移前实测导入113个项目模块，其中64个`EXP`脚本；当前主线初始化/检查导入51个项目模块，历史`EXP`脚本为零。静态潜在依赖扫描的数量与实测导入口径不同，不混用。

未全面拆分既有低层算法模块内部的兼容函数；这些最小必要模块继续保留，避免把清理变成新算法重构。现存测试也有历史兼容性测试，本轮只运行下列明确零GS测试，不将未知测试套件隐含的物理调用排除在预算之外。

## 冻结环境与算法身份

`configs/frozen/identity.json`记录资源表、work060配置、生命周期、有效学习参数和负载目录的来源/hash。

- EXP114资源表SHA256：`072eeeb9b6d251ea4249ccfef7cff35fa87d603d61e9e7c185df754d468154d1`，原文件逐字节复制。
- 32节点、52无向链路/104有向资源、10服务、28阶段、2500～4500动态用户不变。
- 原CPU/有线资源分配、最短路、RAM/SSD合法性、Reward、阶段奖励、T效用、24秒窗口和终点8秒tail不变。
- 分阶段D输入28×32×39、输出92，S输入24，T输入74。聚合D输入10×32×39、输出38，S输入19；没有T网络、优化器或Replay。
- 聚合CPU/RAM/SSD分别求和，内部通信零；每请求一次调度和一次CPU计算。分阶段保留实际阶段顺序及跨节点传输。
- 原D/S短8步真实终止回合、T连续168步及每8步持续更新语义不变。正式7056GS/种子的任务表和固定随机键按原EXP115生成。
- 模型更新预期仍为分阶段D/价值基线672、S43008、T3214；聚合D/价值基线882、S56448。不会把相同GS称为同样D/S更新机会。
- 原16个已结算步持续严重积压训练停止规则保留；有限评价性能失败继续记录，工程身份/非有限/守恒异常停止。

原`docs/ORIGINAL_PHYSICS_AND_S_SHA256.json`早于已验收的S/replay修改，旧测试因此最初报错。核对表明当前S/replay与清理前EXP115提交完全相同，物理/KKT等文件也未变化。本轮保留旧manifest，将当前回归测试明确指向EXP115基准fixture，未改S/replay或将旧失败删除。见`physical_sources.json`。

## 零GS和真实验证

5项零GS单元测试通过：四模型初始随机参数、有效配置、请求流/计划/运行物理身份与迁移前fixture一致；冻结文件hash；原KKT数值与资源和；S结构与Replay年龄规则；EXP115底层源文件身份。

独立preflight还通过两种合法部署矩阵、D/S/T输入输出、动作掩码、聚合守恒、同请求流、优化器/target/RNG往返、持久化IO检查。普通烟测进程设置文件访问守卫：读取`runs/results/EXP*`即报错，实际112GS烟测通过此守卫，证明不依赖历史结果目录。

### 四个成熟模型的迁移前后配对

恢复EXP115两个方案两个种子的真实last完整学习状态，模型/优化器/Replay完整摘要检查通过，不以随机初始化替代成熟模型验证。

预登记数值容差atol=rtol=1e-10；离散行为及请求流hash要求完全一致。实际405,071个数值比较最大差为**0**。仅排除墙钟profile和运行名字/协议元数据，不排除真实物理时延或费用。

分阶段每个版本执行9个普通窗口，评分前8个请求批次，第9批仍按真实未结算状态保留，不伪造终止/tail；聚合每版本执行8步真实终止回合及原8秒tail。共68GS。下表为迁移后数据，迁移前相同；这是迁移等价性短测，不是两系统的论文性能结论。

|组织|种子|评分请求数|完成E2E ms|惩罚E2E ms|P99 ms|Reward和|总费用|严重步|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|multi|20261113|2815|347.320269939|347.320269939|511.567905097|-28.441298083|0.679440736|0|
|multi|20261117|6215|400.303716390|400.303716390|613.085045724|-32.893824299|1.039977270|0|
|mono|20261113|2815|351.965035644|351.965035644|524.258222252|-29.145164407|1.024198703|0|
|mono|20261117|6215|441.920910429|441.920910429|752.699092972|-36.230132690|1.070698804|0|

![迁移前后原始逐点配对](../../runs/results/ENGINEERING_CLEANUP/figures/paired_raw.png)

逐请求ledger、部署矩阵、动作、Reward、成本、队列与请求流全部比较，结果见`equivalence.json`。完整账本只在本机，GitHub保留轻量结果与图。

### 真实训练烟测与恢复

|组织|物理GS|D|价值基线|S|T|
|---|---:|---:|---:|---:|---:|
|分阶段|96：DS8、T80、冻结评价8|1|1|64|32|
|聚合|16：DS8、冻结评价8|1|1|64|不存在|

烟测112GS用时96.414秒（含自身检查和保存，不代表正式训练固定吞吐）。真实T在72步保存，加载全物理状态后继续到80步，更新从16增到32；KEEP/REDEPLOY两路径均运行。更新后D/S/T参数hash改变，冻结评价完整学习状态不变。聚合实际调度数与一次完整作业语义核验通过，内部通信为零。

与已有EXP115相同烟测记录额外只读比较：D/S/T、target、价值基线参数hash相同；D/S优化器、T优化器和实际采样/行为RNG状态相同。不能声称整个跨进程state字节相同：Python/NumPy进程全局初态不同，T记录中的源码版本hash、路径、日志及Replay版本标签也不同；这些差异记录在`gradient_equivalence*.json`。每一次保存恢复在各自进程协议下则要求完整状态严格一致。

归档后再次零GS加载当前完整物理快照，next_period=81、T更新32，完整队列、回调、请求与学习状态指纹一致，导入历史EXP模块为零，见`final_restore.json`。

![分阶段原始烟测](../../runs/results/ENGINEERING_CLEANUP/standalone/smoke/multi/figures/smoke_multi_training.png)

![聚合原始烟测](../../runs/results/ENGINEERING_CLEANUP/standalone/smoke/mono/figures/smoke_mono_training.png)

所有原始点保留，各独立物理回合分开绘制。T烟测第80批尚未最终评分，保留pending记录，不提前构造其最终Reward；图中已结算T点为训练GS9～87，前面的DS为1～8。绘图修正只更正烟测横轴偏移，未更改原记录/算法。

### 失败与预算

首个迁移后分阶段短测在第一窗口出现`sim.core`属性错误，是代码提取时错误替换`sim.c`的日志插桩问题。1GS尝试被计账，0个完整窗口和0次梯度更新；修复为原`sim.c`后仅补做该未完成工作，失败标记未删除。没有因性能不好重试。

本轮总尝试181GS＝68配对＋112烟测＋1失败，完成180，上限240。剩余59GS没有继续消耗。所有attempt和gradient记录保存在结果目录；未执行168步成熟模型全回合迁移对照或7056步新训练，不由短测宣称完整长训重验。

烟测后仅改变绘图偏移和移出未导入的旧`joint_timing.py`；原烟测协议/hash保留，差异明列`post_smoke_source_changes.json`，最终主线另做零GSpreflight，未静默覆盖原身份。历史的任意未完成EXP检查点不支持未经审计直接改名成新协议；当前主线自身完整恢复已验证，已有EXP115完整last用于冻结评价已验证。

## 可运行入口与操作边界

```powershell
python -m pip install -r requirements.txt
python -m edge_joint --phase prepare --output runs/results/mainline
python -m edge_joint --phase check --output runs/results/mainline
python -m edge_joint --phase smoke --output runs/results/mainline
python -m edge_joint --phase report --output runs/results/mainline
python -m unittest discover -s tests -p test_mainline.py -v
python -m unittest discover -s tests -p test_original_fidelity.py -v
```

烟测将消耗新的112GS，已有成功记录复用；本轮不再次执行。正式训练只有用户明确运行以下命令才会开始：

```powershell
python -m edge_joint --phase train --arm multi --seed 20261113 --output runs/results/mainline
python -m edge_joint --phase train --arm mono --seed 20261113 --output runs/results/mainline
python -m edge_joint --phase pause --output runs/results/mainline
python -m edge_joint --phase resume --arm both --output runs/results/mainline
```

当前CLI将不同组织/种子放在独立进程中顺序执行，不使用多线程共享仿真全局变量。记录日志、事务、物理/梯度预算、完整恢复状态，错误停止而不循环重启。T尺度由实际训练数据封存，不能读取测试数据重新标定。根目录PowerShell包装脚本已更新，但本机脚本签名策略拒绝执行未签名文件；直接使用上述Python命令。本轮不修改系统执行策略，也不把包装脚本受阻描述为训练失败。

冻结成熟模型评价示例（执行168GS，未在本轮再运行）：

```powershell
python -m edge_joint --phase evaluate --arm multi --seed 20261113 --scenario 0 --checkpoint runs/results/EXP115/multi/seed20261113/models/last.pt --output runs/results/frozen_evaluation
```

`--arm mono`使用对应聚合checkpoint。输出目录拒绝直接使用历史EXP目录；请保持新的独立目录。报告本轮证据无需物理执行：`python scripts/engineering_compare.py`（完整本地配对账本存在时）。迁移前重放辅助工具从指定Git提交读取历史模块，仅用于工程对照；不进入主运行时依赖。

## 五项最终判定与局限

1. **显著简化：通过。** 历史链式脚本不再用于主线；历史结果退出活动跟踪；正式包与配置可独立使用。
2. **物理/算法保持：在本轮验证范围通过。** 冻结配置、低层源码、四个成熟模型的实际行为一致，真实训练梯度结果也与既有烟测模型一致。
3. **独立运行：通过。** 零GS、112GS真实训练闭环、完整保存恢复、冻结评价及图表输出均执行。
4. **本轮历史保护：通过。** 所有已存在受保护成果不变，远程清理前恢复点存在；但此前已删除的EXP112二进制无法由本轮恢复，不能承诺所有旧数据完整。
5. **继续研究基础：具备。** 新场景未来可通过独立适配接入；本轮不实现或启动EXP116，不自动扩大训练。

没有以更漂亮的Loss/Reward为验收，也未声称学习收敛。后续新研究只能在明确授权和预登记预算下启动，不能把本轮烟测权重或历史best改名作为新训练起点。

## 实际保留的主线导入模块

以下来自运行时实测，不含标准库与第三方包。静态模块中仍保留兼容函数，未为追求文件数量删掉未知低层依赖。

- `comparison/monolithic_service/environment.py`
- `edge_d/__init__.py`
- `edge_d/_engine/__init__.py`
- `edge_d/_engine/dynamic.py`
- `edge_d/_engine/edge_rl/__init__.py`
- `edge_d/_engine/edge_rl/agents.py`
- `edge_d/_engine/edge_rl/config.py`
- `edge_d/_engine/edge_rl/cpu_allocation.py`
- `edge_d/_engine/edge_rl/deployment.py`
- `edge_d/_engine/edge_rl/model.py`
- `edge_d/_engine/edge_rl/physics.py`
- `edge_d/_engine/edge_rl/replay.py`
- `edge_d/_engine/environment.py`
- `edge_d/actions.py`
- `edge_d/calibrated_demand.py`
- `edge_d/coverage.py`
- `edge_d/long_demand.py`
- `edge_d/physical.py`
- `edge_d/placement.py`
- `edge_d/policy.py`
- `edge_d/resource_catalog.py`
- `edge_d/rollout.py`
- `edge_d/structure.py`
- `edge_d/training.py`
- `edge_d/user_lifecycle.py`
- `edge_d/world.py`
- `edge_joint/__init__.py`
- `edge_joint/adaptive_physics.py`
- `edge_joint/adaptive_storage.py`
- `edge_joint/adaptive_training.py`
- `edge_joint/checkpoint_io.py`
- `edge_joint/constrained_timing.py`
- `edge_joint/continuous_timing.py`
- `edge_joint/experiment.py`
- `edge_joint/inventory_joint.py`
- `edge_joint/lifecycle_learning.py`
- `edge_joint/lifecycle_recovery.py`
- `edge_joint/matched_service.py`
- `edge_joint/physical_checkpoint.py`
- `edge_joint/placement_state.py`
- `edge_joint/placement_training.py`
- `edge_joint/reporting.py`
- `edge_joint/runtime.py`
- `edge_joint/runtime_io.py`
- `edge_joint/service_engine.py`
- `edge_joint/timing_physics.py`
- `edge_joint/training_safety.py`
- `edge_joint/validation.py`
- `edge_joint/versioned_timing.py`
- `edge_s/__init__.py`
- `edge_s/agent.py`
