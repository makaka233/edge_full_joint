# EDGE_JOINT 物理仿真底层重构：严格同源与正式长时序验收进展

**冻结研究身份**：2026-12-11 P9/V1 物理＋正式 UserPlan＋P7/P8 训练迁移候选。**状态：候选，未完成正式高负载双种子168/336 GS与原Python-P9多状态物理配对；不得以通过验收的版本名发布。**

## 0. 不允许改变的研究语义

- 网络32节点/52无向链路/4区域、10类服务/28串行阶段；每GS物理7200s、真实逐请求事件推进、到达GS账本、跨GS活跃资源、CPU/链路平方根KKT、1.5s请求截止和超时10s附加惩罚。
- Reward保留真实到达GS全部结算样本，原始逐GS Reward/E2E不可平滑、裁剪、抹去严重负峰或删掉失败。
- D输出完整28×32矩阵；合法性基于阶段覆盖+RAM/SSD，不得新加CPU硬掩码或副本配额；S逐阶段决策，每GS一次DDQN更新；D每8GS完整真实信用更新；T 32GS梯度预热、每8GS检查更新；宏观T每168GS学习时域终止，**物理状态永不因为T时域结束而重置**。
- 未修改训练Reward权重、阶段参数、拓扑、流量强度标准，未替换强化学习算法。

## 1. 目前已实测的严格同源证据

| 验收对象 | 方法 | 本轮证据范围 | 结论 |
|---|---|---|---|
| 原P7调度器 | 从Git提交`733dbbc...`恢复原源码并核对Git Blob SHA；同初始权重、同阶段经验与同Adam状态 | Seed13/14，DDQN Q、梯度、目标Polyak、优化器、resource-Q优势项 | **通过局部单步配对**；不是整个正式负载S轨迹逐动作对齐 |
| 原P8 D/T | 真正调用原`OnlineDTCredit`类并核对源码Blob；同D潜动作、执行信用、T replay和初始优化器 | Seed13/14，D policy-gradient、T DDQN梯度/Adam，168边界终止 | **通过局部单步配对**；不是全部实际训练轨迹的RNG逐位相同 |
| 原UserPlan | 从原源码原类生成 | Seed13/14，182与350GS用户UID/记录/加入退出/活跃集及20维预测摘要 | **通过受测两种子及配置** |
| 原LongDemandWorld | SHA验证原Python类、在相同外生状态中直接执行并生成带UID的真实请求 | Seed13/14，完整336GS宏观状态与每GS短时间片请求抽样 | **通过全宏观时域及抽样片段**；没有把数千万请求全部逐条源对照 |
| C++物理内核恢复 | 真实原生事件状态；常规/合法严重过载，KEEP/REDEPLOY，跨7200s请求 | Seed13/14 ×2场景，与不同推进分块、磁盘恢复比较 | **通过自引擎变形/守恒测试**；尚非原Python P9源物理配对 |
| 336GS低流量诊断 | 双种子×336GS持续物理推进及Seed13跨168GS完整checkpoint恢复 | `traffic-scale=0.0001` | **通过工程时钟/恢复**；不能替代正式性能证据 |

- **新增完整7200秒源需求抽样校验**：原`LongDemandWorld`与适配器使用相同真实随机流生成Seed13/14各前两GS共681,692个请求，时间戳/UID/接入/服务类型逐项一致，每GS请求流SHA256相同；证据`evidence/full_7200s_original_demand_pair/full_period_source_arrival_parity.json`。仍未对所有336GS全部请求作两次全量枚举。

新增`tests/test_p7_source_direct.py`、`test_p8_source_direct.py`、`test_userplan_source_direct.py`、`test_demand_source_direct.py`、`test_physical_state_metamorphic.py`、`test_p9_tape_comparator.py`及`source_reference/`（全部原文件有Git Blob身份）。当前自动测试**49项**，最新正式构建结果以`acceptance/strict_unit_tests_official.log`或外层单独测试日志为准，不能将未执行的检查标通过。

## 2. 尚未完成的两个P0实体验收

**P0-A 原Python P9 vs C++逐事件物理配对：仍未通过。原Python/C++对称逐事件trace导出器目前尚未实现。** 同一真实到达时间带UID请求、同一个合法/坏合法部署及确定S动作序列，需从原P9参考引擎和C++导出相同结构的按请求/事件/快照排序JSONL，包括关键CPU、链路分配、1.5s deadline、完成/失败、阶段选择、残余工作量、事件顺序、边界状态以及真实Reward；以`python scripts/compare_p9_tapes.py original.jsonl adapted.jsonl --minimum-records 1000 --output acceptance/p9_direct_comparisons/<case>.json`逐字段对照。必须覆盖：`normal_low`、`normal_high`、`legal_bad_overload`、`keep_redeploy`、`deadline_boundary`、`learned_S`、`full_state_resume`。缺失参考引擎运行输出时，比较器保持未通过。自引擎恢复、单步公式与先前其它版本的A/B对照均不能冒充本候选同源物理严格配对。

**P0-B 正式20请求/秒双种子168/336 GS：仍未完成。** 每个Seed13/14必须执行独立168GS+相同初始化的真正连续336GS，336须可在168GS停止后全物理/模型/优化器/回放/随机状态恢复。168GS独立运行末尾+1.5s结算与336GS继续下个周期有真实动作/到达竞争差异：只要求GS0–166原始成绩、前168GS未结尾的物理checkpoint及工程账本严格一致；不要强行比较GS167不同末尾结算。比较GS336完成所有到达GS账本及真实失败，按物理7,200s持续推进，保存原始逐GS Reward/E2E/超时、真实副本数与KEEP/REDEPLOY，以及每个智能体真实梯度次数。若出现性能瓶颈，应保存首个失败现场，不能降速后宣称正式通过。

## 3. 本次正式负载真实进度

- 前轮Seed13双种子2GS原始验收已经通过；Seed13正式20req/s 10GS（1,832,176请求、90真实超时、S10/D1/T0）展示D首次真实执行8GS信用，但初末Reward/E2E没有获得稳定改善；保持原始负面结果。
- **Seed13正式20req/s连续40 GS前缀已完成（PAUSED）：** 物理时间288,000s、实际到达7,094,124请求、S40/D4/T1、最大守恒误差4.22e-10、峰值RSS2,130,168KiB。真实到达GS0..38已结算6,872,596请求、其中316次超时，Reward范围[-3.9941648202,-3.4692394690]。GS39仍未结算，不能写40行已完成Reward或隐瞒最后一批请求。证据`evidence/formal40_seed13_partial/seed13_settled_39gs.csv`及SHA收据。
- **Seed14正式20req/s连续40GS前缀已完成（PAUSED）：** 物理时间288,000s、真实到达5,959,550请求、S40/D4/T1、最大守恒误差3.81e-10、峰值RSS2,099,456KiB。前39个已结算GS共5,803,359请求、32次真实超时，Reward范围[-3.4585572118,-3.0540291415]；GS39仍待结算。证据`evidence/formal40_seed14_partial/`。
- 当前环境容器可用约5.81GiB RAM/5 CPU，preflight按至少8GiB RAM的官方双并行验收守门，因此报告`NOT_READY`。正式高负载双种子1008个GS合计约1.45亿名义到达请求，不应在低内存、短会话中假称完成。用户更高内存的独立Linux/WSL训练机可执行完整验收。

## 4. 在合适Linux/WSL硬件上严格执行

```bash
python -m pip install -r requirements.txt
bash run.sh prepare
bash run.sh check  # 需全部通过
python scripts/preflight_official.py --enforce --min-memory-gib 8 --min-disk-gib 8 --output acceptance/preflight_official.json
# 要先产生7项原P9严格物理配对的真实trace与PASS收据。
# 双种子各独立168GS；独立的336GS先真实运行168GS，再完整恢复至336GS。
bash scripts/run_official_acceptance_parallel.sh
# 对每种子各168/336完整真实GS严格审计
python scripts/validate_official_metrics.py results/formal168_seed13_14 --seeds 13 14 --steps 168
python scripts/validate_official_metrics.py results/formal336_seed13_14 --seeds 13 14 --steps 336
# 全部条件合格才生成PASS，否则BLOCKED并明确缺项
python scripts/release_gate.py --strict
```

以上命令绝不可原地覆盖历史日志。只有`release_gate.json` status=PASS、原始Evidence与版本SHA均归档，才允许向GitHub独立`simulation-core-rebuild-verified`发布源码、配置、测试、轻量证据和验收报告；**不上传模型权重、优化器检查点、数千万请求trace**。暂不进入需求/仿真配置和Agent算法优化；工程通过也不能声称已学习收敛。

## 5. 下一阶段研究接口准备（非本轮改变）

冻结一个**工程已验证**的物理/Reward/生命周期/训练时钟基线后，把环境可学习性与算法优化分为两个可复现的独立研究阶段：

- 环境设计审计：原始Reward在32、48、64、104GS同步跳变是否消失；静态部署与动态部署是否有由真实负载持续变化带来的有效物理差异；长短时间尺度各自的可观测和不可观测信息；是否存在流量进程被源迁移失真、环境固定偏好KEEP的结构性问题。仅使用明确可审计的需求参数改动做对照，不修改算法奖励制造优势。
- 算法贡献研究：固定同一物理状态和外生需求，用配对冻结S比较D不同时期部署的**位置收益**，不能只比较副本数量；冻结D比较学习S与确定性S；T对照始终KEEP/固定周期REDEPLOY比较E2E、持有和切换成本，正式长序列证明长期净收益。三模块奖励来自相同真实物理请求账本，不可删掉失败或只优化初始几十GS。
- 收敛验收：多种子从随机参数出发、足量训练更新、独立测试原始Reward/E2E及极差尾部；无未经证实的“收敛”宣称。未来五种子×5040GS需要连续训练入口与多天用户计划延伸、独立五进程工程资源验证，当前336GS入口不能直接传5040。
