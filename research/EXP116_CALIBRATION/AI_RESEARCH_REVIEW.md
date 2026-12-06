# EXP116 比较入口校准与 EXP115 运行审计

## 干净的算法开发起点

`development/exp116-clean` 从 EXP116 原始提交 `5dabc081f7ed7a7a67bce2bf984e6b87430451fc` 直接派生。第一笔提交 `102b428e84f3838d0c24ca29c9b13c1da0515912` 只迁入 `comparison/scenarios/jobs.py`、`comparison/scenarios/learning.py`、`scripts/exp116_compare.py` 的已验证修改及本目录的复现脚本。第二笔提交保存本报告。相对 EXP116 前进 2 个提交，落后 0 个提交；新增历史没有引入 DST 研究算法、文件或提交。 [原始 EXP116](https://github.com/makaka233/edge_full_joint/commit/5dabc081f7ed7a7a67bce2bf984e6b87430451fc) · [原校准报告](https://github.com/makaka233/edge_full_joint/blob/6cc7cc109bca755f280eb4ae51d6e85bfa44f637/research/EXP116_CALIBRATION/AI_RESEARCH_REVIEW.md)

本地检出的历史结果与原始提交部分路径重叠，因此保留原检出及其研究文件，通过临时 Git 索引构建开发分支。测试在现有检出运行，先经 Git 确认涉及的源码、配置、测试及复现脚本与干净分支的代码提交逐字节一致。复跑 26 GS 工程烟测后，确定性短评得到 7 次 T 调用、7 次 KEEP、0 次重部署命令和 0 次布局实变；固定周期 7 次命令、7 次实变。参数保持冻结，未标定尺度在零步被拒绝。 [核对回执](../../runs/results/EXP116_CALIBRATION/clean-base.verification.json) · [复跑回执](../../runs/results/EXP116_CALIBRATION/smoke.3/verification.json)

本次复跑 `pytest` 为 113 项通过、14 个子测试通过、1 项失败。整体服务单元测试 21 项通过。已知 SHA256 快照失败继续保留。`agents.py` 的 EXP116 原始内容和本次提交内容均为 `163d4701022145f71e827b0c0832bcb80df214ba8ceb08f736f7e559eedeb2be`，原快照要求 `dae1f92fe806d49431b9f6a5bd5b2f239632b539f5ca8a4a46df7cf779315e6b`。物理模块、快照和测试断言均与原 EXP116 一致。 [测试断言](../../tests/test_original_fidelity.py#L17) · [快照](../../docs/ORIGINAL_PHYSICS_AND_S_SHA256.json) · [pytest 复跑日志](../../runs/results/EXP116_CALIBRATION/clean-base.pytest.log) · [整体服务测试日志](../../runs/results/EXP116_CALIBRATION/clean-base.unittest.log)

以 EXP115 实际运行为本次校准基准，核查 EXP116 原始比较入口 `5dabc081f7ed7a7a67bce2bf984e6b87430451fc`。入口修正和执行证据对应 `a026a006c9c29eebf099d10b90607da924239363`。本轮只复核既有结果并执行工程烟测。EXP116 的正式基准身份沿用原研究交接。 [EXP115 训练协议](../EXP115/PROTOCOL.md) · [EXP116 研究交接](https://github.com/makaka233/edge_full_joint/blob/acc4d0ed047b4644d50d41b51b009fe3dd4d4ce8/research/EXP116_RESTORE/AI_RESEARCH_REVIEW.md)

## 物理、信息与计分口径

| 项目 | 代码与原始记录确认 |
| --- | --- |
| 物理资源 | 32 节点、52 条物理链路、366.918513 CU/s、AP 上行 60.707642–118.069683 Mbps。CPU 为 Finish-PF，有线按剩余数据量平方根分配，无线均分。 [拓扑](../../configs/world.json) · [CPU](../../edge_d/_engine/edge_rl/cpu_allocation.py) · [链路](../../edge_d/_engine/edge_rl/physics.py) |
| 部署与费用 | 新矩阵即时生效，已经派发的阶段继续在原目的地运行。资源量按各节点 RAM/SSD 使用量除以当时可用容量求和，经节点数与资源归一化系数换算。每 2 宏观小时的持有费为 `0.08 × 生效矩阵的归一化资源量`。切换费为 `0.04 × (新增资源量 + 0.25 × 撤销资源量)`，初装单列。EXP116 S5-A/B 同时改变可放置容量和 RAM/SSD 计价分母，费用差异需结合两者解释。 [部署与计价](../../edge_joint/adaptive_physics.py) · [容量适配](../../comparison/scenarios/environment.py) |
| 可用信息 | D 和 T 读取预生成计划中当前和未来 1、3、6 个周期的全网及分区用户数。逐请求到达时间与服务从每期随机流中产生，未进入这组前瞻特征。 [用户计划](../../edge_d/user_lifecycle.py) · [模型特征](../../edge_joint/lifecycle_learning.py) · [请求流](../../edge_joint/matched_service.py) |
| 时延与可靠性 | 每 2 宏观小时对应 24 秒请求流，每个请求群在其窗口结束 8 秒后评分，终点另推进实际 8 秒。完成 E2E 从最终账本中所有实际完成请求计算。全请求惩罚 E2E 按每群评分期限和原失败罚值计算。截尾按截止时是否完成判定，完成比例及终态积压按尾窗后账本判定。`drops` 在该实现中固定写为 0，可靠性应读截尾、完成率和终态积压。 [计分](../../edge_joint/adaptive_training.py#L190) · [汇总](../../scripts/exp090_run.py#L77) |

## 比较入口与优化目标

| EXP116 方案 | 实际执行和优化 |
| --- | --- |
| `adaptive` | 分阶段布局与学习型 S，比较冻结时 D 均值每期解码候选，首期初装、其后 T 贪婪选 KEEP/REDEPLOY，S 贪婪派发。独立 D/S 段用固定 2 小时重新部署。T 段冻结 D/S，使用分期实际持有/切换费和按请求汇总的惩罚时延，目标为 `−C/C0−P/P0`，λ=1、γ=1。 |
| `aggregate` | 整体服务，10 个原子服务的布局，每个请求一次调度，固定 2 小时重部署。D 和 S 分别按原布局目标和原阶段奖赏更新。S 投影为 19 维输入并保留资源先验。 |
| `deterministic` | 分阶段 D/T，S 只在合法节点中按当前计算负荷、路径竞争和下游估计的规则选择，无 S 参数更新。8 步固定周期训练 D，168 步连续路径训练 T。修正后的冻结评价在每期调用 T（首期初装除外）。 |
| `static` | 首期只选一次布局，168 步内维持同一矩阵。训练 D 时使用高斯采样，动作只收到一次完整真实回合的折扣回报，γ=0.99。S 继续按原阶段奖赏在线更新。冻结时选 D 均值，S 贪婪。 |
| `periodic` | 分阶段布局与学习型 S，固定 2 小时重部署。采用 8 步 D/S 训练，冻结评价沿用固定周期入口。 |

这些 D/S 路径复用相同奖赏口径。D 用合法解码后的真实回报训练高斯策略和价值基线，汇总每窗 `−10 × 平均全请求惩罚时延（秒）− 持有费 − 切换费`，γ=0.99。S 使用带合法动作掩码与资源先验的 Dueling Double DQN，原阶段奖赏为从阶段就绪到完成的负时延按参考秒数缩放，γ=0.99。历史 EXP115 只有 `multi` 与 `mono` 的正式运行，表中其余 EXP116 方案的策略来自源码核查和限定烟测。 [比较学习器](../../comparison/scenarios/learning.py) · [确定性 S](../../edge_d/world.py#L72) · [阶段奖赏](../../edge_d/_engine/edge_rl/physics.py#L398) · [T utility](../../edge_joint/constrained_timing.py#L71)

修正位置是 [烟测冻结入口](../../scripts/exp116_compare.py#L125)、[通用比较任务](../../comparison/scenarios/jobs.py#L60) 和 [冻结路由及 T 调用记录](../../comparison/scenarios/learning.py#L227)。短评沿用 168 步 T 的剩余步数输入刻度，以第 8 步为工程评价终点并执行 8 秒尾窗。每次 `act` 写出 `t_called`、`t_action` 和 Q，回执分别统计后续调用、KEEP/REDEPLOY 及矩阵实变，并比较冻结前后的模型摘要和完整学习状态。[短评回执](../../runs/results/EXP116_CALIBRATION/smoke.2/verification.json)

[尺度检查](../../comparison/scenarios/learning.py#L107) 在首次 T replay 写入之前要求有限正值和封存来源。[历史加载](../../comparison/scenarios/jobs.py#L10) 对同种子检查点及 `sealed_scales.json` 逐值核对，保留 EXP115 前 5,040 GS 尺度。工程任务的 `calibration_job` 指向同一清单中已经完成、生成当前模型的 8 GS DS 任务，实际记录的费用和请求惩罚按 `168/8` 外推，写入 `updates/<T-job>.scales.json`，含来源路径、SHA256、步数及用途。`C0=P0=1、unsealed=true` 的测试在物理和训练各 0 步时被拒绝；同源 8 GS 标定通过并写入首条 T 经验。在 26 GS 的最终烟测中，确定性方案短评实际调用 T 7 次、选 KEEP 7 次、REDEPLOY 0 次、矩阵实变 0 次。固定周期在同一批 8 窗请求上发出 7 次重部署并实变 7 次。两次评估前后模型一致；这次短烟测 T 梯度更新为 0，验证的是调用、冻结、尺度门禁和经验写入。[尺度回执](../../runs/results/EXP116_CALIBRATION/smoke.2/jobs/calibrated/updates/T.prefix.scales.json)

EXP115 历史 `test.*.2h` 的同模型对照先计算 T 的 Q，再用固定 2 小时规则覆盖命令。`test.*.last` 执行 T 的原命令。两种子 `multi.last` 权重均已恢复并与原评价模型摘要和尺度匹配。对八对历史轨迹，将保存的 `raw_components[].obs` 送回各自的 `T.act(obs, 0)`，共复核 2,672 个观测，Q 值逐项相等，自主命令全部相符。固定周期分别有 576 和 574 次覆盖原本会发出的 KEEP。此验证读取保存的观测，未重新推进历史物理环境。 [历史命令覆盖](../../scripts/exp106_physics.py#L203) · [权重与封存回执](../../runs/results/EXP116_CALIBRATION/historical.audit.json) · [历史 T 复推回执](../../runs/results/EXP116_CALIBRATION/historical.reinference.json)

## 两个种子的可比性

模型均从随机参数初始化。表内 D / S / T 为分阶段 `initial` 模型 SHA256 前 12 位，整体服务沿用该种子的 D 初始化并使用自己的 S 输入投影。计划、请求、解码三列按稳定／增长／下降／波动排列，均为独立测试的登记键。训练期各回合也从该种子派生各自的用户计划、请求流和解码键。D 在固定周期训练时按期使用种子化解码，冻结评估及 T 回合使用 case 固定解码键。 [初始化](../../edge_joint/matched_service.py#L70) · [登记](../../scripts/exp115_train.py#L13) · [原协议与全部随机键](../../runs/results/EXP115/protocol.json)

| 种子 | 分阶段 D / S / T 初始摘要 | 用户计划键 | 请求流键 | 部署解码键 | 实际封存 `C0 / P0` |
| --- | --- | --- | --- | --- | --- |
| `20261113` | `6e02b5ea7047` / `d95ac5817176` / `48e0df65fa56` | 1915507736、818335783、1663662687、3478879603 | 3256760296、2821808218、3325940135、3984037912 | 629195156、738667551、1409144321、3226754045 | 11.270071706203979 / 32207.76539863632 |
| `20261117` | `db6f496f9954` / `55ffcacba7aa` / `dcced8829983` | 314716129、2222763734、4240107046、2636017541 | 503942364、3413533457、544209761、956454047 | 3290703878、3787082958、2720749581、2630704373 | 16.890034698539765 / 31067.500511869912 |

以费用系数为 1，惩罚时延的相对权重为 `C0/P0`，两种子分别为 0.0003499178402 和 0.0005436560528，后者高 **55.37%**。逐场核对了 8 个种子×场景组的 72 条原评价轨迹。在每组内的两组织、所有检查点及固定周期对照中，登记 case、168 个窗口外生摘要及逐请求 ID／用户／到达时间／服务／接入逐项相同。成熟 `multi.last` 与 `multi.2h` 的模型和首期矩阵也逐项相同。种子之间同时更换了初始化、训练需求、测试需求和 T 的训练目标比例。既有证据可作种子内同请求配对；**只改变初始化时能否稳定学习，现有数据无法判定**。将来若专门检验初始化，应固定目标尺度、训练需求和独立测试请求。 [逐场审计](../../runs/results/EXP116_CALIBRATION/historical.audit.json)

### 成熟模型的八个历史配对

差值按自主 T 减固定 2 小时计算。矩阵列按固定周期 → 自主 T。八对两侧截尾、终点积压均为 0，完成率均为 100%，故两种请求加权 E2E 相等。全部检查点的结果均可在逐场审计中复核。例如 Seed17 稳定场景的分阶段初始策略有 32,855 条截止截尾，即使最终完成率达到 100%；Seed17 增长场景的分阶段初始策略到终点仍积压 6,214 请求。 [逐场审计](../../runs/results/EXP116_CALIBRATION/historical.audit.json)

| 种子 | 需求 | 请求数 | 矩阵实变 | E2E 差（ms） | 持有费差 | 后续切换费差 | 总费用差 | 累计原 Reward 差 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 20261113 | 稳定 | 64,344 | 167 → 23 | +0.203 | −0.106701 | −0.143037 | −0.249738 | −1.791 |
| 20261113 | 增长 | 113,163 | 167 → 90 | +0.027 | +0.027714 | −0.061553 | −0.033839 | +0.046 |
| 20261113 | 下降 | 63,563 | 167 → 8 | −3.960 | +0.261625 | −0.202093 | +0.059531 | +4.936 |
| 20261113 | 波动 | 59,670 | 167 → 11 | +0.527 | +0.060839 | −0.161958 | −0.101119 | −1.503 |
| 20261117 | 稳定 | 117,361 | 164 → 75 | −0.102 | +0.006412 | −0.043052 | −0.036640 | +0.201 |
| 20261117 | 增长 | 70,413 | 165 → 8 | −0.080 | +0.003624 | −0.069492 | −0.065868 | +0.200 |
| 20261117 | 下降 | 64,371 | 165 → 28 | +0.114 | +0.023047 | −0.103827 | −0.080780 | −0.276 |
| 20261117 | 波动 | 82,306 | 166 → 24 | +0.205 | −0.002545 | −0.056354 | −0.058899 | −0.137 |

Seed13 下降算例来自完整账本的 63,563 个请求。按 `finish − arrival` 求均值为 **359.762 → 355.802 ms**；惩罚均值同值，截尾 **0 → 0**、完成率 **100% → 100%**、终点积压 **0 → 0**。首装均为 0.043272。后续切换费 **0.253179 → 0.051086**，持有费 **13.744707 → 14.006332**，总费用 **14.041 → 14.101**。持有费增量超过切换费节省。 [固定周期原始记录](../../runs/results/EXP115/multi/seed20261113/compact/test.2.2h.json) · [自主 T 原始记录](../../runs/results/EXP115/multi/seed20261113/compact/test.2.last.json)

## 联合学习的反馈断点

使用 Seed13 正式训练 `T.base.0` 的第 75–92 期。第 74 期 REDEPLOY 后，同一布局持续 19 窗、38 宏观小时，至第 93 期重新部署。其间 T 连续发 18 次 KEEP，18 个候选均与生效矩阵不同。候选用冻结 D 的**均值**解码，`timing.observation` 直接调用 `d(e)`，`timing.step` 使用记录矩阵且 `sample_d=False`。原始记录对 KEEP 留存候选矩阵与固定解码键，`d_mean` / `d_latent` / `d_logp` 字段为空，无法从轨迹逐期恢复均值向量。相比之下，固定周期 D/S 训练中的 D 在在线分支以高斯采样取动作并保留 log-probability。 [候选与执行](../../scripts/exp088_run.py#L125) · [D 采样与更新](../../edge_joint/adaptive_training.py#L355)

生效布局上，原 S 执行 31,379 次合法派发。第 80 期有 1,493 次派发，其中阶段 0 发往节点 3 共 27 次，期初／期末在途均为 6。第 75–92 期在途数从 4 到 8，期末最高 22。11,097 个到达请求全部在截止前完成，惩罚时延合计 3,745.661 请求秒，持有费 1.204068、切换费 0。原账本提供逐期阶段×节点派发计数及队列状态，普通请求缺跨期逐跳派发序列，无法为每个个体补齐全部派发事件或候选未执行路径的结果。 [逐期训练轨迹](../../runs/results/EXP116_CALIBRATION/historical.audit.json) · [原始训练轨迹](../../runs/results/EXP115/multi/seed20261113/episodes/T.base.0.json)

当期的部署费与到期请求群惩罚写入 T 经验。例如第 80 期写入持有费 0.066893、切换费 0，以及第 79 期群的 206.687 请求秒，归一化即时 utility 为 −0.012353。第 80 和 88 期各记录 16 次 T 更新。同期 S 的更新计数始终为 40,320，D/S 全态验证被冻结。这是长期后果的断点。D/S 只在另开的固定 2 小时、真实终止 8 步回合里收经验和更新，T 的持续持有后果进入 T 经验，未进入 D 的梯度或 S 的 Replay。 [任务编排](../../scripts/exp115_train.py#L28) · [冻结和写入](../../scripts/exp106_physics.py#L182) · [T 更新日志](../../runs/results/EXP115/multi/seed20261113/updates/T.base.0.jsonl)

## 复现与验证

从项目根目录运行。校准源码提交已记入两份回执。第 1 次 26 GS 工程运行验证了冻结路由，第 2 次同预算从通用清单入口完整复核。两次均只执行 8 步 D 工程采样、2 步 T 前缀和两条各 8 步冻结短评。历史配对审计消耗 0 GS，未重跑任何正式试验。历史训练文件、模型、工程结果和中间检查点按原路径读取或写入本轮 `runs/results/EXP116_CALIBRATION/`。

```powershell
python research/EXP116_CALIBRATION/reproduce.py audit
python research/EXP116_CALIBRATION/reproduce.py smoke --run-id 4
python -m pytest tests -q
python -m unittest comparison.monolithic_service.test_comparison -q
```

`pytest` 为 113 通过、14 个子测试通过、1 失败。失败项是原物理文件 `agents.py` 的 SHA256 快照测试。该文件在 EXP116 原提交与当前检出都为 `163d4701…`，快照记录是 `dae1f92f…`，两条路径与 EXP116 原提交均无 Git 差异。整体服务单元测试 21 项通过。 [原 SHA256 检查](../../tests/test_original_fidelity.py#L17) · [校准复现入口](reproduce.py)
