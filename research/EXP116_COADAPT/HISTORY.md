# EXP116_COADAPT 历史机制审查

正式参考为 EXP116 `5dabc081f7ed7a7a67bce2bf984e6b87430451fc`。新分支从干净校准提交 `8559a6ecd202e5cfe291906c2f23a0e4180fd5e0` 派生。以下审查先于任何新算法代码或物理推进。 [原基准](../EXP116/PROTOCOL.md) · [校准交接](../EXP116_CALIBRATION/AI_RESEARCH_REVIEW.md)

| 记录 | 实际训练和证据 | 适用范围 |
| --- | --- | --- |
| EXP093 | 两初始化各跑 630 个独立真实终止八步回合，5040 GS、D 630、S 40,320。四个独立固定评价的完成 E2E 均改善，例如 Seed13 486.105 → 367.467 ms；D 用结构化高斯、原信用、价值头和持久优势偏移。S 用原掩码 DDQN、资源先验及逐 GS 更新。 | 支持保留 D/S 原训练合同。新 T 本轮未启动。 [报告](../EXP093/AI_RESEARCH_REVIEW.md) · [学习协议](../EXP093/LEARNING_PROTOCOL.md) |
| EXP100_JOINT | 从零在连续 168 窗内每 8 窗用原小价值头自举 D，T 同期控制执行。两种子各 5040 GS。Seed13 相对同模型 2h 通过整套条件，相对成熟 EXP093 未达到时延门槛。报告逐场保存不利项。 | 更新数一致无法抵消不同队列起点、来流和终止语义。奖励守恒不保证自举估计或动作排序准确。 [报告](../EXP100_JOINT/AI_RESEARCH_REVIEW.md) |
| EXP101 | 同连续训练条件下，加入学习中 T 的 B 在固定 2h 末评比 A 分别慢 `15.044`、`48.534` ms。版本跨度、目标尺度和连续值估计均有证据。 | 支持 T 参与可能损害 D/S；未隔离旧 Replay、D credit 或 T 目标各自因果份额。 [报告](../EXP101/AI_RESEARCH_REVIEW.md) |
| EXP102 | 成熟模型连续更新，固定 2h 更新 D/S、成熟 T 控制只更新 D/S、D/S/T 全更新，三组未保持稳定。连固定 2h 的完成 E2E 也变慢约 4.03%，联合 T 推理变慢约 5.13%。 | 退化不要求 T 参与。样本为一成熟初始化、有界连续衔接。 [报告](../EXP102/AI_RESEARCH_REVIEW.md) |
| EXP103 | 固定 2h 的连续隔离中，D/基线单独更新使完成 E2E 增 `14.0094` ms，S-only 增 `0.1946` ms。D-only 完成评价，但统一请求账本部分未发布。原长段目标守恒，21/21 批触及剪裁。 | D 更新足以造成该受控退化，未证明价值头、优势偏移或自举谁是唯一原因。 [报告](../EXP103/AI_RESEARCH_REVIEW.md) |
| EXP104 | 回到独立八步真终止使该成熟衔接相对原起点时延从 +3.616%（连续 D-only）减轻到 +1.592%（原 D/S），仍未达到预登记 1%。交替阶段 B 未执行。 | 原回合是应保护的有效设置，恢复它不会自动保证成熟续训稳定。 [报告](../EXP104/AI_RESEARCH_REVIEW.md) |
| EXP115 | 维持原 D/S 独立 8 GS，T 在独立 168 GS 冻结 D/S 路径学习。四个训练任务各完成 7056 GS；同初始化内请求配对，成熟模型有正向收益。Seed13 下降场景自主 T 时延降约 1.10%而总费增约 0.424%。综合时机验收未全过。 | 有可用的 D/S 训练机制和可运行的 T 版本制度。T 期的 S Replay、D 梯度全冻结，原组织未实现从 T 执行向 D/S 的反馈。 [报告](../EXP115/AI_RESEARCH_REVIEW.md) · [协议](../EXP115/PROTOCOL.md) |
| EXP116 校准 | 修正确定性方案的冻结 T 路由及尺度来源；核对两种子 72 条历史评价和真实封存 `C0/P0`，相对惩罚权重差 55.37%。 | 支持代码与轨迹重放，不证明只改变初始化时稳定。 [校准报告](../EXP116_CALIBRATION/AI_RESEARCH_REVIEW.md) |
| EXP116_JOINT | 实际完成长期与短期信用的 2×2 工程对照。D 168 GS 终点只更新一次，S 每 8 GS 更新且冻结派发副本。B 两种子独立结果均慢；Seed13 自主 T 全 KEEP，Seed17 全 REDEPLOY。固定同 S/周期后 B 仍更慢。 | 结算和参数轨迹可复现；该具体学习组合已失败并已回退，不应复制成新机制。 [报告](https://github.com/makaka233/edge_full_joint/blob/57d96dd837bbb195c021cc7cfcc43bf82061073e/research/EXP116_JOINT/AI_RESEARCH_REVIEW.md) · [原协议](https://github.com/makaka233/edge_full_joint/blob/ac57deac1d96ab3d67ed0ea0be049a5cb7184d8d/research/EXP116_JOINT/PROTOCOL.md) |

复核了 `matched_service.Engine.ds_episode` 对 `adaptive_training.episode`、`PeriodUpdates.advance`、`credit_targets` 和 `update` 的调用。D 的因果期限从原请求窗口加尾窗得到，八步回合末无非终止自举。S 的原 `record` 保存当前掩码、选择节点、下一合法掩码和阶段延迟；从 `PeriodSimulator.ready/record` 可查真实派发版本。`lifecycle_learning.PlannedPlacementPolicy` 保留历史 28×32 高斯候选，`placement.decode` 使用原合法解码。`exp115_train` 分别调度 D/S、T；`exp106_physics` 和校准比较 Runner 等下一实际候选生成，再将已成熟请求群写入 T。`VersionedTiming.eligible` 可以筛去其他 D/S 执行版本。 [D/S 入口](../../edge_joint/matched_service.py#L159) · [更新原语](../../edge_joint/adaptive_training.py) · [连续执行](../../scripts/exp106_physics.py#L182) · [版本 Replay](../../edge_joint/versioned_timing.py)

## 结论和选择

路线 A 保持 D 的原生八步真实终止回合和 S 每 GS 更新。T 的真实阶段转移可给同一 S 学习器使用，D 后续通过新版 S 在原生来流和费用下收到真实反馈。T 版本以当前 D/S 行为快照为单位。固定行为快照一回合的代价是 S 的实际迁移有延迟，换来可识别的 T 数据来源和原优化器不变。与 EXP104/115 的关键差异是 T 真实布局产生的 S 经验得到每 GS 更新并实际进入下一 D/S 回合。

路线 B 在同一连续队列上每八步调用 D 更新，无法同时具有原空起点、末尾八秒尾窗和真正终止。保留队列意味着必须接受不同状态分布与不同折扣信用，或显式构建经过验证的非终止价值。EXP100–103 已覆盖相近做法和退化。本轮选择 A。对 T 状态另开物理分支可用于估计候选执行质量，需复刻原队列、分别处理承接请求与新请求、明确实际安装的增量费用。它产生不同于原生 D 的状态分布，本轮只保留为后续诊断，D 训练占比为 0。
