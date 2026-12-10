# P8 连续物理轨迹下 D/T 在线梯度与 P7 梯度上下文修复

研究起点：`research/p7-continuous-online-learning-20261210`；最初不可变基准 `46676aa13c1702d09ba8d23ab5a6f89f88ebd87c`。

## 1. 本阶段确实实现的内容

- **修复 P7 的实际梯度阻断**：`edge_joint/physical_rebuild/p6_joint.py` 的 `run_period` 由 `@torch.no_grad()` 修饰，原来在其内部调用 `self.s_learning.advance()`，导致原生 S 的 `backward()` 无法产生有效计算图。本轮在 P6 中为 S/D/T 更新明确加入 `torch.enable_grad()`，保持其他仿真和策略推理无梯度。
- **D：** `edge_joint/physical_rebuild/p8_learning.py` 使用原始完整部署评分网络输出的高斯采样向量，先由原合法解码器生成矩阵，再交由 T 执行。只有真实执行且布局有变化的 `REDEPLOY` 才保留对应的采样身份；KEEP 或等矩阵重部署不给 D 生成虚假物理收益。每8个真实宏观周期按当前块内已结算的、含时延/持有/切换费用的原始系统 Reward，构造折扣回报并执行有界梯度的 REINFORCE 更新。延迟结算不完整时严格推迟更新。对过期行为策略使用高斯采样似然比，超出安全阈值的样本拒绝更新并记录为跳过，不改写 Reward。
- **T：** 当前状态取 P4 连续物理队列的真实74维观测，后继状态必须是下一真实决策点的观测；待对应周期原始 Reward 结算后才入回放。每8周期以原始系统Reward为目标执行 Double-DQN，一开始冻结梯度32周期（不强制重部署），按常规 epsilon-greedy 进行有界探索。第167个周期的T动作仅在168期学习边界记为终止；物理仿真进程和未完成请求**不**因此清空。
- **S：** 原P7真实逐阶段样本及原生Masked DDQN保持；解决 `no_grad` 阻断。S和T探索采用普通epsilon衰减，不以硬配额或固定强制切换制造D的收益。
- **长期内存：** T回放队列有界，历史动作记录仅在同时满足T训练已接纳和D所属8窗块已结束时回收；P4仍是完整物理及原始Reward来源。
- **T原观测纠偏：** 前期请求中的 `TIMED_OUT` 不计作仍未完成；168周期的T观测时间坐标不再在连续运行的第二个168周期变成负数。

## 2. 本地已执行的独立单元测试

运行环境 Python 3.13.5、Torch 2.10.0 CPU、NumPy 2.3.5、pytest 9.0.2。命令：

```bash
PYTHONPATH=. pytest -q tests/test_p8_learning.py
```

**13项通过**，覆盖真实T/D梯度步、KEEP不归功于D、同矩阵REDEPLOY无D信用、延迟回报必须成熟、168周期学习终止、原始极差Reward不截断、长达619物理周期的记录有界、过期行为样本拒绝、`no_grad`嵌套时显式 `enable_grad` 可以正常训练。测试使用小规模Torch策略和物理回报接口模拟，**不是32节点完整事件引擎的集成验收**。

## 3. 重要边界与未通过事项

1. **目前尚无正式真实32节点、52链路、28阶段P8端到端训练通过回执**：执行环境无法检出GitHub完整仓库。已有P7真实7200秒烟测入口，但P7、P8完整训练入口和本轮补丁的联合物理验收未跑。不得报告“已实现稳定训练”或“Reward收敛”。
2. P8采用有物理意义的原始系统Reward，但D的8期折扣REINFORCE目前只是可学习闭环的**首个实现**；并非已验证的长期最优价值算法。T使用原生74维网络结构训练Double-DQN，但改变了原24秒计分语义，不能直接拿历史T模型判断收敛。跨S/D/T共同非平稳学习仍待正式训练验证。
3. P7 S仍优化实际阶段时延，不等于完全优化系统Reward；这方面的目标协同尚未完成。
4. P7跨周期未完成阶段和P8新增回放、优化器尚未实现与P4快照的**原子化完整恢复**。现有P4 P7快照会拒绝不安全的恢复。正式5040 GS×5种子暂不启动。
5. P5快速估计仍明确 `training_authorized=False`，P8只允许P4完整7200秒物理真值，不绕过门控。
6. 初始D约417/896的密集评分倾向、强静态部署收益饱和，以及真实需求/资源压力重建仍是尚需改进的关键问题。不得通过随意减少初始副本、故意削弱S、强制热点或Reward操纵制造学习空间。

## 4. 复现入口及训练使用约束

```bash
python -m pytest -q tests/test_p8_learning.py tests/test_p7_online.py tests/test_p6_joint.py
python -m research.PHYSICAL_REBUILD_P7.smoke --output /tmp/P7_SPARSE_SMOKE
```

`OnlineDTCredit`为 **显式 opt-in**：

```python
rollout = build_p4_joint_rollout(learners, env, archive_root=path, timeout_seconds=timeout,
                                collect_stage_samples=True)
rollout.enable_native_s_training(seed=seed)
rollout.enable_native_dt_training(seed=seed, t_warmup_periods=32,
                                  t_update_interval=8, d_update_interval=8)
# 调用run_period时每次必须提供完整、外生、已哈希的7200秒请求列表。
# 不得将P5 24秒估计结果传入本接口。
```

以上是接口调用示例，并不表示本轮已在真实3500用户需求流上跑通。部署评分、物理队列、真实Deadline、S阶段经验与T延迟Reward都必须在完整仓库实际连续运行中通过核对后，才应扩训。

## 5. 下一阶段仍必须完成的工程任务

- 修复并通过P7/P8完整28阶段2×7200秒真实物理烟测；保留所有错误与负样本。
- 统一的P4+P7+P8原子检查点/优化器与需求随机状态恢复；接入正式一键启动与终止处理。
- 真实连续168周期双种子训练验证，严格区分原始物理Reward与冻结评价，并核对S/D/T独立贡献。
- 修复D初始冗余偏置及弱动态收益的物理环境设计，长期正式目标仍为每种子5040GS×5独立训练，原始Reward总体上升、平均E2E下降、负峰受控且没有虚假的物理边界跳变。

**状态：已完成P8在线梯度逻辑与13项孤立测试；GitHub完整物理集成、原子恢复与正式学习效果仍未通过。**