# P7：连续物理事件中的在线S学习——本阶段实现与未完成事项

基准：`46676aa13c1702d09ba8d23ab5a6f89f88ebd87c`。父分支：`research/continuous-trajectory-credit-20261210`，继承P0–P6。新分支：`research/p7-continuous-online-learning-20261210`。

## 实际提交的代码

- `edge_joint/physical_rebuild/p7_stages.py`：在P4有界请求存储/真实事件内核之上，跟踪每次真实阶段派单的S版本和物理周期；仅在下一阶段就绪、最终完成或真正的超时取消时输出 `STransition`。超时惩罚由真实deadline回调触发。不同宏周期之间的活动请求不被人工截断；每个宏周期的已完成阶段记录经等概率reservoir最多保留 `stage_capacity` 条。
- `edge_joint/physical_rebuild/p7_s_learning.py`：将已完成阶段转移纳入原 `SReplay`，在真实7200秒周期结束后调用原生Masked Double DQN `agent.update()`；不引入替代的调度损失。训练数据与训练步数均按真实完成来源记录；支持导出和恢复S回放状态（但不代表整个物理系统检查点可恢复）。
- `edge_joint/physical_rebuild/p6_joint.py`：增加可选 `collect_stage_samples=True` 并连接 `enable_native_s_training()`；在实际宏观物理执行完成后才训练S，后续周期使用新S版本；单独的P6冻结执行保持原样。
- `edge_joint/physical_rebuild/p4_runner.py`：对含P7尚未持久化的阶段版本状态的物理检查点**拒绝**，不能静默恢复成旧P4类后丢失正在执行的S信用。
- `tests/test_p7_online.py`：真实数据结构的有界抽样/超时标记/非终止/版本更新/回放恢复等逻辑测试（Python单元级，不等于完整物理验收）。
- `research/PHYSICAL_REBUILD_P7/smoke.py`：设计了两个完整7200秒宏周期、32节点28阶段、真实DDQN梯度的稀疏输入烟测入口；只保留合成少量请求用于正确性，不代表真实高并发需求。

## 已定位的历史缺陷与本轮修复关系

历史D/S独立8窗回合与T轨迹交错，原始Reward图相连造成表观跳变；P6已经修复展示身份、增加持续7200秒物理执行，P7使S经验不再依赖人为插入的8窗独立物理训练回合。

这里不允许从少量请求得到长期网络表现、从S原生DDQN梯度声称D/T已收敛，亦不允许将短片段近似 `p5_surrogate.py` 的 `training_authorized=False` 改为True。

## 重要尚未通过的事项

1. **真实端到端运行未完成**：此轮未在完整项目工作树执行 `tests/test_p7_online.py` 和新的28阶段两个完整7200秒烟测。现有测试属于已提交但待正式回归。不得报告其通过。
2. **S学习是局部阶段时延DDQN**：它以真实完成/超时的阶段信用学习，尚未解决与D/T的全局原始Reward协同。即便S发生参数更新，也不等于三模块联合训练取得学习收益。
3. **D/T暂未更新**：P7保留D提案和T行为执行，未加入新的长期梯度；`D_learning_updates=0`、`T_learning_updates=0`。
4. **完整P7断点恢复仍未实现**：必须原子保存P4请求与资源检查点、P7待完成阶段身份、reservoir/RNG、S replay/optimizer、D/T模型、需求随机状态；当前强制禁止静默恢复。
5. **性能**：P7真实7200秒完整仿真每周期仍可能较慢，不宣称5040GS×5种子已可在预算内运行。
6. **研究质量**：尚未改掉D初始约417/896副本密集倾向、强静态附近动态收益很小、D/T反馈弱；后续仍需改进这些已知瓶颈。

## 工程检查入口

```bash
python -m pytest -q tests/test_p7_online.py tests/test_p6_joint.py
python -m research.PHYSICAL_REBUILD_P7.smoke --output /tmp/P7_SPARSE_SMOKE
```

测试环境必须包含原GitHub仓库完整源码、依赖及历史物理参数。烟测中使用固定合法D和固定KEEP T，只为确认连续S的真实梯度更新，不可作为D/T学习或整体性能数据。不得把测试设计当作实测结果。

## 下一阶段优先级

- **先修复并通过P7完整物理烟测**（检查特征维度、真实事件回调和跨周期未完成任务），再实现包含P7增量状态的原子恢复。
- 再将相同连续物理轨迹上的原始长时Reward正确分配至D/T动作，正式实现D每8周期/T长期价值的在线更新；不可让未执行D提案获得执行收益。
- 再修D先验过密及需求-资源竞争模型，最终按用户要求执行从零五种子5040GS与独立评价，交付原始Reward逐点图、E2E/P99、严重积压、截止失败和模块贡献。

**当前阶段：P7代码与回归/烟测入口已经提交，完整集成和正式联合训练均未通过验收。**
