# 原Python-P9 vs C++逐事件物理同源验收接口契约

**状态：仅设计并测试了严格比较器；原Python与C++的对称逐事件导出器尚未实施，因此P9直接物理等价验收仍是BLOCKED。** 不得将单个C++内核的恢复一致性或原公式相似误写成源P9等价。

## 1. 统一外生输入

从已通过源码配对的UserPlan/LongDemand生成 `(time, signed64_uid, access, service)` 请求带；固定相同拓扑/CPU/链路/阶段工作、KKT、时限、初始布局；两边注入完全相同的D部署动作时刻和阶段S动作。对于学习型S，通过同一冻结网络和明确确定性执行或保存完整动作带，排除不同PyTorch/C++探索RNG对物理比较的干扰。对比完成后再单独检查S在线探索随机流。

## 2. 七类真实场景

`normal_low`、`normal_high`、`legal_bad_overload`、`keep_redeploy`、`deadline_boundary`、`learned_S`、`full_state_resume`。每类至少有1000条可逐字段比较的**真实事件/请求/快照收据**；应包含不少于一个7200秒边界，长队列、取消/回收和部署变更。不要为满足验收跳过难以处理的探索失败状态。

## 3. JSONL协议

每个引擎产生文本文件：第一行必须是相同配置的JSON Manifest，后续每条相同事件按照因果事件顺序提供连续`sequence=0,1,2,...`。建议首行示例（实际哈希必须真实计算）：

```json
{"kind":"manifest","source_commit":"733dbbc77d8e392e33808456efd1ed0297ab64df","physics_sha256":"REAL_INPUT_HASH","traffic_sha256":"REAL_TAPE_HASH","policy_sha256":"REAL_FROZEN_POLICY_HASH","layout_sha256":"REAL_LAYOUT_TRACE_HASH","seed":13}
```

事件行格式必须由双方共同定义且所有字段齐全，包括`kind`,`sequence`, 真实请求`UID`、到达时间、截止时间、阶段编号和执行节点、路由/链路、任务加入/完成/取消和实际物理计费；必要时加入CPU/链路运行中的剩余工作、KKT份额和阶段观测。对于每GS还要写真实到达GS账本（到达、完成、超时、E2E、持有/迁移费用及Reward）与跨GS资源状态摘要。**比较器对字典字段集合、数组长度、整数UID和状态字符串严格对等；只对有限浮点数应用事先约定的abs/rel容差。**

```bash
python scripts/compare_p9_tapes.py source.jsonl native.jsonl \
  --minimum-records 1000 --abs-tol 1e-7 --rel-tol 1e-8 \
  --output acceptance/p9_direct_comparisons/normal_low.json
```

目录中的其他六个场景也要生成相同格式且真实PASS的收据。完整`release_gate.py`会检查其原参考Git提交身份、数量及配对收据，**不会自己生成参考证据**。

## 4. 应进一步检查的非数值合同

- Deadline到达事件冲突时的优先级和完成/取消独占性；没有超时后仍占用CPU/链路的请求。
- 资源服务量守恒：已服务工作+剩余工作+被正确丢弃工作，与提交任务工作一致。
- 请求跨GS身份不变：即使D重新部署，已启动请求仍沿原决策目标运行。
- Reward归属为到达GS，绝不在7200秒节点清空队列；GS167独立终止与GS168持续物理的末尾账本可能不同。
- 物理状态保存/恢复在相同未来请求带下可重复；不能仅比较结构体`sizeof`或二进制SHA。

这份契约不修改生产物理内核。对称导出器需在隔离诊断构建中实现，完成后重新对照原P9源仓库和本候选的代码SHA。

## 5. 2026-12-11新增：对称事件记录器已实现（并非七类源配对已完成）

- 原Python真实类记录器：`scripts/p9_original_trace_hook.py::trace_original_p9`。传入真正的`CancellablePeriodSimulator`实例，不修改源类；记录时核对原`physics.py`/`cancellable.py` Git Blob，并导出可迁移源码快照provenance。
- C++共享库：`Runner.enable_event_trace(trace_path,manifest_path,limit=N)`；CLI：`native_exact --trace ... --trace-manifest ... --trace-limit N`。统一事件包含`kkt/arrival/dispatch/stage_finish/timeout/layout`，不能将没有P9真实源端实例的C++自配对当作PASS。
- 每一个正式原Python对照收据`case.json`必须来自`compare_p9_tapes.py`、含真实文件路径/SHA/记录数，且源JSONL旁须有`.provenance.json`以及经Git Blob校验的两份原参考源码快照。`release_gate.py`会重新读取与验证，不会直接相信收据内的`status`字段。
- 在资源受限环境，正式20req/s×168/336GS可用`bash scripts/run_official_acceptance.sh`单进程串行分GS检查点安全续跑。该工具解决并行进程OOM风险，但**不消除实际需要的完整物理计算**。
