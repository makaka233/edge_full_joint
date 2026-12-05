# EXP125R1 价值回放复现与证据说明

在项目根目录运行。下列命令没有构造物理环境，没有调用物理step；只有已经完成的EXP124/EXP123历史状态前向和critic优化。

```powershell
python -X utf8 -B -m pytest tests/test_exp125r1_value_replay.py tests/test_exp125r1_value.py -q
python -X utf8 -B -m scripts.exp125r1_value_replay
python -X utf8 -B -m scripts.exp125r1_value_replay --external
python -X utf8 -B -m scripts.exp125r1_value_replay --plot
python -X utf8 -B -m scripts.exp125r1_value_report
python -X utf8 -B -m scripts.exp125r1_value_residual_audit
```

完整回放已经执行后，默认入口会跳过具有summary.json的完成任务，不会覆盖已完成模型。若有工程失败，保留partial_*、failed_critic.pt、failure.txt；不能删除后伪装为首次成功。独立复现可显式指定`--output runs/results/EXP125R1/value_replay_reproduction1`，这代表重复离线计算，不代表新增物理经验。新的运行身份必须另外登记。本轮分析入口默认读取已经封存的value_replay，避免不知不觉汇总到另一组运行。

每个`<arm>.<job>`目录包含：

- run_identity.json：数据SHA256与实际启动时间。
- predictions.jsonl.gz：每个历史GS在本次rho入账前的V、实际动作Q、因果均值、行为版本与事后完整回报标签。
- target_revisions.jsonl.gz：每次更新的目标、修订边界、年龄、来源策略版本。cross_block不会把以前的D动作重放成当前策略梯度。
- updates.jsonl.gz：实际更新、参数变化、梯度、PopArt尺度及样本呈现计数。
- critic.last.pt：该固定预算的末critic，包含网络、target、优化器、归一化统计及新机制账本恢复信息；没有使用测试集挑选best。
- summary.json：每世界、全部、末80、压力等误差。

`external.<arm>`固定用C/20320111末模型检验EXP123四条首个完整世界；不更新。`comparison.json`保存全部逐job及汇总指标，`value_gate.json`按提前登记的不等式自动生成。`residual_audit/`保留所有分层残差和固定时间特征输入探针。`negative_diagnosis.json`明确原状态已经包含真实剩余世界期限，不能将未有效使用该信息误写成输入完全遗漏。

所有曲线保留原始点，并按真实168GS世界分别作图。rho图明确标为因果发布信用，不冒充原环境Reward。完整factual return来自独立事后第二遍读取，只用于评价，不进入在线更新。

critic比较是不同目标传播和有限在线拟合能力的历史机制审计，不能证明新的D/T动作策略已经改善物理E2E，也不能为未执行的T动作提供真值。只有父级stage_a_gate.json自动通过才允许下一阶段；任何子门槛失败必须保留false并阻断物理运行。
