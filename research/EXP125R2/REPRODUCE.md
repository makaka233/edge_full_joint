# EXP125R2复现与接手

所有命令从项目根目录执行。源码提交 `03f8b5bb41d8877aedeec063a8cae73fe9802c86`，分支 `research/exp125r2-horizon-value`。源码基准为 `b227c38dc79672b5c4f767cd410549e0b335ff8d`。最终证据提交另见本目录交接和 `evidence/delivery_identity.json`。

## 权限与状态

本轮只执行零新增物理GS的阶段A。没有阶段B授权，没有正式联合训练授权；即使阶段A通过，也不自动解锁。`scripts/exp125_train.py::physical_step` 同时要求阶段A、另行授权的B协议和绑定源码的执行封存。当前没有这些物理执行文件。

## 已执行的固定四组回放

```powershell
python -m scripts.exp125r2_value_replay --seal-only
python -m scripts.exp125r2_value_replay
python -m scripts.exp125r2_value_replay --external
python -m scripts.exp125r2_value_report
python -m scripts.exp125r2_value_plots
```

实际根目录为 `runs/results/EXP125R2/value_replay_v2`。首次 `value_replay` 仅留下封存JSON及启动前类型比较错误，没有优化或新物理经验；见 `ENGINEERING_RECORD.md`。v2同样固定四组、同一随机初始化、1008次总优化；不是重新选参。已完成任务会跳过，存在未完成目录时会拒绝覆盖，不会自行刷种子或继续追加预算。

以上回放只读取EXP124六条336GS历史经验和EXP123四条首个完整168GS历史经验。四组各2016个已发生的宏观状态、252次优化、22176次样本呈现。外部672条历史状态只做冻结预测。EXP123第二段仅88GS，未冒充完整结束的仿真段。重复样本呈现不是新物理数据。

复现实验所需的大历史状态、真实物理队列快照留在本机，输入路径和SHA位于 `value_replay_v2/protocol.json`；其他机器缺少这些输入时必须先核验相同文件，不能用随机模型或新请求流替代。Git保存完整逐GS预测、目标修订、更新记录和原始点图，可独立审查结论。

## 源码与数据格式

原有可执行入口只改 `edge_joint/core_value.py` 和 `scripts/exp125_train.py`。新增 `causal_value.py` 保存决策前历史统计，`value_weighting.py` 给出固定损失权重。R1旧类及全部D/S、图状态读取、物理、长期回报账本均保留。新 `R2Value` 在入口实际实例化，D和S网络及初始化身份不变。

每条新宏观记录的 `before/after` 带有不可变 `value_context` 字典。不要用旧R1读取器把该字典当作Tensor；新日志读取接口为 `scripts/exp125r2_history.py`。它保留决策时统计，禁止用读入时的最新均值重写过去的基础值。历史宏观日志未保存的行为概率明确记为缺失，不能填造。

模型统计在同一学习会话的两个168GS仿真段之间保留历史均值，回报递推在真实终点断开；冻结外部评价每条单独历史流从空均值开始，只吸收已发布信用。完整恢复包含在线/目标网络、优化器、历史均值、信用修订、待更新当前D动作、S事件经验、真实队列及RNG。

## 测试与证据生成

```powershell
python -m pytest tests/test_exp125_deployment.py tests/test_exp125_value.py tests/test_exp125_scheduler.py tests/test_exp125r1_capacity.py tests/test_exp125r1_value.py tests/test_exp125r2_value.py tests/test_exp125r2_weights.py tests/test_exp125r2_replay.py -k "not historical_known_credit_alias" -q
python -m scripts.exp125r2_guard after
python -m scripts.exp125r2_acceptance
python -m scripts.exp125r2_package_evidence
```

不要直接运行旧EXP125/R1集成证据生成测试：这些旧入口写入历史目录。新集成测试已把证据重定向到EXP125R2。再次运行生成型测试应先登记独立新输出身份，不能覆盖本次保存的验收记录。

## 模型与后续边界

每组、每条历史任务保存 `critic.last.pt`，SHA见 `evidence/local_artifact_index.json`。没有按测试选best，没有新训练的D/S部署策略；这些文件只代表固定预算下的离线价值学习器。

数学正确、恢复通过、CPU固定面板未退化均不等于预测通过；最终判定读取 `evidence/stage_a_gate.json`。即使历史预测改善，也不能宣称T已经识别最优部署时机，更不能宣称E2E改善。真实不同候选的物理校准仍需单独协议和授权。
