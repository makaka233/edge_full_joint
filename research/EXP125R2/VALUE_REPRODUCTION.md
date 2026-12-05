# EXP125R2价值回放与证据复现

从主项目根目录执行。本轮只读取已经完成的历史物理记录，新增物理GS为0。不得用这些命令解锁阶段B/C。

## 代码与运行身份

封存执行代码提交：`03f8b5bb41d8877aedeec063a8cae73fe9802c86`。封存JSON另外记录每个直接执行源、输入历史和固定协议的SHA256；提交后代码内容未因此改变。

实际结果目录：`runs/results/EXP125R2/value_replay_v2/`。早期目录`value_replay/`只有启动前封存记录，因tuple/list序列化比较错误在读取训练数据前停止，0次优化、0物理GS；详见`ENGINEERING_RECORD.md`。不得将v1空目录误认为运行失败样本被删除。

## 已执行的固定计算协议

```powershell
python -m scripts.exp125r2_value_replay --seal-only
python -m scripts.exp125r2_value_replay
python -m scripts.exp125r2_value_replay --external
python -m scripts.exp125r2_value_diagnostics
python -m scripts.exp125r2_value_report
python -m scripts.exp125r2_value_plots
```

前两条命令依次封存和处理A/B/C/D四组同一历史。每组252次优化、22176次样本呈现；真正不同历史经验2016条，四组复用。相同随机初始化seed1257101；这不是四组新的物理训练。后四条不更新网络，不产生物理事件。

已有完整`summary.json`的任务只读跳过；存在部分产物但无summary的任务拒绝自动重跑，保留失败状态。需复现实验时使用明确的新目录，例如：

```powershell
python -m scripts.exp125r2_value_replay --output runs/results/EXP125R2/reproduction_explicit_01
python -m scripts.exp125r2_value_replay --output runs/results/EXP125R2/reproduction_explicit_01 --external
```

重新执行历史优化仍不是新物理证据，也不得将其添加到本轮已登记预算来挑选有利结果。现有报告、绘图和敏感性脚本固定读取正式v2目录，若独立研究员复现到另一目录，应以显式修改报告输入路径的版本记录区分。

## 文件用途

- `protocol.json`：封存源代码、历史输入、预算及固定协议身份。
- `<arm>.<job>/predictions.jsonl.gz`：当前rho发布之前的V、两个Q、已选Q、因果均值、剩余期限及真实状态压力；完整真实后继回报在另一个事后只读遍历中附加。
- `target_revisions.jsonl.gz`：每次历史目标修订、行为版本、名义损失权重、原单位平方误差系数、PopArt尺度。不能把重复呈现当独立经验。
- `updates.jsonl.gz`：原始梯度范数、裁剪、参数实际变化和优化次数。
- `critic.last.pt`：仅价值网络、目标网络、优化器、因果统计和经验恢复状态；没有从历史数据重放D Actor梯度。
- `external.<arm>/`：固定末模型在672条EXP123已见历史的冻结确认；不据此挑选模型。不是新的独立泛化证据。
- `diagnostics/`：冻结模型的同剩余期限/同历史均值状态敏感性、期限敏感性及优势统计。人工改变期限属于网络输入检查，不能称为物理反事实；冻结末模型对训练历史的分析不能替代逐GS因果预测成绩。
- `comparison.json`、`value_gate.json`：四组所有指标和固定预测门槛。完整阶段A还需数学、D/S回归、恢复及SHA保护门槛。
- `figures/`：原始逐点V/Q、梯度、期限压力和累计权重图。没有平滑、截断或删除负例。

## 输入范围与信息边界

本次回放严格读EXP124及EXP123旧schema，通过旧R1 reader保证A数值复现。旧reader不支持新日志中的嵌套`value_context`字段。后续R2日志应使用独立的`exp125r2_history.py`读写接口，而不是默默改变本轮封存的历史解析路径。

因果均值跨同一学习会话的168决策周期仿真段保留，开始新的冻结评价流时清零。仿真段结束回报不跨段传播。所有在线式预测先冻结已知历史，再发布当前rho，随后才允许每8GS更新；完整未来回报不作为当前在线输入。

没有为未执行动作制造回报。因而已选Q预测误差能检验历史后继收益预测，仍不能证明T正确排序真正不同候选的物理收益。
