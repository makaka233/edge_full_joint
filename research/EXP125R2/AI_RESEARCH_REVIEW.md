# EXP125R2研究交接：固定历史回放运行中

源码修复、数学检查、D/S保留及完整恢复已完成；固定四组历史回放已启动并确认正常。原R1对照首个完整任务的逐GS V/Q精确复现检查通过。尚未获得完整四组预测结果，**不能宣布阶段A通过**。

源算法提交：`03f8b5bb41d8877aedeec063a8cae73fe9802c86`。独立分支：`research/exp125r2-horizon-value`。

本轮新增物理GS为0。没有阶段B授权，没有正式联合训练授权。用户要求确认长任务正常后停止轮询，已遵守；一次性后台流程将在现有进程结束后执行冻结评价、目标审计、原始绘图、自动阶段A验收及GitHub证据备份，并用完整结果替换本页。

实际路径：`runs/results/EXP125R2/value_replay_v2`。后台完成状态：`runs/results/EXP125R2/completion_status.json`。若出现工程异常，后台记录失败并停止，不重新训练、不增加预算、不改变种子或门槛。

当前已完成：最终91项非重复数学/接口/审计测试；48个原CPU面板精确复现，0超载；15,865个历史文件SHA检查无变化。测试和固定CPU面板通过不代表价值预测通过。

详细方案见VALUE_DESIGN.md、WEIGHT_DESIGN.md、VALUE_PROTOCOL.md；入口与恢复审查见CODE_REVIEW.md、INTEGRATION_REVIEW.md；命令与模型策略见REPRODUCE.md。
