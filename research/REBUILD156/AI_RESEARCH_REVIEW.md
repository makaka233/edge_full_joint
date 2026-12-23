# REBUILD156：共享门部署策略的从零实测

状态：实现已完成，尚待从零训练结果；没有宣布研究目标实现。

本轮采用 [PROTOCOL.md](PROTOCOL.md) 的固定16个两列块方案。[ALTERNATIVE_REVIEW.md](ALTERNATIVE_REVIEW.md) 第7节给出具体表达限制和严格整数认证条件；前述一般分块讨论、[CONSTRUCTION_REVIEW.md](CONSTRUCTION_REVIEW.md) 的整矩阵模式方案、[TRAINING_REVIEW.md](TRAINING_REVIEW.md) 的预算建议均是设计审查材料，不代表最终实施配置。最终配置为 `configs/deployment156.json`。

原主入口启动：`python -B -m training.deployment train-block --config configs/deployment156.json`。没有续训入口；所有新运行目录独立创建，两个初始化摘要与代码提交、源码摘要、引擎摘要随 status.json 保存。原始证据位于 `runs/results/REBUILD156/`。

最终固定端点若通过证书，则对全部状态相关门选择与同配额节点排列均满足资源与覆盖约束。证书只审计、不修改输出；未通过者整模型不能发布推理。该结论不保证学习成功、不保证承载与时延、不证明充分表达全部部署策略。

训练记录须区分 policy_updates 与 engine_feedback_updates：纯非法罚分也产生梯度，却没有任何真实物理反馈。只有实际执行调用才计入后者。短窗口驻留量不能作为完整端到端时延。长轨迹若自然结清未知，则 cost 为 null 并停止更新，保留原始证据。

实验结果与准确提交 SHA 将在运行后填入本文件。
