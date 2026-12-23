# 边缘计算服务部署 · REBUILD158 从零实验

研究目标仍未实现。REBUILD156、157、158均已完成两组独立随机初始化实验并被否决。REBUILD158实际训练调用1536次，末轮策略仍恒22副本；独立30条168周期任务尝试全部第一周期保护停算。合法性证书、程序完成和奖励改善均未转化为可靠承载。本仓库当前没有可交付的成功Agent-D。

- [本轮单文件交接与证据边界](research/REBUILD158/AI_RESEARCH_REVIEW.md)
- [信用分配数学证明及适用条件](research/REBUILD158/CREDIT_PROOF.md)
- [独立长轨迹及同状态抽样协议](research/REBUILD158/FINAL_EVALUATION_PROTOCOL.md)
- [Windows 精确版本复现](research/REBUILD158/WINDOWS_RUN.md)
- [REBUILD156 实际失败](research/REBUILD156/AI_RESEARCH_REVIEW.md)
- [REBUILD157 实际失败](research/REBUILD157/RESULTS_ANALYSIS.md)
- [数学模型和训练目标审查](research/REBUILD155/MODEL.md)
- [动作分布与最终合法性证明要求](research/REBUILD155/ACTION_RESEARCH.md)
- [历史结果独立复算](research/REBUILD155/HISTORY_AUDIT.md)

主入口保持 `python -B -m training.deployment`。新增 `accounting --input <评价JSON>`，只读既有完整轨迹记录，重新核验终止状态与请求守恒，报告全体已观察请求的驻留量、完成时延和未完成数量；未全部自然结清时不报告总体完整端到端时延。

本轮从零启动命令是 `python -B -m training.deployment train-block --config configs/deployment158.json`，无续训入口。查询用 `status-block --config configs/deployment158.json`；分析用 `python -B research/REBUILD156/analyze.py --run <运行目录>`。所有结果位于 `runs/results/REBUILD158/`。未经完整验收，本原型不推荐作为正式长训或实际部署方案。

旧 `train`、`predict`、`check` 仍对应未被接受的REBUILD154实现，不能当成本轮算法。历史源码与原始证据保留，未在未经引用及恢复点核实前删除。项目未修改仿真物理过程，也没有干预远端进程。
