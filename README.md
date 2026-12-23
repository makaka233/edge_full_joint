# 边缘计算服务部署 · REBUILD155 独立审查

研究目标仍未实现。本轮复核原始实验、当前仿真、动作合法性与奖励定义，补充包含失败及未完成请求的计量接口。没有交付新的训练成功模型，没有启动本轮训练或远端进程。

- [本轮单文件交接与证据边界](research/REBUILD155/AI_RESEARCH_REVIEW.md)
- [数学模型和训练目标审查](research/REBUILD155/MODEL.md)
- [动作分布与最终合法性证明要求](research/REBUILD155/ACTION_RESEARCH.md)
- [历史结果独立复算](research/REBUILD155/HISTORY_AUDIT.md)
- [Windows 复现命令](research/REBUILD155/PROTOCOL.md)

主入口保持 `python -B -m training.deployment`。新增 `accounting --input <评价JSON>`，只读既有完整轨迹记录，重新核验终止状态与请求守恒，报告全体已观察请求的驻留量、完成时延和未完成数量；未全部自然结清时不报告总体完整端到端时延。

当前 `train`、`predict`、`check` 仍对应未被接受的 REBUILD154 算法，不能将这些命令当成 REBUILD155 新算法启动或验收。历史源码与证据尚未归档删除。新方案必须满足本轮委托及后续关于最终模型绝不输出非法矩阵的证明条件，才可进入实施。
