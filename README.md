# 边缘计算服务部署 · REBUILD154

Agent-D 在外部调用时读取可见状态，输出一张 22 × 32 部署矩阵。并行选择阶段副本数量与条件节点集合。使用图注意力、流量预测、带条件价值基线的 Actor-Critic 和跨批资格迹。调用时机、调度、物理过程和风险停算由原环境控制。

- [Windows 从 GitHub 同步、预检、从零训练、查看和打包](research/REBUILD154/PROTOCOL.md)
- [本轮算法、目标边界、逐阶段概率核对和验收要求](research/REBUILD154/AI_RESEARCH_REVIEW.md)
- [REBUILD153 失败复盘](research/REBUILD153/AI_RESEARCH_REVIEW.md)

Windows x64，Python 3.11、PyTorch 2.11、NumPy 2.4、Git。主入口为 `python -B -m training.deployment`。check 和单元测试不推进仿真。train 仅接受新运行，status 查询，audit 对已结束的运行复算，predict 只用于本轮末轮模型推理。输出保存在 `runs/results/REBUILD154/`。尚无 154 远端训练成绩。
