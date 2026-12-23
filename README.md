# 边缘计算服务部署 · REBUILD153

Agent-D 在外部调用时读取可见观测，输出一张 22 × 32 的阶段与节点关联矩阵。调用时机和请求调度由环境侧控制。策略从随机权重学习可选位置、逐阶段副本数量和节点组合。训练使用图注意力网络、Actor-Critic 和跨批资格迹，流量预测只用已执行部署产生的观测作为训练标签。

- [Windows 从 GitHub 同步、从零训练、查看进度和打包](research/REBUILD153/PROTOCOL.md)
- [本轮设计、证据和适用范围](research/REBUILD153/AI_RESEARCH_REVIEW.md)
- [REBUILD150 远端结果复核](https://github.com/makaka233/edge_full_joint/blob/f4c0597e960f8a80037cd531766972cae882c693/research/REBUILD150/AI_RESEARCH_REVIEW.md)

在 Windows x64、Python 3.11、NumPy 2.4、PyTorch 2.11 和 Git 环境下，从仓库根目录进行工程检查。

```powershell
python -B -m training.deployment check
python -B -m unittest discover -s tests -v
```

统一入口为 `python -B -m training.deployment`。子命令 train 只支持从零训练，status 查看进度，audit 在完成后复核原始记录，predict 使用本次训练的末轮模型推理。始终启用流量预测。此前的 --flow 参数仅为命令兼容保留。

运行输出位于 `runs/results/REBUILD153/`，不随 Git 发布。工程检查不推进物理过程。训练质量和两周结清能力尚待远端验证。
