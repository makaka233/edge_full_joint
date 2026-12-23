# 边缘计算部署 · Agent-D

当前分支为 REBUILD151。一个外部调用生成一张 22 × 32 二值部署矩阵。部署时机和请求调度均由环境侧控制。训练从随机初始化开始，终版在原引擎上验收。**当前只完成工程验证，尚无本版训练效果证据。**

[Windows 同步、运行与核验](research/REBUILD151/PROTOCOL.md) · [设计依据和限制](research/REBUILD151/AI_RESEARCH_REVIEW.md)

在 Windows x64 仓库根目录使用 Python 3.11、CPU、PyTorch 2.11、NumPy 2.4 和 Git。单一入口为 `training.deployment`。

```powershell
python -B -m training.deployment check
python -B -m unittest discover -s tests -v
python -B -m training.deployment status
```

仅在准备开始新训练时执行 `python -B -u -m training.deployment train`。完成后执行 `python -B -m training.deployment audit`，在对应的 `runs/results/REBUILD151/run-*` 目录打开 `curves.html` 和 `audit.json`。程序完成、记录核对一致及性能达标需要分别判断。

## 代码

| 模块 | 职责 |
|---|---|
| [actor](agents/deployment/actor.py) | 观测、GRU、双图 GATv2、集合打分及价值网络 |
| [distribution](agents/deployment/distribution.py) | 节点并行选集合、覆盖协调和路径概率 |
| [flow](agents/deployment/flow.py) | 预测派发、有向链路流量和资源共享时间 |
| [learning](training/learning.py) | 训练反馈、跨批归因和策略梯度 |
| [rollout](training/rollout.py) | 环境交互、原始记录、配对和两周验收 |
| [flow_checks](training/flow_checks.py) | 引擎一致性、随机策略对照、复算及曲线 |
| [deployment](training/deployment.py) | 从零训练、预检、状态、验收和推理 |
| [环境](training/environment.py) | [原生引擎](simulation/native)接口 |
| [配置](configs/deployment.json) | 训练及验收预算，另见[审计配置](configs/flow.json) |
| [测试](tests) | 零推进工程验证和引擎回归输入 |

旧研究入口请使用对应 Git 版本。[REBUILD150](https://github.com/makaka233/edge_full_joint/tree/edec640702070b9447e746a13b7c52e675acf7b4) 保留旧策略、旧命令及其历史复核依赖。当前训练无需历史模型、运行数据或专家布局。
