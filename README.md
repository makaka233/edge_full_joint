# 边缘计算服务部署

Agent-D 在每个外部调用边界读取可见系统状态，生成一张 22 × 32 部署矩阵。每个阶段至少一份，受各节点 RAM 和 SSD 配额限制。部署时机和请求调度由环境侧控制。最终评价使用两周计分请求全部结清后的平均端到端时延。

当前实现用 GRU 编码历史，用 GATv2 处理有向物理路径和业务依赖。先给每个阶段选择一个位置，再决定额外副本数并抽取对应的节点集合。训练使用同步 Actor-Critic 和广义优势估计。[REBUILD148](research/REBUILD148/AI_RESEARCH_REVIEW.md) 两周验收失败。

## REBUILD150 部署训练

使用 `--flow` 启用新策略。网络学习逐阶段派发、有向链路流量和资源共享时间，每次内部选址前重算预测，用真实奖励学习如何调整数量与位置概率。训练观察库、评价库和历史验收的校验摘要均随 Git 提供，无需历史训练目录或模型。尚无新版本训练效果结论。详见[运行说明](research/REBUILD150/PROTOCOL.md)和[交接报告](research/REBUILD150/AI_RESEARCH_REVIEW.md)。

```powershell
python -B -m training.deployment check --flow
if ($LASTEXITCODE -ne 0) { throw 'Preflight failed' }
python -B -u -m training.deployment train --flow
```

在另一窗口用 `python -B -m training.deployment status --flow` 查询。推理使用 `predict --flow` 并指定新运行目录、模型种子和观测。下方不带 `--flow` 的命令保留给 REBUILD148。

## 离线检查

使用 Windows x64，Python 3.11、NumPy 2.4、PyTorch 2.11 和 Git。在仓库根目录执行。当前测试引擎已随源码提供，在 CPU 上运行。

```powershell
python -B -m training.deployment check
python -B -m unittest discover -s tests -v
python -B -m training.deployment status
```

## 独立训练与推理

`python -B -u -m training.deployment train` 会启动实际仿真并在 `runs/results/REBUILD148/` 新建独立目录。每次都以两组随机初始化和空优化器开始。没有加载历史模型、选择最优轮次或续训的选项。查询进度可在另一个窗口执行以下命令。

```powershell
python -B -m training.deployment status
```

每个运行目录包含 `status.json`、`metrics.jsonl`、各批次的请求和部署记录、最终模型。只有 `predict` 可以只读加载本次生成的终版模型。输入 NPZ 需包含当前 `obs`、`valid` 和 `frame`，分别来自 `Environment.observe()` 和 `Environment.resources()`。

```powershell
$run = (Get-ChildItem .\runs\results\REBUILD148 -Directory -Filter 'run-*' |
    Sort-Object Name -Descending | Select-Object -First 1).FullName
python -B -m training.deployment predict --run "$run" --seed 148101 --input observation.npz --draw 1
```

## 项目结构

| 文件 | 责任 |
|---|---|
| [actor.py](agents/deployment/actor.py) | 系统观测、物理图和服务链注意力、部署打分 |
| [flow.py](agents/deployment/flow.py) | 流量预测、共享时间预测及动作概率调整 |
| [flow_checks.py](training/flow_checks.py) | 两套引擎一致性、历史对照及关闭预测输入的评价 |
| [distribution.py](agents/deployment/distribution.py) | 覆盖、数量与固定大小节点集合的抽样和概率计算 |
| [learning.py](training/learning.py) | 逐期奖励、跨期优势和价值学习 |
| [deployment.py](training/deployment.py) | 唯一程序入口、初始化、训练、验收和推理 |
| [environment.py](training/environment.py) | 原生仿真接口 |
| [rollout.py](training/rollout.py) 和 [deployment_feedback.py](training/deployment_feedback.py) | 运行轨迹、请求守恒、风险停算及结清核对 |
| [deployment.json](configs/deployment.json) | 随机种子、训练配置和资源预算 |
| [simulation/native](simulation/native) | 物理引擎源码 |
| [tests](tests) | 当前策略测试、原生回归测试和输入 |

[当前交接](research/REBUILD148/AI_RESEARCH_REVIEW.md) · [实验口径](research/REBUILD148/PROTOCOL.md) · [历史路径索引](runs/archive/PATH_INDEX.csv)

`research/` 中旧版文档和 `toodo.md` 为历史记录，其中的命令和相对源码链接适用于相应版本。旧算法和脚本可在 [归档提交](https://github.com/makaka233/edge_full_joint/tree/43fdbb12579a4ff4c1c392a3b188108b7fbf80bb) 查看。当前源码和配置均不从归档或历史结果读取策略。如果同一仓库仍有旧版本仿真在运行，请等它退出并保存结果后再切换版本。
