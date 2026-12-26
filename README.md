# 协同边缘计算网络 · Agent-D 独立研究

研究问题是部署智能体能否从真实仿真交互中，自主学会各服务阶段的副本数量与位置，并在未见场景下持续承载请求、降低端到端时延和积压。

**REBUILD173 首版已完成20个真实任务并停止。** 查看[第20次更新与完整结果](research/REBUILD173/AI_RESEARCH_REVIEW.md#第20次更新)与[执行协议](research/REBUILD173/PROTOCOL.md)。尚未证明稳定承载或高阶协同收益。

## 接续研究

1. [未完成工作清单](research/AGENTD_BACKLOG.md)列出当前问题、下一步、依赖和完成判据。
2. [执行日志](research/AGENTD_EXECUTION_LOG.md)记录方向变化、执行事实和证据边界。
3. [REBUILD173 单文件交接](research/REBUILD173/AI_RESEARCH_REVIEW.md)记录算法、计量、真实训练、复查命令与证据位置。
4. [REBUILD172 清理记录](research/REBUILD172/AI_RESEARCH_REVIEW.md)保留研究起点。

## 项目入口

从项目根目录运行。Windows 下使用 PyTorch 和 NumPy，仿真器用 C++17 重新编译。工具链准备见[协议](research/REBUILD173/PROTOCOL.md)。下列命令会创建独立运行，已有目录不会覆盖。

```powershell
python -B -m training.deployment check --run check02 --threads 4
python -B -m training.deployment train --run repeat01 --seed 17301 --tasks 2 --threads 4
```

`check` 仅执行两周期结清及更新检查。`train` 每个任务固定168次部署并等待结清，只从随机初始化开始。

从项目根目录运行 `python -B -m training.deployment --help`。用 `python -B -m training.deployment accounting --input <记录.json>` 对带有 `rows` 的仿真记录核验请求守恒和终止状态。未全部自然结清时，完整总体端到端时延留空。

物理仿真源码在 `simulation/native/`，Python 接口在 `training/environment.py` 和 `simulation/agentd_env.py`。回归输入在 `tests/fixtures/`，仅供物理检查。历史文档中的命令对应各自的 Git 版本。[归档索引](runs/archive/PATH_INDEX.csv)记录了清理前的路径和版本。
