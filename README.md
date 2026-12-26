# 协同边缘计算网络 · Agent-D 独立研究

研究问题是部署智能体能否从真实仿真交互中，自主学会各服务阶段的副本数量与位置，并在未见场景下持续承载请求、降低端到端时延和积压。

**当前处于需求讨论阶段。** 旧 Agent-D 已清理，新策略尚未设计。本分支没有可执行的模型训练或推理命令。

## 接续研究

1. [未完成工作清单](research/AGENTD_BACKLOG.md)列出当前问题、下一步、依赖和完成判据。
2. [执行日志](research/AGENTD_EXECUTION_LOG.md)记录方向变化、执行事实和证据边界。
3. [REBUILD172 单文件交接](research/REBUILD172/AI_RESEARCH_REVIEW.md)说明研究要求、代码清理和回归检查结果。

## 仍可使用的功能

从项目根目录运行 `python -B -m training.deployment --help`。用 `python -B -m training.deployment accounting --input <记录.json>` 对带有 `rows` 的仿真记录核验请求守恒和终止状态。未全部自然结清时，完整总体端到端时延留空。

物理仿真源码在 `simulation/native/`，Python 接口在 `training/environment.py`。回归输入在 `tests/fixtures/`，仅供物理检查。历史文档中的命令对应各自的 Git 版本。[归档索引](runs/archive/PATH_INDEX.csv)记录了清理前的路径和版本。
