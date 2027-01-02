# REBUILD207 · 协同边缘计算联合仿真

当前研究使用 `python -m training.deployment physical207`。四系统开发对照和跨期工程复核已结清，性能与学习验收尚未通过。下方是早期归档。

[本轮交接](research/REBUILD207/AI_RESEARCH_REVIEW.md) · [物理协议](research/REBUILD207/PROTOCOL.md) · [复现与证据目录](research/REBUILD207/REPRODUCTION.md)

## REBUILD192-H10 · 协同边缘计算中的分阶段服务冗余部署

**阶段性研究归档**　一个从随机初始化开始的 Agent-D 训练种子。固定请求调度与部署触发，保留全部训练回合、失败记录和独立生成的开发评估系统。此版本未获得最终验收。

[研究报告](research/REBUILD192/AI_RESEARCH_REVIEW.md) · [实验协议](research/REBUILD192/H10.md) · [配置与种子](research/REBUILD192/H10_CONFIG.json) · [复现与校验](research/REBUILD192/H10_REPRODUCE.md) · [GitHub Release](https://github.com/makaka233/edge_full_joint/releases/tag/REBUILD192-H10)

| 训练与评估 | 结果 |
|---|---:|
| 实际非零 Actor 更新 | 1,536 |
| 固定长度训练回合 / 实际部署 | 6,144 / 73,728 |
| 24 个共同单日系统，第 1,152 → 1,536 次 | 425.18 → 375.99 ms |
| 8 个共同 28 天系统，第 512 → 1,536 次 | 1,775.08 → 370.39 ms |

按请求量汇总，包含自然结清。第 1,000 次长流均值一度回退至 41.078 秒。末次仍有约 639 秒的长尾请求。首次自然平台时间、高维联合学习的独立收益和跨种子可靠性仍未确定。

[末次模型](https://github.com/makaka233/edge_full_joint/releases/download/REBUILD192-H10/REBUILD192-H10-model-w01536.pt) · [原始回合表](https://github.com/makaka233/edge_full_joint/releases/download/REBUILD192-H10/REBUILD192-H10-episodes.csv) · [共同系统评估表](https://github.com/makaka233/edge_full_joint/releases/download/REBUILD192-H10/REBUILD192-H10-panels.csv) · [训练和评估账本](https://github.com/makaka233/edge_full_joint/releases/download/REBUILD192-H10/REBUILD192-H10-records.zip) · [完整文件索引](https://github.com/makaka233/edge_full_joint/releases/download/REBUILD192-H10/REBUILD192-H10-files.csv)

![H10 全部 6144 个回合与共同系统评估](https://github.com/makaka233/edge_full_joint/releases/download/REBUILD192-H10/REBUILD192-H10-curve.png)

源码使用本仓库原有入口 [training/deployment.py](training/deployment.py)，核心为 [training/quartet192.py](training/quartet192.py)。大体积结果均随 Release 提供，GitHub 自动生成的 Source code 压缩包只包含 Git 文件。分支保留项目原有目录，H10 所用文件以 [来源清单](research/REBUILD192/H10_SOURCES.json) 为准。
