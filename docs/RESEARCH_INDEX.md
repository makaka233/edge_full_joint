# 研究与历史证据索引

## 2026-12-13 城市联合决策建模

[本轮交接](../research/URBAN_DST_MODEL_20261213/AI_RESEARCH_REVIEW.md)记录 D/S/T 的数学设计和删除边界。全程冷启动训练、密度偏好、四维读出、V6 独立排序器及专用入口已退出活动工程。旧报告的相对源码链接和复现命令以[删除前提交 f4d9d2c3](https://github.com/makaka233/edge_full_joint/tree/f4d9d2c35eb9036a6a92919e209b0bd17adeafbf)为准，历史报告和运行记录原位保留。可用 `git show f4d9d2c35eb9036a6a92919e209b0bd17adeafbf:<旧路径>` 只读查看。逐路径恢复地址见 [PATH_INDEX.csv](../runs/archive/PATH_INDEX.csv)，旧索引原文及哈希见[本轮材料清单](../runs/results/URBAN_DST_MODEL_20261213/inventory_public.json)。本次只验证新增索引行。

当前开发边界见 [当前架构](CURRENT_ARCHITECTURE.md)，日常入口见 [根 README](../README.md)。本索引不重写历史报告，也不把报告中的“当前”“正在运行”解释为本机此刻状态。

2026-12-12 工程整理按顺序查阅：[入口与身份](../research/PROJECT_SIMPLIFY_20261212/AI_RESEARCH_REVIEW.md)、[Windows 最小运行](../research/NATIVE_7200S_WINDOWS_VERIFY_20261212/AI_RESEARCH_REVIEW.md)、[核心职责拆分](../research/CORE_STRUCTURE_SIMPLIFY_20261212/AI_RESEARCH_REVIEW.md)、[核心收拢与重构验收](../research/PROJECT_CORE_CONSOLIDATION_20261212/AI_RESEARCH_REVIEW.md)。各轮保留独立提交与验证范围，不构成新的学习效果结论。当前活动源码已迁入根工程核心包，使用根 README 中的统一入口。

## 当前开发候选

以下材料已包含在原备份提交 [`2a3575739256f94d1557ee74a075f6ef830e84bd`](https://github.com/makaka233/edge_full_joint/tree/2a3575739256f94d1557ee74a075f6ef830e84bd/research/NATIVE_7200S_BACKUP_20261211) 中。

| 材料 | 用途 |
| --- | --- |
| [备份入口](../research/NATIVE_7200S_BACKUP_20261211/README.md) | 候选来源、原始 ZIP、无模型和未验收状态 |
| [备份元数据](../research/NATIVE_7200S_BACKUP_20261211/BACKUP_METADATA.json) | 原档案 SHA256、参考提交与 `UNVERIFIED_BACKUP_BLOCKED` 状态 |
| [工程交接](../research/NATIVE_7200S_BACKUP_20261211/source/REBUILD_VALIDATION_REPORT.md) | 原交付的实现与验证说明 |
| [已验证范围与阻塞项](../research/NATIVE_7200S_BACKUP_20261211/source/docs/CURRENT_VERIFIED_SCOPE_AND_BLOCKERS.md) | 原报告支持的结论，以及尚缺的内部事件配对和正式长时序验收 |
| [源 Python P9 档案配对](../research/NATIVE_7200S_BACKUP_20261211/source/docs/P9_ARCHIVED_PYTHON_REFERENCE_PARITY.md) | 归档请求终态配对的来源和有效范围 |
| [配对之后剩余验收](../research/NATIVE_7200S_BACKUP_20261211/source/docs/REMAINING_ACCEPTANCE_AFTER_SOURCE_PARITY.md) | 防止将部分配对当作完整发布验收 |

候选参考源码为 `733dbbc77d8e392e33808456efd1ed0297ab64df`。原 ZIP 保留浏览目录省略的部分原始证据与二进制测试输入；浏览目录并非完整实验档案。原报告中的 55 项测试、40 GS 前缀等属于此前执行环境，不能直接套用到本机。本轮本机回归和新增物理窗口单独登记于最新交接，未复算原40 GS前缀。

## 根工程 P0–P9 历史报告

这些文件保留在原位置；均可从 [备份提交的固定根目录](https://github.com/makaka233/edge_full_joint/tree/2a3575739256f94d1557ee74a075f6ef830e84bd) 追溯。阶段编号是原研究记录，不代表所有阶段均通过本机验收。

| 阶段 | 报告 |
| --- | --- |
| P0 | [P0_RESEARCH_REPORT.md](../P0_RESEARCH_REPORT.md) |
| P1 | [P1_IMPLEMENTATION_REPORT.md](../P1_IMPLEMENTATION_REPORT.md) |
| P2 | [P2_IMPLEMENTATION_REPORT.md](../P2_IMPLEMENTATION_REPORT.md) |
| P3 | [P3_RESEARCH_REPORT.md](../P3_RESEARCH_REPORT.md) |
| P4 | [P4_RESEARCH_REPORT.md](../P4_RESEARCH_REPORT.md) |
| P5 | [P5_RESEARCH_REPORT.md](../P5_RESEARCH_REPORT.md) |
| P6 | [P6_CONTINUOUS_JOINT_STATUS.md](../P6_CONTINUOUS_JOINT_STATUS.md) |
| P7 | [P7_IMPLEMENTATION_REPORT.md](../P7_IMPLEMENTATION_REPORT.md) |
| P8 | [P8_RESEARCH_REPORT.md](../P8_RESEARCH_REPORT.md) |
| P9 | [P9_PHYSICAL_ACCEPTANCE_REPORT.md](../P9_PHYSICAL_ACCEPTANCE_REPORT.md) |

P5 近似方案未获得正式训练授权。根 P9 报告与后来的原生备份报告具有各自的代码身份和已执行范围，不能叠加测试数量后宣称同一个版本已完整通过。

## 冷启动与正式历史基准

| 身份 | 证据入口 | 解释边界 |
| --- | --- | --- |
| COLD_START | [交接](../research/COLD_START/AI_RESEARCH_REVIEW.md)、[审查](../research/COLD_START/RESEARCH_REVIEW.md)、[协议](../research/COLD_START/PROTOCOL.md) | 本分支保留的历史研究记录；记录中的取样进度与运行状态对应原时点 |
| 冷启动固定快照 `46676aa13c1702d09ba8d23ab5a6f89f88ebd87c` | [固定源码与记录](https://github.com/makaka233/edge_full_joint/tree/46676aa13c1702d09ba8d23ab5a6f89f88ebd87c) | 早于当前 7200 秒参考实现；不混用模型、时域与物理参数 |
| EXP116 正式基准 `5dabc081f7ed7a7a67bce2bf984e6b87430451fc` | [固定提交](https://github.com/makaka233/edge_full_joint/tree/5dabc081f7ed7a7a67bce2bf984e6b87430451fc)、[EXP115 协议](https://github.com/makaka233/edge_full_joint/blob/5dabc081f7ed7a7a67bce2bf984e6b87430451fc/research/EXP115/PROTOCOL.md)、[EXP116 比较入口](https://github.com/makaka233/edge_full_joint/blob/5dabc081f7ed7a7a67bce2bf984e6b87430451fc/scripts/exp116_compare.py) | 正式历史身份保留；当前候选未因工程整理而取代它 |

## 本机遗留资料与恢复边界

开始本轮整理时，本机还存在 `research/ENGINEERING_CLEANUP/`、若干旧 `docs/` 文件及 `runs/archive/PATH_INDEX.csv`，但它们未被当前分支跟踪。它们可能来自其他历史分支或既有本地工作；目录存在不等于当前远端分支包含这些文件。

本机 `research/ENGINEERING_CLEANUP/AI_RESEARCH_REVIEW.md` 记载过 2026-12-04 的独立清理、不同源码提交和归档路径。该结果不能直接描述本轮工作区，也不能据此自动搬走当前文件。本轮保留这些资料，不覆盖旧说明，不把未核验的本地文件混入新提交。

查找历史材料时按以下顺序处理：

1. 确认实验报告注明的完整执行 SHA，而不是仅看同名目录或当前分支。
2. 用 `git show <SHA>:<路径>` 阅读对应历史源码；需要运行时再恢复匹配版本和依赖。
3. 查现有 `runs/archive/PATH_INDEX.csv` 的旧路径、实际位置和恢复身份；本索引未替代或重建该文件。
4. 单独确认模型、Replay、原始请求和物理检查点是否真实存在。Git 中有源码或报告，不代表大型运行数据已有备份。
5. 对缺失、只在本机存在或尚未核验的材料明确标注，不用新模型或新随机结果补充成历史记录。

后续每轮统一在 `research/<实验编号>/AI_RESEARCH_REVIEW.md` 交接，原始产物位于 `runs/results/<实验编号>/`。最新重构已向[原有路径索引](../runs/archive/PATH_INDEX.csv)追加72条活动源码、测试、兼容入口映射；原633条记录的字节前缀保持不变。追加前原索引已保存在提交 `7d9c5169239caa21d15615150a871e59ece5e637` 的本轮结果目录中。本轮未重新验证全部旧633条记录的来源，也未移动历史模型、日志或本机独有研究材料。旧候选的完整可执行版本仍按 `dfc62bfc9aa5112c3a460d3a1faef49582043aed` 查询。
