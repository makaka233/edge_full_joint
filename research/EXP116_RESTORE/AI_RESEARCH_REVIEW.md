# EXP116 回退与研究交接

研究负责人要求停止当前研究路线，将实际工作基准回退到 EXP116，并由其他研究员接手。EXP116 是唯一正式基准。后续实验均未获准取代它，也不能作为五种子正式收敛或八场景五方案胜出的证据。

## 版本与上手入口

| 用途 | Git 身份或原始入口 |
| --- | --- |
| 正式源码 | `5dabc081f7ed7a7a67bce2bf984e6b87430451fc` |
| 本机回退和交接分支 | `rollback/exp116-restored`，在回退前提交上恢复 EXP116 代码并添加本文件 |
| EXP116 比较协议 | [预登记](../EXP116/PROTOCOL.md)、[示例任务](../EXP116/job_example.json) |
| EXP116 比较源码 | [入口](../../scripts/exp116_compare.py)、[方案与场景](../../comparison/README.md)、[参数水平](../../comparison/scenarios/levels.json) |
| EXP115 成熟模型与训练记录 | [历史报告](https://github.com/makaka233/edge_full_joint/blob/a8927602861fb3f58a47387d6c1a2ff368f39bdf/research/EXP115/AI_RESEARCH_REVIEW.md)、[本地模型和逐请求配对审计](https://github.com/makaka233/edge_full_joint/blob/6f6254e1/research/DST_ROADMAP/EXP115_EVIDENCE_AUDIT.md) |
| 回退前研究归档 | `research/dst-stable-ds`，HEAD `8a285b21d37c2056904dc24af8a1e1924e4de39f`，已直接核对 GitHub 分支同一 SHA |
| 最近一次物理实验实际执行源码 | `feb4a7bb3dae95fe80ba9bec5536be3d38b0181c` |

研究负责人指定只回退代码。活动分支的源码、配置、测试及运行入口恢复为 EXP116。本地模型、日志、结果、历史研究文档和现有未跟踪文件留在原位。分支提交包含交接，提交号和历史记录与 EXP116 原始提交有区别。

在仓库根目录运行以下命令可核对正式代码范围。返回码为 0 且无差异输出时，该范围内的 Git 跟踪内容与 EXP116 一致。

```powershell
git diff --exit-code 5dabc081f7ed7a7a67bce2bf984e6b87430451fc -- configs edge_d edge_joint edge_s comparison scripts tests run.ps1 run.sh requirements.txt
```

用 `git status --short` 检查本机额外文件。仅阅读旧代码时，可用 `git show <SHA>:<路径>`。旧模型、结果和历史入口按其各自执行 SHA 读取。

## 历史证据及局限

| 实验 | 交接判断 |
| --- | --- |
| EXP125R6 | 第一次回退前的五种子长期训练。五个种子均因部署 MILP 超时提前退出，只完成 8,851／25,200 训练 GS，没有执行最终独立测试。[原报告](https://github.com/makaka233/edge_full_joint/blob/00e3b582cc401f304b84bd21fcdfae38c91bf783/research/EXP125R6/AI_RESEARCH_REVIEW.md) |
| EXP126／127 | 理论分流未反映 S 的真实选择。逐候选重新推理 S 成本高，且未取得真实性能改善证据。[EXP126](https://github.com/makaka233/edge_full_joint/blob/db4a39ba/research/EXP126/AI_RESEARCH_REVIEW.md) · [EXP127](https://github.com/makaka233/edge_full_joint/blob/91aa4ca9/research/EXP127/AI_RESEARCH_REVIEW.md) |
| EXP128／129 | EXP128 接通了连续物理 D/S/T 执行与更新，历史比较同时改变了多个因素。EXP129 的 D 联合目标信用在其数学假设下成立，公平独立评价仍未通过，并出现积压与截尾。[EXP128](https://github.com/makaka233/edge_full_joint/blob/463e3efa/research/EXP128/AI_RESEARCH_REVIEW.md) · [EXP129](https://github.com/makaka233/edge_full_joint/blob/3a882323/research/EXP129/AI_RESEARCH_REVIEW.md) |
| EXP130／DST_DYNAMIC | 两个 GS19 同状态分叉中，接受原候选显著优于 KEEP，属于局部 T 排序错误证据。两种子的 32 条成熟冻结轨迹显示学习型 T 有节省切换费的价值，持有费约占总部署费的 97.89%–99.70%。正式非劣性阈值仍未批准。[EXP130](https://github.com/makaka233/edge_full_joint/blob/518dc4c3/research/EXP130/AI_RESEARCH_REVIEW.md) · [DST_DYNAMIC](https://github.com/makaka233/edge_full_joint/blob/d393652b/research/DST_DYNAMIC/AI_RESEARCH_REVIEW.md) |
| DST_GRAPH_D／DST_CF_D／DST_COST_D | 图编码与低秩动作获得部分独立时延收益，经济性未通过。物理反事实未降低同批优势方差，增加计算与持有成本。成本敏感动作的结果及费用口径保留在原报告。[图架构](https://github.com/makaka233/edge_full_joint/blob/483c96ff/research/DST_GRAPH_D/AI_RESEARCH_REVIEW.md) · [反事实](https://github.com/makaka233/edge_full_joint/blob/76aec537/research/DST_CF_D/AI_RESEARCH_REVIEW.md) · [成本动作](https://github.com/makaka233/edge_full_joint/blob/07cf17e3/research/DST_COST_D/AI_RESEARCH_REVIEW.md) |
| DST_CONSTRAINED／DST_FEASIBLE_D | 候选 400 ms 目标有独立评价可行性证据。成本收益未稳定跨种子复现。可行性优先使用成熟 D64 继续训练，不能代表从零联合学习。[约束目标](https://github.com/makaka233/edge_full_joint/blob/2587b5f2/research/DST_CONSTRAINED/AI_RESEARCH_REVIEW.md) · [可行性优先](https://github.com/makaka233/edge_full_joint/blob/da5d80f5/research/DST_FEASIBLE_D/AI_RESEARCH_REVIEW.md) |
| DST_JOINT_DS | 原局部 S 信用可完成从零 D/S 联合更新，但独立表现跨种子分化。系统级 S 信用两个种子分别在 GS336 和 GS27 因连续严重积压触发停止。[原报告](https://github.com/makaka233/edge_full_joint/blob/f9956fcd/research/DST_JOINT_DS/AI_RESEARCH_REVIEW.md) |

## 最近一轮为何不采用

DST_STABLE_DS 在相同外生需求下完成六条 504 GS 从零 D/S 轨迹，每条真实更新 D 63 次、S 4,032 次，T 使用固定时机。正式训练及评价合计 4,560 GS，历史同状态诊断另计 44 GS。共同需求设计排除了本轮的外生请求差异，但 D、S 初始化同时变化，无法单独归因到某个模块。[执行与预算](https://github.com/makaka233/edge_full_joint/blob/8a285b21d37c2056904dc24af8a1e1924e4de39f/research/DST_STABLE_DS/verification.json)

新图 Critic 没有获得稳定的独立收益。以原架构 A 为参照，图 Critic B 的最终增长／下降惩罚 E2E 差值在 20261113 为 −0.19／−4.63 ms，在 20261117 为 +68.68／+71.36 ms。后者的原始累计 Reward 分别低 22.224 和 20.018。额外将乘子输入 Actor 的 C 也未修复分化。组件终点误差偏大，所有 378 次 Actor 更新触及原裁剪阈值。现有证据不足以将失败单独归因于 Critic、自举、Actor 或 S。[总报告与原始图表](https://github.com/makaka233/edge_full_joint/blob/8a285b21d37c2056904dc24af8a1e1924e4de39f/research/DST_STABLE_DS/AI_RESEARCH_REVIEW.md) · [价值面板](https://github.com/makaka233/edge_full_joint/blob/8a285b21d37c2056904dc24af8a1e1924e4de39f/research/DST_STABLE_DS/value_panel.json)

## 原始证据位置

- 本机项目根目录为 `C:/Users/1/Desktop/edge_full_joint`。最近一轮原始记录位于 `runs/results/DST_STABLE_DS/`，各组为 `<初始化>.<组别>/`，其中包含 `GS0.pt`、`GS168.pt`、`GS504.pt`、`train*.json` 和 `eval*.json`。本次回退前重新核验了归档清单的 90 个路径及 SHA256，全部匹配。[归档清单](https://github.com/makaka233/edge_full_joint/blob/8a285b21d37c2056904dc24af8a1e1924e4de39f/research/DST_STABLE_DS/manifest.json)
- EXP115 两个成熟 `last.pt` 位于 `runs/results/EXP115/multi/seed20261113/models/last.pt` 和 `runs/results/EXP115/multi/seed20261117/models/last.pt`。本次复核文件 SHA256，分别为 `657162537f6e0d59d6fb8a5953013e35f6248126f6c19baa3812a50ceb1220ad`、`07dc7039ff1a56c9204016019e003488fad6da21d0136fea0b45f44449b139c3`。可在项目根目录用 `Get-FileHash -Algorithm SHA256 -LiteralPath <路径>` 验证。权重和大型账本留在执行机。

## 接手边界

研究工作暂停。待研究负责人重新授权后，优先从 EXP116 和已有八场景五方案结果恢复可核验的差距账本，逐一核对 P1 对 P3/P4 在相同环境、模型与需求身份下的时延、尾部可靠性、持有费和切换费。随后由接手研究员用来源独立的证据判断部署、调度和时机分别提供了多少增量，先核实已有对照，再确定新实验。当前没有任何后续候选获得正式晋级，也没有新启动训练或评价。本次回退新增物理 GS 与训练更新均为 0。
