# 静态分阶段冗余部署与学习型动态调度

只新增comparison代码；基准a2d5dbcc；分支comparison/static-redundant-placement。方法和原文逐项对应见[PAPER_METHOD_AUDIT.md](PAPER_METHOD_AUDIT.md)。不是使用成熟D生成一次矩阵。

优化器只读取冻结物理资源和新生成的独立训练需求统计，不读取正式测试未来请求。每环境/种子执行一次有限SAA/GASS流程；物理期间部署不变、D/T不推理，成熟EXP115 last S真实逐阶段调度。完整学习状态只读。控制层调用原episode/settle，未复制事件、KKT或Reward实现。

```powershell
python -B -m comparison.static_placement.evaluate --phase prepare
python -B -m comparison.static_placement.evaluate --phase preflight
python -B -m comparison.static_placement.evaluate --phase solve
python -B -m comparison.static_placement.evaluate --phase run
python -B -m comparison.static_placement.evaluate --phase pause
python -B -m comparison.static_placement.evaluate --phase resume
python -B -m comparison.static_placement.evaluate --phase report
```

本轮保护清单由开始前全量SHA封存。首次迁移需要提供原成熟模型及已有八场景基准证据；不得用随机模型替代。prepare封存种子、参数、训练需求键和测试身份；preflight不推进物理时间；solve默认两个独立进程离线优化；run只评价基准两个种子，首8GS检查后从同一物理快照由新进程继续，不重跑前缀，总上限336GS。每8GS安全暂停，工程失败不自动重启。所有阶段模型不更新。

场景接口完全复用comparison/scenarios/environment.py；未来可显式`--phase solve --environment S1.0p25`仅进行该环境离线求解，本轮不执行扫描。物理run仍限定基准，额外正式场景需要单独登记预算。

保存位置：runs/results/comparison_evaluation/static_placement/。完整模型只读留在EXP115；本轮保存物理恢复状态、独立求解样本、所有遗传轨迹、请求和调度日志。public仅用于轻量证据备份。研究报告：research/STATIC_PLACEMENT/AI_RESEARCH_REVIEW.md。

本轮物理比较只验证基准实现，不是五方案八场景正式结论。适应度改善不等于真实KKT时延改善或理论收敛；不按结果修改算法、资源、种子和测试场景。
