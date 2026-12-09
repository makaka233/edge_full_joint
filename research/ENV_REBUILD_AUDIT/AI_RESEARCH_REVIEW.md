# ENV_REBUILD_AUDIT 研究交接

已从指定46676aa精确提交完成本轮三阶段诊断。执行代码SHA：`fcaf7eb2646f4d5d3acc6f50a0cb8e60d2477704`；分支：research/env-rebuild-audit-46676。最终文档/证据提交SHA由运行根pipeline_status.json及`git log -1`给出，避免在提交中伪造自引用SHA。

结论优先看 [FINAL_DIAGNOSIS.md](FINAL_DIAGNOSIS.md)，数值与范围以三个阶段报告为准。实际物理评价9,272窗口、4,636,874请求；新增训练0GS。两种子物理评价，五种子历史账本审计。未合并后续P30–P35代码，正式源码范围与46676aa无差异。

最明确的连接问题是T阶段经验加入旧Replay而OutcomeScheduler从另一份history更新；最明确的解释问题是GS轴混合不同物理轨迹；D/T长期价值的可利用程度按配对实验报告，不能从曲线形状直接宣布环境太简单或算法收敛。

原模型、日志、失败和主仓库工作区未覆盖。新结果放在主仓库runs/results/ENV_REBUILD_AUDIT，独立源码目录是其source子目录；Git中的小型证据在该独立源码的runs/results/ENV_REBUILD_AUDIT。原始请求/队列大文件不重复打包，哈希索引定位本地原件。

复现命令与模型要求见[REPRODUCTION.md](REPRODUCTION.md)。若独立机器没有原权重，不可用随机模型代替；报告应降为只读证据核验。所有未证明事项列在最终报告，后续修复另开独立对照，不自动继续叠加机制。
