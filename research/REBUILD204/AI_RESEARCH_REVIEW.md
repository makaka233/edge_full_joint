# REBUILD204 · Agent-D V1

[预登记](PROTOCOL.md) · [方案记录](V1.md)

物理基准 84bf68362cfa87e53defca97e631ac7ef88f20b3。D204-1 单元及接口联测 23 项通过。联测 21 阶段、37 节点，2 秒 386 次请求，两臂各与原版全数组一致，重放误差与原策略 KL 均为零。另一个 30 秒随机部署真实均时延 9271.08 ms，单次执行墙钟 25.38 秒，仅作成本风险提示。尚不推断学习效果。运行提交与配置位于 runs/results/REBUILD204/D4_s1/run.json。

## 首批记录

训练程序提交 92f537b637b5a629b1f8414551a7bba9efa671bf，D4_s1，不接受续训。首批短执行 88632 请求执行，独立抽验 J=2。完整高精度进度与更新以批次子目录、updates.jsonl 为准。短时样本不能代替完整回报。

独立加速审查命令为 `python -B -m training.throughput204 <新标识>`，再运行 `python -B -m training.verify204 <同一标识>`。核查所有数组，另记耗时。现场 opt5 此次只用作独立测量。批量重放通过 `python -B -m pytest -p no:cacheprovider -q -s tests/test_replay204.py` 验证。训练工程计时须单列抽验、Actor、物理监督、共同 KL 和全流程，未完成 10 次有效更新前不把单项数字换算成实测训练收益。
