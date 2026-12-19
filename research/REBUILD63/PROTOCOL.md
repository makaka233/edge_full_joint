# REBUILD63　同环境承载与探索审查协议

本轮仅复核全网承载和部署动作空间，A2C 去留另议。运行前锁定下列内容。

- 沿用 [REBUILD62](../REBUILD62/AI_RESEARCH_REVIEW.md) 的 4ccf263d5eb228ba4d8f7491a39650558f8627e2 源码环境及其分发 DLL。固定 S、2/4/8 Gbps、有线及计算分配、开放到达和风险判据不变。八条留出种子从 59000000 起，步长 16。每条 168 期，每期 7200 秒，另计自然尾段。每条独立从初始状态开始。
- 仅 R0、R1、R2、R3，按 [REBUILD51 原模板哈希](../../tests/verify_rebuild51.py) 和 [fixed47 扩容映射](../../training/paired.py) 绑定每条轨迹起始配额。每张 83 个副本，运行全程保持。每个环境内先后执行四项，最多 8 路并行、5376 个计分期、墙钟 3600 秒。到边界停止，慢调用可能超时。风险、未完成单列，不重选。只用于环境诊断，不进入智能体。
- 各映射规则分别报告自然结清数、逐路亚秒数、逐路及完整八路按请求合并的平均时延。另报每个环境是否至少有一个成功对照。不同环境分别有解不等于同一规则或策略八路通过。用可比的累计请求、业务计数及资源帧复核同源条件。保留失败，禁止把失败前缀当完整时延。
- 仅从既有 REBUILD62 分析包核对动作统计、连续承载长度与风险。结合掩码、物理容量及布局推导策略支持范围。不搜索新布局，不训练或调参，不以一次抽样频率推断全体合法矩阵分布。

项目根目录运行，需空的 fixed 目录位置，运行后不重复执行。

~~~powershell
$env:PYTHONPATH=$PWD.Path
New-Item -ItemType Directory -Force -Path runs/results/REBUILD63 | Out-Null
python -B -u tests/accept_rebuild63.py > runs/results/REBUILD63/system.log 2> runs/results/REBUILD63/system.err
~~~

[脚本](../../tests/accept_rebuild63.py) 复用原 Environment、系统对照单轨迹执行和守恒检查。[清单](../../runs/results/REBUILD63/fixed/manifest.json) 含执行提交、哈希、种子和预算。[汇总](../../runs/results/REBUILD63/fixed/summary.json) 与 [结束记录](../../runs/results/REBUILD63/fixed/end.json) 仅在本机。

## 运行后只读复核

[汇总复核脚本](../../tests/report_rebuild63.py) 使用本机 REBUILD62-analysis.zip 与上述 fixed 目录。按初始配额重新计算既有映射，核对原清单哈希并按行优先顺序验证部署掩码。只初始化环境，不推进仿真时间，不生成策略动作。

~~~powershell
$env:PYTHONPATH=$PWD.Path
python -B tests/report_rebuild63.py
~~~

复核在完整重合的计分边界比较 Agent-D 与固定对照的累计请求总数及八类业务计数。包中不含逐请求指纹，不能独立复核其全部到达时间。固定对照间另核对指纹及资源帧。下界为补充诊断，使用完整对照确定的外生请求数，绝不将停算轨迹填入完整时延列。
