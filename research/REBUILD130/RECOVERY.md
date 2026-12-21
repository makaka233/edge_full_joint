# REBUILD130　第一阶段补充核验

原提交 `a6076cf7f491bfbdc5c487ae18ea820652d100ec` 的 187 个 JSON 保持不动。沿用 [原协议](PROTOCOL.md)。补充授权含初次执行在内最多 6600 次推进、100 分钟、16 路、800 MB。第一轮计数最后写到 2176，按再加一个 128 步记录间隔及 16 路在途调用保守上计 2320 次。运行时间初次约 13.5 分钟，按 15 分钟预留。诊断 169 次。其余 23 条最多各 171 次。按此计划总上界 6422 次。

1. 在原入口 `python -B -m training.deployment rebuild130 diagnose` 用未变的 129 库重放 302-B 的 80 档。逐字段核对 168 份报告，只在第 169 步重现原生请求元数据检查异常且已进入背景期时进入下一步。
2. 仅在隔离构建中修正尾段背景请求的帧号核对。到达在前 168 期的任何请求包含清尾过程中继续处理的请求，仍按到达时实际帧号严格核对。必须计数、记录首次背景请求对应的时间、期号及实际冻结帧，核对所有其他元数据与工作量，底层默认行为不变。
3. `python -B -m training.deployment rebuild130 resume` 只重放未完成的 23 个长程分支。原来的 168 条 P、R 分支和 303-B 基准第 71 期风险结果直接采用。按分支比对全体已存前缀，不改变初始图、样本、资源、外生流、调度和阈值。申明任何未结清或风险情况。复现、配对或守恒核验失败停止扩样。结果写到原目录的 `recovery` 子目录。

## 版本与复核步骤

从项目根目录执行。原始文件留在 [本地目录](../../runs/results/REBUILD130/manifest.json)，不需要为离线复核重新推进仿真。初次入口在没有本轮数据时才使用，见 [原协议](PROTOCOL.md)。首次异常的并发中断点不保证能够按墙钟时间重建。补充执行使用固定的 187 个 JSON，程序核对文件名和 SHA-256，拒绝覆盖已有目录。未持有初次数据的读者可用 [逐图表](EVIDENCE.md) 核对汇总，不能仅凭代码恢复中断瞬间。

- 原始构建依赖 [REBUILD129](../REBUILD129/AI_RESEARCH_REVIEW.md) 的 `load.dll` 和对应 154 份 JSON。
- 原库诊断提交 `e0ad75f6ba73a67a1346676e7503785d433afd47`。从初次存档出发，用 `python -B -u -m training.deployment rebuild130 diagnose`，保存到 `recovery/probe`。
- 续跑提交 `582f8a381bd082514d030369566996a49f20d897`。在原项目中使用 Zig 0.13.0 和下列 PowerShell 指令。仅在诊断确认后使用。第二个命令的时间保护自诊断启动时计，不能用过期清单直接续算。

```powershell
$res="runs/results/REBUILD130/recovery"
$zig=".\runs\results\NATIVE_7200S_WINDOWS\toolchain\ziglang\zig.exe"
$env:ZIG_LOCAL_CACHE_DIR="$PWD/$res/zig-local"
$env:ZIG_GLOBAL_CACHE_DIR="$PWD/$res/zig-global"
$flags=@("-std=c++17","-O2","-DREBUILD25_ACCEPTANCE","-DREBUILD29_ACCEPTANCE","-DREBUILD30_ACCEPTANCE","-DREBUILD47_CAPACITY","-DREBUILD51_OPEN","-DREBUILD58","-DREBUILD60","-DREBUILD61","-DREBUILD110","-DREBUILD111","-DREBUILD120_EXCEPTION","-DREBUILD121_AUDIT","-DREBUILD121_EXACT","-DREBUILD129_LOAD","-DREBUILD130_TAIL")
New-Item -ItemType Directory -Force -Path $res | Out-Null
& $zig version
& $zig c++ @flags -shared simulation/native/native_api.cpp -o "$res/tail.dll" 2> "$res/build.log"
if ($LASTEXITCODE -ne 0) { throw "Build failed" }
$env:OMP_NUM_THREADS="1"
$env:MKL_NUM_THREADS="1"
$env:OPENBLAS_NUM_THREADS="1"
python -B -u -m training.deployment rebuild130 resume
```

`REBUILD130_TAIL` 只适用于本研究的 168 期。帧从 0 计。对计分请求，仍将实际帧与到达时刻除以 7200 向下取整的结果比较。在仿真时刻 1,209,600 秒及之后到达的背景请求，另要求资源帧数恰为 168，到达不晚于当前时间，实际帧必须为 167。原有阶段、目标节点、工作量以及派发和接收的一一匹配仍须通过。同一背景请求可能被多次检查。`terminal` 中的 `tail` 六列为背景记账检查次数、首次触发的引擎时刻、对应请求的到达时刻、按到达时间计算的期索引、实际帧索引、帧数。未触发时六列均为零。

已有三次执行的存档时，只运行以下离线命令。报告程序按分支选择完整结果，同时复核中断前全部前缀、结清计分集合和运行版本。它不调用引擎。

```powershell
python -B -m unittest discover -s tests -p "test_rebuild1[23]*.py"
python -B tests/report_rebuild130.py --first-run
python -B tests/report_rebuild130.py
```
