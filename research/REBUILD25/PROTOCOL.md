# REBUILD25　全网验收协议

[候选参数与假设](../REBUILD24/SYSTEM_PARAMETERS.md) · [运行入口](../../tests/verify_rebuild25.py)

## 运行前冻结

仅验证一套参数，无训练、调参、轨迹筛选、补选布局及局部干预。以原引擎为准，正式版无验收开关。验收版用 REBUILD25_ACCEPTANCE 开启被动计时与全网对照。保留原物理规则和自然结清，计分请求按到达时间划分，尾段继续生成外生需求。目标为汇总完成时延除以计分请求总数。保留每窗实际吞吐、在途和外生机会指纹。未结清不作为正常完成。运行前将代码提交号、DLL 和所有矩阵的哈希写入本地 manifest.json。

- 四个自然种子固定为 31000000、31000016、31000032、31000048。R0 至 R3 按 REBUILD24 交接规则，将每个位置组的业务编号整体加 0 至 3 后模 8，双阶段链省略 P。全网布局仅用于验收。四种子配四布局连续 84 期，每期两小时，共 1344 期。
- 每个种子以前 36 期在途面积除以实际请求数最低者为共同起点，同值按编号小者。第 72 小时从同一断点换至其余三份完整矩阵，保持分支沿用原记录，共 576 期。比较后四天和全周时延、四个连续自然日的改善与吞吐。区间按累计面积差除以新增请求数，结清计入末段。报告全部切换。沿用后窗至少改善 5%、四段均改善且全周改善的持续收益判据。另将事后最有利的切换含保持与每条自然周的最强固定对照比较，仅作四份布局内的诊断。不能外推到全部布局或可学习策略。
- 全网交叉对照采用四种子、四布局、8 种组合各 4 期，共 512 期。开关位 1 将原固定 S 换为到当前执行位置的有线独占时间最小者，同值取最小编号。位 2 将 CPU 换为均分，位 4 将有线换为均分。原规则位为 0。每项按其余两位完全匹配作差，正改善表示原规则更好。展示八组合与全量配对统计，比较激活量和实际吞吐。仅比较给定规则，不声称任何分配器最优。
- 另用原 Agent-D，REBUILD10 初始网络种子 20261216、策略种子 80000 和 80001，在空历史各生成一次。每张在四种子各保持 4 期，共 32 期。不重采样、不修复。
- 核对 22 阶段及路由、资源合法性、断点状态和共用前缀、外生指纹、请求守恒、时延分量和历史面积。CPU 及有线按各资源累计非空秒数和至少两个任务并存秒数记录，按计分窗统计。时延按计分请求完整结清统计，四项依次是无线、第一段有线路径、后续有线路径、CPU，已包含共享减速。

合计 2464 个计分周期，164 个终点各至多一个结清周期。8 路，仿真墙钟 3900 秒，超时在周期边界停止，保留已写记录，不更换样本。先自然周，后同断点切换、交叉对照、未训练策略。原始结果位于 `runs/results/REBUILD25/paired-r1/`，禁止重复运行覆盖。复核与构建命令随交接记录提供。

## 构建与复核

[运行提交 8868945fe354eeacd8ba73c6056ed7a08705d841](https://github.com/makaka233/edge_full_joint/commit/8868945fe354eeacd8ba73c6056ed7a08705d841) 冻结了上述协议、引擎源码和运行入口。Windows x64，Zig 0.13.0，Python 3.11.7，NumPy 2.4.6，PyTorch 2.11.0+cpu。在主项目根目录执行，保持 Python 断言开启。旧版拒载检查需要原始 REBUILD14/paired-r1/200000-S5a.state 和同名 .demand 文件。工具链和历史存档均为本地依赖。

下列命令记录本轮构建与运行，脚本拒绝覆盖已有 paired-r1。完整运行不可在本轮预算内重复执行。

```powershell
New-Item -ItemType Directory -Path runs/results/REBUILD25 -ErrorAction Stop
$res = "runs/results/REBUILD25"
$zig = ".\runs\results\NATIVE_7200S_WINDOWS\toolchain\ziglang\zig.exe"
$env:ZIG_LOCAL_CACHE_DIR = "$PWD/$res/zig-local"
$env:ZIG_GLOBAL_CACHE_DIR = "$PWD/$res/zig-global"
& $zig c++ -std=c++17 -O2 -shared -DREBUILD25_ACCEPTANCE simulation/native/native_api.cpp -o "$res/audit.dll" 2> "$res/audit-build.log"
if ($LASTEXITCODE -ne 0) { Get-Content "$res/audit-build.log" -First 22; exit 1 }
& $zig c++ -std=c++17 -O2 -shared simulation/native/native_api.cpp -o "$res/engine.dll" 2> "$res/build.log"
if ($LASTEXITCODE -ne 0) { Get-Content "$res/build.log" -First 22; exit 1 }
Get-ChildItem $res -Filter *.dll
python -B -u tests/verify_rebuild25.py 2>&1 | Tee-Object -FilePath runs/results/REBUILD25/run.log
```

仅复核已有完整结果时，在保留本轮 DLL 和全部原始文件的条件下执行 `python -B tests/analyze_rebuild25.py`。离线脚本检查 DLL 与矩阵哈希、部署可行性、共同前缀、外生机会流、分量与总时延、资源时钟以及计分期数。相同种子和布局的原规则短窗，在结清之前必须与周轨迹前四期逐字段一致。输出写入 `paired-r1/analysis.json`。对照差值按相同布局、种子和另外两个开关配对，计算 100 × (1 − 原规则平均时延 / 对照平均时延)，再对所有配对等权汇总。各组合表内时延则按实际请求数合并。

本轮两种 DLL 均编译成功。首次编译产生 Zig 自带 libunwind 的 dllexport 属性警告。运行端仅使用验收构建，正式 DLL 用于目录和路径核对。两者断点格式隔离。
