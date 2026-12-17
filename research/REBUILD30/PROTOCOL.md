# REBUILD30　随机资源与连续重部署全系统验收协议

## 边界和版本

正式环境维持原版，验收 DLL 同时定义 REBUILD25_ACCEPTANCE、REBUILD29_ACCEPTANCE 和 REBUILD30_ACCEPTANCE。沿用 [REBUILD29 外生需求](../REBUILD29/PROTOCOL.md)、固定 S、现有 CPU 和有线分配公式、无线均分与单并发规则。8 条自然轨迹沿用种子 31000000 起、步长 16。每条从零时刻连续运行 14 天，包含 168 个两小时计分期，第七天不重置。最后一个布局和资源配置延续至结清，背景请求照常产生，不再新增计分请求。无训练、调参、补选、单节点或单业务干预。

## 联合资源模型

- 每个 Episode 对配额组合均匀洗牌，保持各自 RAM/SSD 配对。GiB 数值与份数为 20/128 ×3、24/128 ×6、28/128 ×3、16/320 ×4、16/384 ×8、16/448 ×4、32/384 ×4。总量 672、9216。基础算力和路由位置不洗牌。
- 初始及各自刷新时，节点 CPU 倍率独立取 U(0.85,1.15)，每项业务的 α、β 独立取 U(0.85,1.15)、U(0.90,1.10)。之后 167 个期首，节点各以 1/24 概率刷新，业务各以 1/36 概率更新一对倍率。使用与需求分离的随机流，按环境种子和边界索引生成，不依赖布局。数值为仿真假设。
- 22 个阶段工作量使用基准乘 αβ，14 处阶段间有效载荷乘 α，进入 V 前的 64 B 固定字段不变。入口和无线保持基准。请求持有到达版本，后续调度、传输、CPU 和在途工作量均使用该版本。先按旧速率结算至边界并完成同刻事件，再刷新。新的 Finish-PF 参考值为当期 22 个工作量的最小值。容量或参考值改变时重分配相应 CPU 队列，未完成量延续。当前资源可通过独立只读接口获取。
- 外生轨迹、资源版本、容量、覆盖、指纹、时延分解、队列、吞吐、计时、资源守恒和跨期恢复均需复核。每条 R0 轨迹在第 12 期保存并由新实例恢复，比较报告、观测与资源快照后继续，不额外推进重复周期。

## 固定及动态验收对照

1. 使用本地 REBUILD29 的 R0 至 R5 作为六种全网模板，保留副本数和共置结构。原内存型列按所需 RAM 升序对应新内存型配额的 RAM 升序。原存储型按 SSD 同理，均衡型按所需 RAM 同理。平局按物理编号。只映射完整列，按当期容量校验，不搜索性能。运行前锁定 48 份文件摘要。
2. 先实际连续运行全部 48 条固定轨迹。对第 t 期、固定布局 k，记录累计在途面积增量 A[k,t]（已完成时延和未完年龄之和的增量）、计分接纳数增量 N[k,t]。最后一段计入自然结清。以 ΣA/ΣN 为诊断计划的预测均值。初始布局均可自由选，单次组允许零或一次改变，枚举 167 处切点和所有前后布局，包括保持。多次组每期可选任一布局，以分式规划求固定分段表上的最小比值，给定比值 z 时逐期最小化 A−zN，再更新 z 至 1e−12 精度。平局以模板编号及遍历顺序决定。
3. 两组均使用未来固定记录，只作事后环境诊断，不能解释为智能体策略、在线预测或真实动态最优界。两组的初始布局可以不同。全部计划写入 plans.json 后再从零时刻真实连续运行 16 条切换轨迹。不得拼接断点、重算计划或选优替换实测结果。逐环境分别与本环境最强固定比较，跨环境按累计时延与总计分请求数合并，同时报告吞吐、各分量、切换次数、预测与实测偏差和负收益。
4. 核算固定布局在全期和 6 小时窗口中的最优及 5% 内覆盖，比较连续相邻窗口共同优质集合、换优频率和持续性。观察自然资源变动与负荷，不预设每次刷新必须重部署，不以单次或多次必胜作为工程正确性的条件。
5. 最多 8 路、10752 个计分期、64 个自然尾段。墙钟预算 7200 秒，计时从并行仿真开始，单个原生调用可以跨限，到边界保留已完成记录，无补跑。原始文件只放 runs/results/REBUILD30/。版本与摘要见 paired-r1/manifest.json。

## 从项目根目录复现

需保留既有 REBUILD14 旧档、REBUILD25 正式 DLL、REBUILD29 布局与断点等本地验收输入和项目已有 Zig 工具链。以下命令仅用于全新结果目录，禁止覆盖原记录。

```powershell
New-Item -ItemType Directory -Path runs/results/REBUILD30 -ErrorAction Stop
$res = "runs/results/REBUILD30"
$zig = ".\runs\results\NATIVE_7200S_WINDOWS\toolchain\ziglang\zig.exe"
$env:ZIG_LOCAL_CACHE_DIR = "$PWD/$res/zig-local"
$env:ZIG_GLOBAL_CACHE_DIR = "$PWD/$res/zig-global"
& $zig c++ -std=c++17 -O2 -shared -DREBUILD25_ACCEPTANCE -DREBUILD29_ACCEPTANCE -DREBUILD30_ACCEPTANCE simulation/native/native_api.cpp -o "$res/audit.dll" 2> "$res/build-audit.log"
if ($LASTEXITCODE -ne 0) { Get-Content "$res/build-audit.log" -First 24; exit 1 }
& $zig c++ -std=c++17 -O2 -shared simulation/native/native_api.cpp -o "$res/engine.dll" 2> "$res/build.log"
if ($LASTEXITCODE -ne 0) { Get-Content "$res/build.log" -First 24; exit 1 }
Get-ChildItem $res -Filter *.dll
python -B -u tests/verify_rebuild30.py 2>&1 | Tee-Object -FilePath runs/results/REBUILD30/run.log
python -B tests/analyze_rebuild30.py
```
