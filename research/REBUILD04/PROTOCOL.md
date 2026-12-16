# REBUILD04 复现与验收

采集提交 `7cf6c084a6a76e2023452768230e8b1f2ade80e3`。复现请使用修复后的 `1ddd92eff656e71d73b241fd13fba61ad4dab55b` 或包含它的本轮文档提交，分支 `rebuild/REBUILD04`。命令均在现有项目根目录执行。使用原生 REBUILD03 环境，新增的 DLL 函数只读取场景。首批不需要生成外部初始布局。

## 1. 构建与单元测试

本轮工具为 Windows、Zig 0.13.0、Python 3.11.7、NumPy 2.4.6、PyTorch 2.11.0+cpu。用同一环境运行，保持模型在 CPU 单线程上计算。已有存档时不要替换其 DLL，恢复程序校验 DLL 的 SHA-256。

```powershell
$res='runs/results/REBUILD04'
New-Item -ItemType Directory -Path $res -Force | Out-Null
$env:ZIG_LOCAL_CACHE_DIR="$PWD/$res/zig-local"
$env:ZIG_GLOBAL_CACHE_DIR="$PWD/$res/zig-global"
& ".\runs\results\NATIVE_7200S_WINDOWS\toolchain\ziglang\zig.exe" c++ -std=c++17 -O2 -shared simulation/native/native_api.cpp -o "$res/engine.dll"
if ($LASTEXITCODE -ne 0) { throw "DLL build failed" }
python -B -m unittest discover -s tests -p "test_rebuild04.py" -v
```

测试覆盖双容量和全局覆盖的穷举对照、历史方向与有效性、极端评分、确定性输出、网络形状、自由位与强制位的得分、价值截断、段末面积对账和优势符号。测试不推进真实部署周期。

## 2. 运行边界

配置见 [deployment.json](../../configs/deployment.json)。本轮用模型初始化种子 20261216，外生种子 41 和 42，策略随机流 1041 和 1042。首装前没有需求数据。旧布局与历史缺失用 NaN 标识，编码时提供有效性标记。静态字段按目录列最大值缩放，速率及工作秒数取 log1p。输入网络前将 DLL 中最近段在前的历史改为最旧到最新、右对齐。联合评分一次产生，逐位选择只利用可补全性、分数和本轨迹的随机流。

在尚无该批结果的工作区，以下命令只执行一次。已有 `seed41-42-r1` 时拒绝覆盖。新运行和额外预算需另行批准。本轮没有自动迭代至完整计分窗的入口。

```powershell
python -B -u -m training.deployment | Tee-Object -FilePath runs/results/REBUILD04/acceptance-seed41-42-r1.log
```

两个独立 DLL 句柄在两个工作线程各推进一个完整周期，等二者都返回后保存边界。固定模型贯穿全部 12 对常规周期。累计面积为报告中的 delay + age，周期成本用面积增量除以 2344320。检查每个边界的到达量守恒和引擎实际布局。重算实际顺序的条件对数概率和旧价值，核对一致后才更新。到第 12 步仍未结清，每条轨迹使用自己的旧网络末端价值，无折扣。按 24 个动作求平均损失，用 Adam 更新一次后停止。不使用末窗之外的目标、尾段假终止或积压罚分。

## 3. 恢复及离线核对

```powershell
python -B -m training.deployment --verify
python -B -m tests.verify_rebuild04
```

第一条命令恢复本地可信检查点，核对两个环境的边界观测及报告。原引擎重建外生历史，不重走已执行的队列。第二条命令只在完成更新后运行，使用初始模型和保存的观测，重放全部采样，核对阶段矩阵、随机顺序、自由位置、条件得分、两条轨迹的末端价值及各组参数变化。两条命令均不新增环境步骤或参数更新。

仅在首批中断且存在有效检查点时用 `python -B -m training.deployment --resume` 完成同一批。该入口只加载本轮可信的本地 PyTorch 文件。已更新时恢复后立即返回。原生环境只在双轨迹共同到达的决策边界持久化。中断时若有未完成的周期，从上个共同边界恢复，不能把半个周期记为一个样本。

## 4. 产物与限制

[本地结果目录](../../runs/results/REBUILD04/seed41-42-r1/) 中，`manifest.json` 保存源码和运行环境信息，`initial.pt` 保存初始模型，`results.json` 保存逐步统计及更新结果，`checkpoint.pt` 保存模型、Adam、随机流、观测、实际决策、边界报告及原生文件名。两个种子各自的 `.state` 和 `.state.demand` 成对使用，不能单独复制。控制文件指向最近一次共同保存的物理边界。运行目录不纳入 Git。

`network_s` 包括观察与编码，`policy_s` 包括生成矩阵及计算条件对数概率，`simulation_s` 为单个 DLL 步进耗时，`update_s` 包括重算、反向和一次参数更新。两条仿真并发，累计 DLL 时间不能直接作为墙钟时间。`invocation_s` 只计本次进程启动至参数更新完成，未计最终写出和离线验证。本轮发生过恢复，报告的该值和峰值工作集仅属于恢复更新进程。原采集时长按留存的初始清单和第 12 步检查点的文件修改时间差估算。

## 5. 本批版本交接

第 12 对周期已保存后，原版段末对账将 `Report.area` 属性误作函数调用。原进程在优化器更新前退出。原检查点已成功恢复，确认有 12 + 12 个动作且 Adam 状态为空。修复只改变对账调用和测试。核验运行模块差异和 DLL 哈希后，将原始清单与断点保留在 `collected-7cf6c084/`，另写 `provenance.json`，工作副本的源版本标识指向修复提交。未更改轨迹、网络、随机流、引擎状态或训练配置。恢复时采集循环已结束，仅执行对账及一次参数更新。复现使用修复版直接运行，不需要迁移版本。完整运行结果与两个版本的关系见[交接](AI_RESEARCH_REVIEW.md)。

## 6. 等价加速验收

引擎与回放入口提交 `a8d5fa5cf71233aa83f9984a771cf88b649fbfea`，使用同一分支最新的补充测试。该版本保留原边界格式。历史结果所用 DLL 留在原路径，训练配置和入口不变。第 1 节为原版复现，勿用新源码覆盖原 DLL。本节将输出放入独立目录，已有验收目录不复用。

```powershell
$res='runs/results/REBUILD04'
$out="$res/acceleration-r1"
if (Test-Path -LiteralPath $out) { throw "Use a new results directory" }
New-Item -ItemType Directory -Path $out | Out-Null
$env:ZIG_LOCAL_CACHE_DIR="$PWD/$res/zig-local"
$env:ZIG_GLOBAL_CACHE_DIR="$PWD/$res/zig-global"
$zig=".\runs\results\NATIVE_7200S_WINDOWS\toolchain\ziglang\zig.exe"
& $zig c++ -std=c++17 -O2 -shared simulation/native/native_api.cpp -o "$out/engine.dll"
if ($LASTEXITCODE -ne 0) { throw "DLL build failed" }
& $zig c++ -std=c++17 -O2 tests/rebuild04_cpu.cpp -o "$out/cpu-tie.exe"
if ($LASTEXITCODE -ne 0) { throw "Test build failed" }
& "$out/cpu-tie.exe"
if ($LASTEXITCODE -ne 0) { throw "CPU check failed" }
python -B -c "import sys,unittest,pathlib,tests.test_rebuild04 as t; t.DLL=pathlib.Path(sys.argv[1]); unittest.main(module=t,argv=['unittest','-v'])" "$out/engine.dll"
if ($LASTEXITCODE -ne 0) { throw "Unit test failed" }
```

已完成下列两组回放，不属于日常单元测试。需要原始可信检查点及配套文件。每次在原始前一边界重新创建环境，使用保存的布局执行一次，不读取其他回放的输出作为输入。正常组只有 41 第 1 期。积压组使用两个工作线程独立处理 42 第 4、3 期及 41 第 10、11 期。每组保存清单、物理状态、需求元数据和逐期 JSON。当前批准的回放额度已经用完。

```powershell
python -B -m tests.replay_rebuild04 "$out" normal
if ($LASTEXITCODE -ne 0) { throw "Normal replay failed" }
python -B -m tests.replay_rebuild04 "$out" backlog
if ($LASTEXITCODE -ne 0) { throw "Backlog replay failed" }
```

以历史逐步记录中的 `simulation_s` 作原耗时，回放仅计 `Environment.step` 调用。新 DLL SHA-256 为 `60d5c850dcb85b1993db7774468d604539fb354937290fc06427244c0f48ef08`。比较全部报告字段、观测字节与有效槽数、物理状态及需求文件摘要。估算同步耗时时，按种子和周期替换五个实测值，其他步保持历史值，逐期取两条轨迹较大者再求和。详见[验收与边界](AI_RESEARCH_REVIEW.md#固定调度和-cpu-等价加速验收)。
