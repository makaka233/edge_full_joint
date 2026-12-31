# REBUILD201 复现

使用当前源码工作区和项目根目录。正式生成和仿真按 31f7b90355458fab62dca54a51584942c9457e4d，审计脚本见 8891f473c9e3914e08ac27e9de1c171f16a1ce38。使用 Python、NumPy、SciPy、pytest 和 Zig 0.13.0。事件引擎编译选项相同才能使用变长调用约定。原运行使用的 Zig 位置见下。也可用相同版本的本地 Zig，缓存设到本轮的输出目录。整数种子对应在线生成规则，实验不读历史动作、模型或请求账本。

以下命令用于空白结果目录。保留已有数据，重复实验用独立目录后缀，切勿覆盖既有运行。旧版二进制仅用于逐位回归，需要时按 [前一版构建说明](../REBUILD200/REPRODUCE.md) 编译 physical200.dll。新系统主面板不加载旧版二进制。

```powershell
$base=(New-Item -ItemType Directory -Force runs/results/REBUILD201).FullName
$cc=Resolve-Path runs/results/REBUILD199/compiler/ziglang/zig.exe
$env:ZIG_GLOBAL_CACHE_DIR="$base/zig_cache"
$env:ZIG_LOCAL_CACHE_DIR="$base/zig_local"
$env:TEMP=$base
$env:TMP=$base
& $cc c++ -O3 -std=c++17 -DREBUILD200 -DREBUILD201 -shared simulation/edge199.cpp -o "$base/physical201.dll"
if($LASTEXITCODE -ne 0){throw "compile failure"}
Get-FileHash "$base/physical201.dll"
$env:OMP_NUM_THREADS=1
$env:OPENBLAS_NUM_THREADS=1
$env:MKL_NUM_THREADS=1
python -B -m pytest tests/test_physical201.py tests/test_physical200.py tests/test_social200.py -q -p no:cacheprovider --tb=short
$seeds=2014101..2014108
python -B -m training.deployment physical201 --profiles diversity eight --hours 4 --seeds @seeds --arms packed shared --jobs 4
python -B -m simulation.compare201
```

如已在本地有正式结果，请直接执行最后一条命令重新审计。要另起带后缀的复测，在 physical201 加入 --suffix _rep，再逐个标签运行以下两条命令。跨目录配对脚本默认只处理正式面板。新复测不会混入正式面板。

```powershell
python -B -m simulation.audit201 --label diversity_rep --seeds @seeds --arms packed shared
python -B -m simulation.audit201 --label eight_rep --seeds @seeds --arms packed shared
```

JSON 为每个系统每种方法的版本、随机流摘要、目录及汇总，NPZ 保留实际部署、原始访问、分业务及各资源账本。progress 不能用于评价性能。对照内须同目录、同请求序列、同到达顺序摘要及上传计量。目录之间另验各源总到达次数、各帧总强度、硬件和共同业务定义。两种业务集合间单请求业务身份会不同，不能声称逐请求业务或上行字节相同。各组时延为全请求加权，置信区间按配对系统重采样两万次。
