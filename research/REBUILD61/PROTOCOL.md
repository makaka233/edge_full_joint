# REBUILD61　构建与配置复核

使用项目根目录和 REBUILD60 的 Zig 工具链，新增编译标志 `-DREBUILD61`。下列命令供空结果目录复现。原 REBUILD60 DLL 和验收记录留在原目录。

```powershell
$res="runs/results/REBUILD61"
$zig=".\runs\results\NATIVE_7200S_WINDOWS\toolchain\ziglang\zig.exe"
$env:ZIG_LOCAL_CACHE_DIR="$PWD/$res/zig-local"
$env:ZIG_GLOBAL_CACHE_DIR="$PWD/$res/zig-global"
$flags=@("-std=c++17","-O2","-DREBUILD25_ACCEPTANCE","-DREBUILD29_ACCEPTANCE","-DREBUILD30_ACCEPTANCE","-DREBUILD47_CAPACITY","-DREBUILD51_OPEN","-DREBUILD58","-DREBUILD60","-DREBUILD61")
New-Item -ItemType Directory -Path $res -ErrorAction Stop | Out-Null
& $zig c++ @flags -shared simulation/native/native_api.cpp -o "$res/engine.dll" 2> "$res/build.log"
if($LASTEXITCODE -ne 0){Get-Content "$res/build.log" -Tail 24;exit 1}
Get-FileHash "$res/engine.dll" | Format-List Hash
```

编译时 [scenario.hpp](../../simulation/native/scenario.hpp) 在推导 PATH_TIME 前将有线容量乘 0.80。[native_exact.cpp](../../simulation/native/native_exact.cpp) 区分新索引版 REBUILD61GPS 和新逐项版 REBUILD61DIRECT 的断点标识。实际只构建索引版，无须推进环境。使用 training.environment 读取新旧 DLL 的目录与路由，另用 fast_paths 核对原生路径时间。新 DLL SHA256 为 `6e36c06b4cfe6f3526ca449078aacb1c033e13acba779da86e2db7129d10fe3f`。

以旧清单记录的 DLL 为基准，检查节点、阶段、链路端点和路由逐项不变，每条链路新值等于旧值的 0.8 倍。对两版各自按路由求各跳带宽倒数之和，并核对新旧路径时间比例，容许相对误差 1e-13，绝对容差为零。实测新表相对旧表乘 1.25 的最大绝对差为 4.34 × 10⁻¹⁹ 秒/Mbit。
