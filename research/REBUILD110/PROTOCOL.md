# REBUILD110 · 构建与复核

[批准的需求调整依据](../REBUILD109/AI_RESEARCH_REVIEW.md) · [目录](../../simulation/native/scenario.hpp) · [主入口](../../training/deployment.py) · [核查](../../tests/verify_rebuild110.py)

本版只减小 S1、S4、S8 参考库，保留七组配额。沿用 REBUILD61 建立的 Windows x64、Zig 0.13.0 编译环境，增加 `-DREBUILD110`。新版本使用 `tests/fixtures/rebuild110/engine.dll`，旧版文件与旧轮次显式加载路径不变。默认 `training.environment.load_library()` 加载新版。不要以 `read_catalog()` 中的原始静态节点内存与磁盘代替 `Environment.resources()` 的实际值。

## 直接核对随分支提供的引擎

在原项目根目录使用现有 Python 环境，启用断言。下列命令只在时刻零校验部署与存档，不推进时钟。复算时使用新的记录名。

```powershell
New-Item -ItemType Directory -Force runs/results/REBUILD110 | Out-Null
python -B -m training.deployment rebuild110 | Set-Content -Encoding ascii runs/results/REBUILD110/recheck.json
if ($LASTEXITCODE -ne 0) { throw 'verification failed' }
```

新旧引擎用同一已用种子 90000001 和 168 期初始化。比较所有阶段字段、节点、链路、路由和首帧。每次预留一个空节点，将各阶段各一份分放在其余节点，先通过原生校验，再将待检业务的所有阶段各加一份到空节点。按当前配额直接求和，核对 32 × 8 次引擎判断。检查缺失阶段、非二值输入、同版断点恢复和跨版拒绝。临时零时刻断点只在本轮结果目录生成，测试结束后释放。

## 从源码复建

以下为本轮首次构建命令，使用空的本轮构建目录。已有原始构建时，将 `$res` 改成 `runs/results/REBUILD110/rebuild` 等未使用子目录即可。只需核对发布版时无需重编译。

```powershell
$res="runs/results/REBUILD110"
$zig=".\runs\results\NATIVE_7200S_WINDOWS\toolchain\ziglang\zig.exe"
$env:ZIG_LOCAL_CACHE_DIR="$PWD/$res/zig-local"
$env:ZIG_GLOBAL_CACHE_DIR="$PWD/$res/zig-global"
$flags=@("-std=c++17","-O2","-DREBUILD25_ACCEPTANCE","-DREBUILD29_ACCEPTANCE","-DREBUILD30_ACCEPTANCE","-DREBUILD47_CAPACITY","-DREBUILD51_OPEN","-DREBUILD58","-DREBUILD60","-DREBUILD61","-DREBUILD110")
New-Item -ItemType Directory -Path $res -ErrorAction Stop | Out-Null
& $zig version
& $zig c++ @flags -shared simulation/native/native_api.cpp -o "$res/engine.dll" 2> "$res/build.log"
if($LASTEXITCODE -ne 0){Get-Content "$res/build.log" -Tail 24;exit 1}
Get-FileHash "$res/engine.dll" | Format-List Hash
```

首次发布时将生成的 `engine.dll` 复制为 `tests/fixtures/rebuild110/engine.dll`。复建可用 `load_library(path)` 明确指定新文件，保留发布版。不同工具链或构建时间可能使文件散列不同。没有 `-DREBUILD110` 的旧构建继续使用原始 22 行需求。
