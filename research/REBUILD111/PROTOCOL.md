# REBUILD111 · 配额调整与复核

[上版环境](../REBUILD110/AI_RESEARCH_REVIEW.md) · [原生配额](../../simulation/native/resource_profile.hpp) · [核查程序](../../tests/verify_rebuild111.py)

目标为任一空节点能容纳至少一项完整业务。保留上版 22 行需求、总资源、原有完整业务可放位置、节点配额随机分派和轨迹内固定的规则。这里的位置比较使用相同种子和相同的节点打乱顺序。允许不同阶段分散部署。不要求决策强制放置完整业务。

## 主入口核验

使用项目根目录、Windows x64、已安装的 Python 环境，保留断言。随分支提供新旧引擎。运行以下命令，复算时使用独立记录名。

```powershell
New-Item -ItemType Directory -Force runs/results/REBUILD111 | Out-Null
python -B -m training.deployment rebuild111 | Set-Content -Encoding ascii runs/results/REBUILD111/recheck.json
if ($LASTEXITCODE -ne 0) { throw 'verification failed' }
python -B -m training.deployment rebuild110 | Set-Content -Encoding ascii runs/results/REBUILD111/recheck-old.json
if ($LASTEXITCODE -ne 0) { throw 'legacy verification failed' }
```

1. 复用种子 90000001、168 期初始化。零次推进，无模型推理和训练。新旧版逐项核对 CPU、阶段、链路、路由、其他首帧输入，单独核对运行时配额。仿真配额读取 `Environment.resources()`，不采用 `read_catalog()` 的历史静态节点值。
2. 比较每个节点能单独容纳的完整业务，检查原先能放的仍可放。对 32 个节点逐一留空，让其他节点先覆盖 22 行，再额外尝试在该空节点放一套业务。调用实际部署校验，与配额逐行求和对比。独立测试超内存、超存储、缺行、非二值、合法组合和零时刻断点隔离。校验前后核对观察、资源、时间和统计。
3. `sets` 是单节点可以同时放置的不同阶段子集数，含空集。以空集起步，按行遍历 22 个阶段。将已有每种占用量的计数同时保留并加到选中该行后的新占用量，超限不计。只比较单节点可选组合，不把它解释成全网矩阵数或时延。
4. REBUILD110 复核命令固定到原引擎。早期结果仍按原版解读。复算输出的 `source_commit` 随检出提交变化，版本比较应保留引擎散列并核对其余字段。

## 从源码复建

本轮使用 Zig 0.13.0。下列为首次构建命令，如已有构建目录则将 `$res` 改为本轮下独立空目录。新标志 `-DREBUILD111` 与 `-DREBUILD110` 同用。

```powershell
$res="runs/results/REBUILD111"
$zig=".\runs\results\NATIVE_7200S_WINDOWS\toolchain\ziglang\zig.exe"
$env:ZIG_LOCAL_CACHE_DIR="$PWD/$res/zig-local"
$env:ZIG_GLOBAL_CACHE_DIR="$PWD/$res/zig-global"
$flags=@("-std=c++17","-O2","-DREBUILD25_ACCEPTANCE","-DREBUILD29_ACCEPTANCE","-DREBUILD30_ACCEPTANCE","-DREBUILD47_CAPACITY","-DREBUILD51_OPEN","-DREBUILD58","-DREBUILD60","-DREBUILD61","-DREBUILD110","-DREBUILD111")
New-Item -ItemType Directory -Path $res -ErrorAction Stop | Out-Null
& $zig version
& $zig c++ @flags -shared simulation/native/native_api.cpp -o "$res/engine.dll" 2> "$res/build.log"
if($LASTEXITCODE -ne 0){Get-Content "$res/build.log" -Tail 24;exit 1}
Get-FileHash "$res/engine.dll" | Format-List Hash
```

首次发布把生成的 `engine.dll` 复制到 `tests/fixtures/rebuild111/engine.dll`。独立复建可用 `load_library(path)` 加载指定版本，保留发布文件。默认 `load_library()` 要求当前配额版本标志。旧断点不可用于新版引擎。
