# REBUILD199 reproduction

Run from project root. Python, NumPy and SciPy generate inputs and choose non-learning placements. The experiment uses a standalone C++17 shared library. Build products stay under runs/results/REBUILD199. Windows commands in PowerShell

```powershell
python -B -m pip install --no-compile --target runs/results/REBUILD199/compiler ziglang==0.13.0
$base=Resolve-Path runs/results/REBUILD199; $env:ZIG_GLOBAL_CACHE_DIR="$base/zig_cache"; $env:ZIG_LOCAL_CACHE_DIR="$base/zig_local"; $env:TEMP=$base; $env:TMP=$base; & "$base/compiler/ziglang/zig.exe" c++ -O3 -std=c++17 -shared simulation/edge199.cpp -o "$base/edge199.dll"; if ($LASTEXITCODE -ne 0) {throw 'build failed'}
$env:OMP_NUM_THREADS=1; $env:OPENBLAS_NUM_THREADS=1; $env:MKL_NUM_THREADS=1;
& "$base/compiler/ziglang/zig.exe" c++ -O3 -std=c++17 tests/test_wire199.cpp -o "$base/test_wire199.exe"
& "$base/test_wire199.exe"
python -B -m pytest -q tests/test_physical199.py -p no:cacheprovider
python -B -m simulation.supply199
python -B -m training.deployment physical199 --label main --seeds 1994101 1994102 1994103 1994104 1994105 1994106 1994107 1994108 --jobs 12
python -B -m simulation.compare199 --label main
```

Use a fresh label per run. Each seed and arm has its own independent event process state and writes one progress file, a final json and an NPZ containing the complete sequence of placements and cumulative accounts. Keys and column definitions appear in training/physical199.py. RAM, installed sizes in GiB, traffic in MiB, work in core seconds, time in seconds. Traffic counts every link and NIC actually used, including deployment transfers. Profile and source hashes must match before pooling. No training commands.

Calibration checks used 199070 through 199096 for baseline capacity logic and 1993001 through 1993003 for event throughput. smokeA,B,C preceded corrections to event grouping and reporting. Never use those in the main comparison. smokeD and the pytest regression check the local solver clocks. The strong placement scores are heuristics evaluated outside the simulation, without help from the future arrival tape. The simulator accepts every complete legal binary target, with transient old-stage references protected.

## 正式版复核

上面的 edge199.dll 和 main 对应 d4ece3d95debf2881258ad5b02f8509777d6f803 的首轮反例，不用于正式结论。下面按正式源 d7d02844ce93b357518d1353d8c8ed10f26887c0 和同目录分析工具重放。需使用新的本地结果目录，保留既有证据。命令从项目根运行。第一行仅在未安装本地编译器时需要。复现时使用归档的原版仿真与策略源和随交接提交的只读分析工具，新的构建、Git 提交和硬件可能改变二进制摘要，禁止把不同运行混合。

```powershell
python -B -m pip install --no-compile --target runs/results/REBUILD199/compiler ziglang==0.13.0
$base=Resolve-Path runs/results/REBUILD199; $env:ZIG_GLOBAL_CACHE_DIR="$base/zig_cache"; $env:ZIG_LOCAL_CACHE_DIR="$base/zig_local"; $env:TEMP=$base; $env:TMP=$base; & "$base/compiler/ziglang/zig.exe" c++ -O3 -std=c++17 -shared simulation/edge199.cpp -o "$base/physical199.dll"; if ($LASTEXITCODE -ne 0) {throw 'build failed'}
$env:OMP_NUM_THREADS=1; $env:OPENBLAS_NUM_THREADS=1; $env:MKL_NUM_THREADS=1;
& "$base/compiler/ziglang/zig.exe" c++ -O3 -std=c++17 tests/test_wire199.cpp -o "$base/test_wire199.exe"
& "$base/test_wire199.exe"
python -B -m pytest -q tests/test_physical199.py -p no:cacheprovider
python -B -m simulation.supply199
python -B -m simulation.packing199
python -B -m simulation.cold199
python -B -m training.deployment physical199 --label port --seeds 1994101 1994102 1994103 1994104 1994105 1994106 1994107 1994108 --jobs 12
python -B -m simulation.compare199 --label port
python -B -m simulation.floor199 --label port
python -B -m simulation.decision199
python -B -m simulation.factor199 --jobs 2
python -B -m simulation.factor199 --report
```

重复核算冷启动时带 --reuse-check。四组归因可与主表并行执行，但必须在主表完成后再用 --report 核对首日主表部署与上传摘要。待全部证据写完后才读取汇总。主运行期间 .progress 的 progress、open、arrivals、area_ms、peak 与 wall_s 在当前时刻计算。done、elapsed_D_s、elapsed_events_s 只在完整决策间隔处刷新。最终计数以 JSON 和 NPZ 为准。

原版反例的重现仅需首个系统、第一天的外源以及一次固定 joint 选择。在同一工作树分别构建本轮日期的旧版与新版动态库后，分别使用下列两个文件作为 dll 参数。31500 时刻为冲突检查点，不是截短主评估的规则。

```python
from training.physical199 import Engine, ROOT, make, choose, observation
w = make(1994101, 1)
x = choose("joint", observation(w))
for dll in ["edge199.dll", "physical199.dll"]:
    h = Engine(w, 1994101*29+17, ROOT/dll)
    try:
        for t in range(60,31501,60):
            r = h.run(x,t,warm=t==60)
            if t in (30900,31440,31500):
                print(dll,t,r['meta'][1],r['meta'][6:8],max(r['traffic']-r['sent']))
    finally:
        h.close()
```
