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
