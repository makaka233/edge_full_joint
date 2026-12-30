$ErrorActionPreference='Stop'
$base = Resolve-Path runs/results/REBUILD199
$env:ZIG_GLOBAL_CACHE_DIR="$base/zig_cache"
$env:ZIG_LOCAL_CACHE_DIR="$base/zig_local"
$env:TEMP=$base
$env:TMP=$base
$env:OMP_NUM_THREADS=1
$env:OPENBLAS_NUM_THREADS=1
$env:MKL_NUM_THREADS=1
# Reuse exactly the registered dispatcher code, not the newer exit dispatcher.
$cpp = git show d7d02844ce93b357518d1353d8c8ed10f26887c0:simulation/edge199.cpp
if ($LASTEXITCODE -ne 0){throw 'base unavailable'}
$cpp | Set-Content -Encoding utf8 "$base/port_replay.cpp"
& "$base/compiler/ziglang/zig.exe" c++ -O3 -std=c++17 -shared -Isimulation "$base/port_replay.cpp" -o "$base/precision199.dll"
if ($LASTEXITCODE -ne 0){throw 'replay build'}
& "$base/compiler/ziglang/zig.exe" c++ -O3 -std=c++17 tests/test_wire199.cpp -o "$base/test_precision199.exe"
if ($LASTEXITCODE -ne 0){throw 'test build'}
& "$base/test_precision199.exe" | Tee-Object -FilePath "$base/solver_test/precision199.txt"
if ($LASTEXITCODE -ne 0){throw 'precision failed'}
python -B -m training.deployment physical199 --label precision --seeds 1994102 --arms dynamic --dll precision199.dll --jobs 1
if ($LASTEXITCODE -ne 0){throw 'precision replay failed'}
