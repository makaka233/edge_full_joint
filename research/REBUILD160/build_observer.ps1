param(
    [string]$Compiler = "runs/results/NATIVE_7200S_WINDOWS/toolchain/ziglang/zig.exe",
    [string]$Python = "python"
)
$ErrorActionPreference = 'Stop'
$project = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../..'))
if ((Get-Location).Path -ne $project) { throw 'Run this script from the existing project root.' }
$out = Join-Path $project 'runs/results/REBUILD160/observer'
New-Item -ItemType Directory -Force -Path $out | Out-Null
$tool = [IO.Path]::GetFullPath((Join-Path $project $Compiler))
if (-not (Test-Path -LiteralPath $tool)) { throw "Compiler is missing: $tool" }
$version = (& $tool version).Trim()
if ($version -ne '0.13.0') { throw "Expected Zig 0.13.0, found $version" }
$official = Join-Path $project 'tests/fixtures/edge/engine.dll'
$oldObserver = Join-Path $project 'tests/fixtures/edge/observer.dll'
$expected = 'DF31AB2CCF30741A4758A125CF51E96F34AF745C1654AA848EFD7647B154AA72'
$before = (Get-FileHash -LiteralPath $official -Algorithm SHA256).Hash
$oldObserverHash = (Get-FileHash -LiteralPath $oldObserver -Algorithm SHA256).Hash
if ($before -ne $expected) { throw 'Official engine does not match the registered physical baseline.' }
$flags = @('-std=c++17','-O2','-DREBUILD25_ACCEPTANCE','-DREBUILD29_ACCEPTANCE','-DREBUILD30_ACCEPTANCE',
    '-DREBUILD47_CAPACITY','-DREBUILD51_OPEN','-DREBUILD58','-DREBUILD60','-DREBUILD61',
    '-DREBUILD110','-DREBUILD111','-DREBUILD120_EXCEPTION','-DREBUILD121_AUDIT','-DREBUILD121_EXACT',
    '-DREBUILD129_LOAD','-DREBUILD130_TAIL','-DREBUILD95_AUDIT','-DREBUILD138_AUDIT',
    '-DREBUILD160_LATENCY_AUDIT')
$savedEnvironment = @{}
foreach ($name in @('ZIG_LOCAL_CACHE_DIR','ZIG_GLOBAL_CACHE_DIR','TEMP','TMP')) {
    $savedEnvironment[$name] = [Environment]::GetEnvironmentVariable($name, 'Process')
}
try {
    $env:ZIG_LOCAL_CACHE_DIR = Join-Path $out 'zig-local'
    $env:ZIG_GLOBAL_CACHE_DIR = Join-Path $out 'zig-global'
    $env:TEMP = Join-Path $out 'temp'
    $env:TMP = $env:TEMP
    New-Item -ItemType Directory -Force -Path $env:TEMP | Out-Null
    $binary = Join-Path $out 'observer160.dll'
    & $tool c++ @flags -shared simulation/native/native_api.cpp -o $binary 2> (Join-Path $out 'build.log')
    if ($LASTEXITCODE -ne 0) { throw "Observer compilation failed; see $out/build.log" }
    $source = [ordered]@{}
    foreach ($file in (Get-ChildItem -LiteralPath (Join-Path $project 'simulation/native') -File)) {
        $source[$file.Name] = (Get-FileHash -LiteralPath $file.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
    }
    $manifest = [ordered]@{
        role = 'Evaluation-only passive latency histogram; not the training engine'
        git_sha = (& git rev-parse HEAD).Trim()
        compiler_version = $version
        compiler_sha256 = (Get-FileHash -LiteralPath $tool -Algorithm SHA256).Hash.ToLowerInvariant()
        flags = $flags
        source = $source
        official_engine_sha256 = $before.ToLowerInvariant()
        previous_observer_sha256 = $oldObserverHash.ToLowerInvariant()
        observer_sha256 = (Get-FileHash -LiteralPath $binary -Algorithm SHA256).Hash.ToLowerInvariant()
        simulation_step_calls = 0
        snapshot_restores = 0
    }
    $utf8 = New-Object System.Text.UTF8Encoding($false)
    [IO.File]::WriteAllText((Join-Path $out 'build.json'), ($manifest | ConvertTo-Json -Depth 8), $utf8)
    & $Python -B research/REBUILD160/latency_observer.py --dll $binary --verify-no-step --output (Join-Path $out 'no-step.json')
    if ($LASTEXITCODE -ne 0) { throw 'Observer no-step verification failed.' }
} finally {
    foreach ($name in $savedEnvironment.Keys) {
        [Environment]::SetEnvironmentVariable($name, $savedEnvironment[$name], 'Process')
    }
    if ((Get-FileHash -LiteralPath $official -Algorithm SHA256).Hash -ne $before -or
        (Get-FileHash -LiteralPath $oldObserver -Algorithm SHA256).Hash -ne $oldObserverHash) {
        throw 'A protected existing DLL changed.'
    }
}
