$ErrorActionPreference='Stop'
$base=Resolve-Path runs/results/REBUILD199
$env:ZIG_GLOBAL_CACHE_DIR="$base/zig_cache"
$env:ZIG_LOCAL_CACHE_DIR="$base/zig_local"
$env:TEMP=$base
$env:TMP=$base
$items=@{
    'd4ece3d95debf2881258ad5b02f8509777d6f803'='edge199'
    'd7d02844ce93b357518d1353d8c8ed10f26887c0'='physical199'
    '35af04daf72a88040c9eab30ab60cdb3abe71ee2'='exit199'
}
foreach($entry in $items.GetEnumerator()){
    $name=$entry.Value
    if(Test-Path -LiteralPath "$base/$name.dll"){throw "Already built: $name"}
    $build=New-Item -ItemType Directory -Path "$base/build_$name"
    foreach($file in @('edge199.cpp','wire199.hpp')){
        $lines=git show "$($entry.Key):simulation/$file"
        if($LASTEXITCODE -ne 0){throw 'No frozen source'}
        $lines | Set-Content -Encoding utf8 "$build/$file"
    }
    & "$base/compiler/ziglang/zig.exe" c++ -O3 -std=c++17 -shared "$build/edge199.cpp" -o "$base/$name.dll"
    if($LASTEXITCODE -ne 0){throw 'Physics build failed'}
    Get-FileHash -LiteralPath "$base/$name.dll"
}
& "$base/compiler/ziglang/zig.exe" c++ -O3 -std=c++17 tests/test_wire199.cpp -o "$base/test_wire199.exe"
if($LASTEXITCODE -ne 0){throw 'Regression build failed'}
& "$base/test_wire199.exe"
if($LASTEXITCODE -ne 0){throw 'Regression failed'}
foreach($unit in @('edge199','tape199')){
    $name=if($unit -eq 'edge199'){'route199'}else{'tape199'}
    if(Test-Path -LiteralPath "$base/$name.dll"){throw "Already built: $name"}
    & "$base/compiler/ziglang/zig.exe" c++ -O3 -std=c++17 -shared "simulation/$unit.cpp" -o "$base/$name.dll"
    if($LASTEXITCODE -ne 0){throw "Audit build failed: $name"}
}
