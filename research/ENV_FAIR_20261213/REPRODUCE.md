# ENV_FAIR_20261213 复核与重放

在项目根目录使用 PowerShell。四组回放均来自物理提交 `c200c7fcc3f96b43799e6705812e36e300f0f1f2`。该提交包含[事前约定](PROTOCOL.md)和全部物理变更。请在包含[交接书](AI_RESEARCH_REVIEW.md)与账本的交付提交执行下列离线复核，物理提交本身尚无新账本和相应的离线汇总代码。

## 已有结果复核，0 GS

`city-review` 只读取账本与配置，不加载 DLL。新输出目录必须尚不存在。保留原始字节和换行，避免破坏文件摘要。Windows 本轮复核的两份 `paired.json` 均为 `BEBEDB22FC58BEB36DC2D9FD4D55989EAEAE53A0CD43BE47D3174580635A14C5`。

```powershell
$r = 'runs/results/ENV_FAIR_20261213'
python -B main.py city-review --input $r --output "$r/recheck"
Get-FileHash -Algorithm SHA256 "$r/review/paired.json","$r/recheck/paired.json"
python -B -m pytest -p no:cacheprovider -q tests/test_city_fair.py tests/test_city_profiles.py tests/test_city_bound.py tests/test_native_entry.py tests/test_city_mix.py tests/test_city_balance.py tests/native7200/test_city_demand.py tests/test_project_layout.py --basetemp "$r/recheck_tests"
```

本轮 50 项离线测试通过。[汇总程序](../../comparison/city_review.py)核对固定版本、硬件、配置、到达、整链逐窗不变性、守恒、容量与时延分解。`tests/test_city_fair.py` 另对 44 份组内 JSON 校验 SHA-256。`review/periods.csv` 含 4 组 × 5 方案 × 12 个窗口，前 4 窗的快照复用只在物理预算中扣除。`review/paired.json` 中 `decisions` 为四组汇总，`groups` 保存分组数据，`pair_checks` 保存位置核对。对账时按 `done_s / completed` 汇总时延，按 `inter_s / done_s` 汇总阶段间占比，不直接平均各窗口的比例。

同一条 `city-review` 命令还会生成事后分析 `diagnostics.json`。原先两份汇总文件的字节保持不变。可对比 `Get-FileHash -Algorithm SHA256 "$r/review/diagnostics.json","$r/recheck/diagnostics.json"`。新增一项边界与超时校正测试后共 51 项离线测试通过。若某个逐窗优胜布局序列没有对应的全天实测，程序将其收益留空，也不报告跨组平均值。事后复核没有使用新轨迹或推进仿真。

## 原生评分回归，0 GS

```powershell
python -B -m pytest -p no:cacheprovider -q -s tests/native7200/test_whole_chain_pick.py --basetemp "$r/recheck_pick"
```

编译直接调用原生选址函数的测试，无需全天仿真。需 Zig、GCC 或 Clang。核对[本次回执](../../runs/results/ENV_FAIR_20261213/zero/receipt.txt)与 `events=0 time=0`，缺少编译器导致的跳过不算通过。物理执行使用 Windows、Python 3.11.7 和 Zig 0.13.0。[构建回执](../../runs/results/ENV_FAIR_20261213/build_receipt.json)和[配置审计](../../runs/results/ENV_FAIR_20261213/audit.json)分别记录二进制与源文件摘要。仅当本地没有匹配构建时，使用第一行在新目录准备引擎。已有匹配构建时直接执行第二行。

```powershell
python -B main.py prepare --build-dir "$r/build"
python -B main.py audit-config --build-dir "$r/build" --output "$r/audit_recheck.json"
```

本轮只做固定矩阵的城市物理验证，未运行全项目长周期 `acceptance`，未训练策略。

## 物理回放命令预览

**本轮 224 GS 已全部使用。** 下列命令保留 `--dry-run`，只预览。若另行授权重放，去掉该选项每组需 56 GS，全部四组需 224 GS。使用新的 `replay01` 路径，避免覆盖交付证据。两种载荷共用每条需求轨迹的种子和起始日。`--city-profile` 不可省略，否则会读取旧的需求配比。

```powershell
$r = 'runs/results/ENV_FAIR_20261213'
$out = "$r/replay01"
foreach ($seed in 15031,15032) {
    $day = if ($seed -eq 15031) { 0 } else { 5 }
    foreach ($profile in 'compact','dense') {
        $name = "d${seed}_r15033_$profile"
        $env:MPLCONFIGDIR = "$out/mpl_$name"
        python -B main.py city-check --paired --city-key 15033 --city-profile $profile --seed $seed --start-day $day --build-dir "$r/build" --output "$out/$name" --dry-run
        if ($LASTEXITCODE -ne 0) { throw "预览失败 $name" }
    }
}
```

仅在完成四组实际回放后，用 `python -B main.py city-review --input $out --output "$out/review"` 汇总。运行时长、机器路径、构建信息和记录的版本号可能不同，复核时比较请求摘要、矩阵、物理时延与计数。旧 MIX 的局部复用只适用于原版本，不能将旧整链片段拼入本轮。
