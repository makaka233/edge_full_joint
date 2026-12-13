# ENV_REGIONAL_20261213 复核与重放

物理提交 `cc6977b602b165f2b11a9d7b273ad093b3a3cb8c`。在含账本的交付版本，从仓库根目录运行 PowerShell。所有新输出使用未占用目录。

## 复核原始证据，0 GS

```powershell
$r = 'runs/results/ENV_REGIONAL_20261213'
python -B main.py city-review --input $r --output "$r/recheck"
python -B main.py city-review --structure --city-key 16043 --city-profile regional --input $r --output "$r/recheck_structure"
Get-FileHash "$r/review/paired.json","$r/recheck/paired.json","$r/structure/structure.json","$r/recheck_structure/structure.json"
python -B -m pytest -p no:cacheprovider -q tests/test_city_fair.py tests/test_city_profiles.py tests/test_city_bound.py tests/test_native_entry.py tests/test_city_mix.py tests/test_city_balance.py tests/native7200/test_city_demand.py tests/test_project_layout.py tests/test_regional_review.py tests/native7200/test_regional_links.py --basetemp "$r/test_recheck"
```

第一条核对四组五方案、两需求 × 两硬件配对和 44 份组内 JSON。第二条使用相同需求生成器复核指纹，按各组身份中的实际硬件和速率表分析空载组合。入口的 16043 用于选择配置，两套硬件均纳入计算。对另一目录执行结构分析前，应先用 `city-review` 在该目录生成 `review`。原有 `review` 与 `structure` 不覆盖。[65 项回归记录](../../runs/results/ENV_REGIONAL_20261213/offline_receipt.txt)。

视频的分时段时延可用每个方案文件中 `windows[i].by_service[2]` 的 `1000 × Σdone_s / Σcompleted` 复算，分段取第 1–4、5–9、10–12 窗。`busy_s` 和 `shared_s` 是 104 条有向链路逐窗的秒数，顺序与 `identity.json` 中边的正、反方向一致。跨区方向按端点所属的八节点区域不同筛选。原生快照保留物理状态，恢复后计时器重新起算，复用的四窗直接保留原记录。

## 引擎核验，0 GS

在 Windows 本轮使用 Python 3.11.7 和 Zig 0.13.0。仅在尚无匹配构建时运行第一条。构建和核验使用现有的源码登记检查。若已有构建，请使用新的审计输出文件名。

```powershell
python -B main.py prepare --build-dir "$r/build"
python -B main.py audit-config --build-dir "$r/build" --output "$r/audit_recheck.json"
```

[区域链路零时钟核验](../../runs/results/ENV_REGIONAL_20261213/native_receipt.txt)在独立进程选择 `EDGE_CITY_PROFILE=regional`、`EDGE_CITY_RESOURCE=16043` 和 `FAST_NATIVE_BUILD_DIR=runs/results/ENV_REGIONAL_20261213/build`，执行 `python -B -m pytest -p no:cacheprovider -q tests/native7200/test_regional_links.py`。测试核对速率、跨引擎隔离、快照不兼容拒绝以及未推进时钟。该文件也包含在前面的 65 项回归中。

## 回放命令预览

本轮 224 GS 已用完。以下命令保留 `--dry-run`，不会提交请求。若另行授权复现，去掉 `--dry-run` 后每组 56 GS，整套 224 GS。仅比较固定矩阵，不运行训练或全项目长周期验收。

```powershell
$r = 'runs/results/ENV_REGIONAL_20261213'
$out = "$r/replay01"
foreach ($seed in 16041,16042) {
    $day = if ($seed -eq 16041) { 0 } else { 5 }
    foreach ($key in 16043,16044) {
        $name = "d${seed}_r${key}"
        $env:MPLCONFIGDIR = "$out/mpl_$name"
        python -B main.py city-check --paired --city-key $key --city-profile regional --seed $seed --start-day $day --build-dir "$r/build" --output "$out/$name" --dry-run
        if ($LASTEXITCODE -ne 0) { throw "命令失败 $name" }
    }
}
```

以新的回放目录作为 `--input` 复核时，先生成 `"$out/review"`，再生成 `"$out/structure"`。运行耗时、路径与提交记录可能不同。新配置为显式选择，不改变未指定城市配置的训练默认值。
