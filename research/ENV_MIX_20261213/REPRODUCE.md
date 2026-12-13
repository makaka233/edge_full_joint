# ENV_MIX_20261213 复核

物理版本为 `22e077b152d8fa8ab5f62d2009c8096b2d05550e`。在项目根目录使用 PowerShell。以下离线命令不消耗物理 GS，核对两版到达、空闲区间、计分窗口与降幅分母。

```powershell
$r = 'runs/results/ENV_MIX_20261213'
python -B -m pytest -p no:cacheprovider -q tests/test_city_mix.py --basetemp "$r/recheck"
```

新输出使用尚不存在的路径。下列命令分别为配置核对与单组 16 GS 的复现参数。原生构建须与上版记录一致，当前实验使用 runs/results/ENV_CITY_20261213/build 中的已核验 DLL。全日复合结果在 day_comparison.json，两个方案各自的 JSON 仅覆盖重放窗口，不能直接当作全天值。

```powershell
python -B main.py audit-config --build-dir runs/results/ENV_CITY_20261213/build --output "$r/recheck.json"
python -B main.py city-check --mix-window --city-key 0 --seed 8211 --output "$r/replay_8211_r0"
```

初次输入预检因 NumPy 切片带有未初始化的结构对齐字节而在物理执行前停止。当前源码对切片逐字段比较，对原始输入保持字节哈希校验。

完整比较的命令预览如下，移除 --dry-run 后单个需求及资源组合需 56 GS。三组静态、动态整链和分阶段动态共同复用新请求。只有运行完成后才可对新目录使用 city-review。先前开发的 d8211_r0 输入目录和输出目录均应与本次新建路径分开。

```powershell
python -B main.py city-check --paired --city-key 0 --seed 8211 --output "$r/d8211_r0" --dry-run
python -B main.py city-review --input $r --output "$r/review" --dry-run
```
