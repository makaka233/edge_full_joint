# ENV_MULTIDAY_20261213 复核

分支 `research/env-multiday-20261213`，运行代码 `c69349e0d13c87b63ef2d830ad10a8ba87e3f3c9`。从同一仓库根目录使用 PowerShell 和[项目依赖](../../requirements.txt)。以下不运行物理回放和训练。首次执行使用未占用的 `$m`，再次复核时换一个新子目录。

## 配对需求和空载布局

```powershell
$m = 'runs/results/ENV_MULTIDAY_20261213/recheck01'
python -B main.py city-days --city-key 16043 --output "$m/days_16043"
python -B main.py city-days --city-key 16044 --output "$m/days_16044"
Get-FileHash "$m/days_16043/daily.csv","$m/days_16044/daily.csv"
```

此项无需原生库。每次读取单套硬件，由新配置和同进程剥离任务后的原配置共同生成 16041、16042、27041、27042 的 28 天强度。两份 `daily.csv` 应完全相同，`rps_0` 至 `rps_9` 为各时段该区域、该服务的平均请求率。`days.json` 中 `projects` 按区域顺序记录任务开始小时、结束小时、服务编号和原始权重。负开始时间表示起点前已在运行。`block48_best_ids` 以 0 为起点，按六进制展开为四位，分别选用 `bundles` 在节点 0、8、16、24 上的阶段组合。

[原始汇总](../../runs/results/ENV_MULTIDAY_20261213/verification.json)按需求种子等权汇总 `mix`，按需求 × 硬件等权汇总 `layouts`。`static_minus_48h_ms` 为各组 14 个 `block48_saving_ms` 的均值再平均。`weekly_minus_window_ms` 为 `weekly_ms` 减 `window_ms` 再按组平均。`next_day_saving_ms` 已覆盖 27 个相邻日。旧两条轨迹逐项对照[既有输入统计](../../runs/results/REGIONAL_DST_REWARD_20261213/repricing.json)中的 `input_mix_28d`。核对运行结果时忽略不同提交的 `commit`，跨数值库版本允许浮点舍入误差。

## 原生初始化和回归

新检出首次构建使用 `python -B main.py prepare`。已有构建直接执行。`city-ready` 只加载两种参考日型并核对资源与观测，不生成长期队列。`city-check --start-day` 仍为单日空队列回放，不能拼成 28 天长期物理证据。

```powershell
python -B main.py audit-config --build-dir runs/results/ENV_REGIONAL_20261213/build --output "$m/audit.json"
python -B main.py city-ready --city-profile regional_multiday --city-key 16043 --output "$m/multiday_16043.json"
python -B main.py city-ready --city-profile regional_multiday --city-key 16044 --output "$m/multiday_16044.json"
python -B -m pytest -p no:cacheprovider -q tests/test_city_fair.py tests/test_city_profiles.py tests/test_city_bound.py tests/test_native_entry.py tests/test_city_mix.py tests/test_city_balance.py tests/native7200/test_city_demand.py tests/test_project_layout.py tests/test_regional_review.py tests/native7200/test_regional_links.py tests/test_city_coupling.py --basetemp "$m/regression"
```

比对配置和四份 `config_sha256`，见[核验回执](../../runs/results/ENV_MULTIDAY_20261213/verification.json)。旧 `regional` 指纹与 [ENV_FINAL_20261213](../ENV_FINAL_20261213/AI_RESEARCH_REVIEW.md) 一致。项目延续、跨夜强度、查询乱序、切片续接、同一泊松时钟、固定设备归属和空载计算均有回归检查。历史检查点仍使用其原提交。
