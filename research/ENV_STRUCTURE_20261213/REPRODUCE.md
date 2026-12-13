# ENV_STRUCTURE_20261213 复核说明

在原项目根目录运行。使用离线核查代码提交 `aa4d0706f292ffe058d9b16adf2e66139ff45885` 或包含交接书的后续同源码版本。数据来自 `runs/results/ENV_FAIR_20261213`。主程序仅生成原需求输入用于校验，不构建或加载原生引擎。新增 0 GS。输出目录须为新路径。

```powershell
$r = 'runs/results/ENV_STRUCTURE_20261213'
python -B main.py city-review --structure --city-key 15033 --city-profile compact --input runs/results/ENV_FAIR_20261213 --output "$r/recheck"
python -B -m pytest -p no:cacheprovider -q tests/test_city_fair.py tests/test_city_profiles.py tests/test_city_bound.py tests/test_native_entry.py tests/test_city_mix.py tests/test_city_balance.py tests/native7200/test_city_demand.py tests/test_project_layout.py --basetemp "$r/recheck_tests"
```

`compact` 为还原共同人口和到达的配置。两种接口的 28 项输入均分别读取自各自的 `identity.json`。检查程序先核对四组原始摘要与基线 `paired.json`，再核对硬件、人口计划和两个需求场景共 26 个输入指纹。物理实验使用的 24 个计分窗按接入节点和服务统计，尾窗只验指纹。账本复核环境为 Windows 和 Python 3.11.7。

[输出文件](../../runs/results/ENV_STRUCTURE_20261213/review/structure.json)中 `review_commit` 随执行时所在提交变化，`physical_commit` 必须保持不变。不同提交对比时只排除前者。在本轮代码提交生成的文件 SHA-256 为 `B0B9466C4315DB5D79AA28CE804B196FFE845F1785C507CE690A57A962A5F8C8`。[测试回执](../../runs/results/ENV_STRUCTURE_20261213/test_receipt.txt)记录 54 项通过。

- `placements.bundles` 的下标即组合编号。`fixed` 和 `window_best` 中的三元组依次对应 0、8、24 号站。`next_composition_gap_ms` 排除同一组合在三站间的排列，取第二优与最优的差值。
- `groups` 按原文件夹名区分场景。`cross_day` 是原常驻实测的跨日重加权，`network.arms` 来自原实测利用率，`isolated` 为不计竞争的串行历时。`original` 与 `covered` 仅改变普通站副本位置。`isolated_two_days` 用两个独立日的请求数加权，没有连接两天队列。
- 单请求空载历时从最后一段倒推，对每个合法宿主求当前输入传输、当前计算、随后阶段最短历时之和的最小值，首段前加无线接入。以到达量加权求均值。`all_changes_ms` 比较全天固定和逐窗最优，`relocation_only_ms` 只允许同一组三个组合在站点之间交换。
