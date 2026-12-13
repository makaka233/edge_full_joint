# ENV_COUPLING_20261213 复核

[物理版本 b6ff1d0095096c3a1faeb728f0c9b3e036ee5b70](https://github.com/makaka233/edge_full_joint/tree/b6ff1d0095096c3a1faeb728f0c9b3e036ee5b70) 固定了矩阵、采集方式和首选改变率。交付版本另加入同一接入点跨日命中及按请求编号检查。使用含证据的交付版本，在原项目根目录执行 PowerShell。

## 离线复核，0 GS

```powershell
$c = 'runs/results/ENV_COUPLING_20261213'
python -B main.py city-review --coupling --city-key 16043 --city-profile regional --input $c --output "$c/recheck"
Get-FileHash "$c/verified/coupling.json","$c/recheck/coupling.json"
python -B -m pytest -p no:cacheprovider -q tests/test_city_fair.py tests/test_city_profiles.py tests/test_city_bound.py tests/test_native_entry.py tests/test_city_mix.py tests/test_city_balance.py tests/native7200/test_city_demand.py tests/test_project_layout.py tests/test_regional_review.py tests/native7200/test_regional_links.py tests/test_city_coupling.py --basetemp "$c/other_tests"
```

入口选择区域需求。两套硬件均从原身份记录读取。输出目录必须尚不存在。首段特征来自每分钟取出的原生 P3 记录，包含 16 维中的索引 0、2、4、5、8、14，依次为归一化算力、节点剩余计算量、路径在途数、空载传输秒数、阶段工作量和一步前视秒数。`choices.npz` 按阶段 6、24 分别保存请求 ID、首选、合法节点特征和下一阶段实际节点，候选列为升序站号。未进入下一阶段时记 −1。复核要重现 P3 的单精度舍入，前视项权重仍为 0.45。`other_day_modal_pct` 使用同一硬件、业务、AP 在另一日的最多次选址，平票取较小站号。

设某服务和接入点下，首段固定选节点 j 后两布局的最小空载全链代价分别为 A(j) 和 B(j)。忽略下游布局的额外代价为 `min_j [(A(j)+B(j))/2] − [min_j A(j)+min_j B(j)]/2`。再按该服务实际到达量加权。`free_interstage` 仅在解析时把后续阶段的传输置零，保留首段传输。该值与两张布局的全天实测均值差含义不同。

## 物理回放预览

本轮已用完 48 GS。下列命令只预览。实际复现需另有预算及与原区域对照相同的编译产物。程序在加载请求前检查硬件、请求、原布局及二进制摘要。复用的构建位于 `runs/results/ENV_REGIONAL_20261213/build`。原有账本不改写。

```powershell
$c = 'runs/results/ENV_COUPLING_20261213'
foreach ($seed in 16041,16042) {
    $day = if ($seed -eq 16041) { 0 } else { 5 }
    foreach ($key in 16043,16044) {
        python -B main.py city-check --coupling --city-profile regional --city-key $key --seed $seed --start-day $day --output "$c/replay01/d${seed}_r${key}" --dry-run
    }
}
```
