# ENV_BALANCE_20261213 复核与复现

在原项目根目录使用 Python 3.11 或 3.12 和 [requirements.txt](../../requirements.txt)。PowerShell 示例中的输出路径需要尚不存在。

## 不消耗物理 GS 的复核

```powershell
$r = 'runs/results/ENV_BALANCE_20261213'
python -B main.py city-review --input $r --output "$r/recheck"
python -B -m pytest -p no:cacheprovider -q tests/test_native_entry.py tests/test_city_balance.py tests/test_city_bound.py tests/native7200/test_city_demand.py --basetemp "$r/recheck_tests"
```

离线复核核对每个窗口的服务到达数、状态、两处切换、完整宿主集、完成时延分解、整链零阶段间传输、分叉前缀、跨硬件输入哈希和物理预算。对照已发布的 [paired.json](../../runs/results/ENV_BALANCE_20261213/review/paired.json) 和 [periods.csv](../../runs/results/ENV_BALANCE_20261213/review/periods.csv)。完成 P99 引用物理运行时从逐请求数据算出的全日分位数。

## 物理回放参数

正式仿真代码及配置版本为 [d35a22f408ab00e779fdee3216015a05402777c9](https://github.com/makaka233/edge_full_joint/tree/d35a22f408ab00e779fdee3216015a05402777c9)。四组 identity.json 均记录该 SHA、实际资源与原生库哈希。交接版本补充了离线复核、测试和文档，可直接使用交接版本复现，新的记录会写当前 HEAD。比较时核验 runtime.source_sha256、输入摘要和矩阵，忽略运行耗时与本地路径。

本轮复用已核验的 runs/results/ENV_CITY_20261213/build，fast_exact.dll SHA-256 为 `063d2148cb4d833a1fe0528101c818ff4c0fce76c8226ce3ec9628042b5441bb`。[配置审计](../../runs/results/ENV_BALANCE_20261213/audit.json)已通过。新机器需 C++ 编译器，已有构建时更换下方 $b 并跳过 prepare。下列整组命令会另用 272 个物理 GS，附各方案 1.50001 秒结算尾窗。

```powershell
$r = 'runs/results/ENV_BALANCE_20261213'
$b = "$r/build"
$out = "$r/replay01"
python -B main.py prepare --build-dir $b
python -B main.py audit-config --build-dir $b --output "$r/replay01_audit.json"
foreach ($seed in 8211, 8212) {
    foreach ($key in 0, 8317) {
        python -B main.py city-check --build-dir $b --city-key $key --seed $seed --output "$out/d${seed}_r$key"
        if ($LASTEXITCODE -ne 0) { throw "city-check failed" }
    }
}
python -B main.py city-review --input $out --output "$out/review"
```

四个常驻方案和动态整链各跑 12 GS。分阶段动态从偏居家布局第 4 个 GS 末尾的完整物理快照恢复，继续 8 GS。每组共 68 GS。两种动态布局在 08、18 时发出切换指令，等待自然空闲的时间写在 handover_wait_s。

## 本轮开发记录

开发只使用 8151 / 0。两轮各 36 GS，均发生在明确采用动态整链作为正式基准前。各自按对应提交的 `python -B main.py city-check --calibration --seed 8151 --city-key 0 --output <新目录>` 运行。正式版本的 --calibration 也已经改为动态整链，不应用于重建旧的整链常驻结果。

| 参数版本与结果 | 分阶段动态 ms | 折中静态 ms | 整链常驻 ms |
|---|---:|---:|---:|
| [91896bd924dc8096a5cfa8b499f55d5c79b3e621](https://github.com/makaka233/edge_full_joint/tree/91896bd924dc8096a5cfa8b499f55d5c79b3e621) · [开发 1](../../runs/results/ENV_BALANCE_20261213/dev1/summary.json) | 340.40 | 381.22 | 396.01 |
| [7e801e92350b4c70cd7c72ab0eb6a015e903a2db](https://github.com/makaka233/edge_full_joint/tree/7e801e92350b4c70cd7c72ab0eb6a015e903a2db) · [开发 2](../../runs/results/ENV_BALANCE_20261213/dev2/summary.json) | 341.95 | 402.48 | 414.39 |

首版对折中静态降低 10.71%，接近范围下沿。第二版把居家视频需求分散给语音和 AR，调整白班业务构成以及 C、B、E 算力。随后锁定供需参数，按负责人要求加入动态整链，正式结果仅采用四组新数据。
