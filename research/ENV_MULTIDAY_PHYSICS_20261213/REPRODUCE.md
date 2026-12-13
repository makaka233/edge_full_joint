# ENV_MULTIDAY_PHYSICS_20261213 复核

本轮物理运行锁定 `f5336d74b23f8dcde1a2aa82f7eb725138c4b65c`。离线核验入口、原始证据提交 `a5ee346078d871cc29923afb36b82b11c501c540`。在包含后者的项目根目录执行，PowerShell、Python 3.11.7、NumPy 2.4.6、Matplotlib 3.11.1。实际 C++ 源与产物身份见各组 identity.json 的 runtime。下载后不需要模型。请先做下节零仿真检查。

本机使用现有环境，未安装或更新依赖。实际安装的 NumPy 2.4.6、SciPy 1.17.1、Torch 2.11.0、NetworkX 3.6.1、Matplotlib 3.11.1、cloudpickle 3.1.2 和 pytest 9.1.1 与仓库 requirements.txt 固定版本不同。尚未在另一环境或全部锁定版本上逐请求重放。复现物理时优先记录实际依赖与原生构建身份。

## 仅从 Git 交付物重建统计与图

```powershell
$m = 'runs/results/ENV_MULTIDAY_PHYSICS_20261213'
Get-Content "$m/SHA256SUMS" | ForEach-Object {
    $hash,$name = $_ -split '  ',2
    if ((Get-FileHash -LiteralPath "$m/$name").Hash -ne $hash) { throw $name }
}
python -B main.py city-review --continuous --input $m --output "$m/reproduce01"
if ($LASTEXITCODE -ne 0) { throw 'audit error' }
foreach ($name in 'periods.csv','daily_services.csv','runs.csv','verification.json') {
    if ((Get-FileHash "$m/review/$name").Hash -ne (Get-FileHash "$m/reproduce01/$name").Hash) { throw $name }
}
```

新一轮检查换用未占用的输出目录。原始账本在每个 d需求_r硬件 目录，已用 gzip 无损压缩，核验器直接读取。若存在本地同名 JSON，两者须逐字节相同。83 项文件的指纹在 [SHA256SUMS](../../runs/results/ENV_MULTIDAY_PHYSICS_20261213/SHA256SUMS)，解压后的 56 个账本另见 [verification.json](../../runs/results/ENV_MULTIDAY_PHYSICS_20261213/review/verification.json)。本机从归档重建的四份数据和三张图均逐字节一致。异机字体会影响图片，建议安装可用的中文字体或使用已发布的 PNG。

程序成功退出表明审计执行完毕。预登记研究结论应为 `passed=false`，失败项为 `all_demands_positive` 和 `timeouts`。每个比较的 pairs 含逐组、逐日的等价净收益，正值有利。主价格对应键 `48h`，表示标称调整的回本尺度。

## 从账本复算回本时间及点云负峰

以下两个检查使用 PowerShell，不产生新请求。

```powershell
@'
from pathlib import Path
from itertools import accumulate
import json, gzip
base = Path("runs/results/ENV_MULTIDAY_PHYSICS_20261213")
def read(seed,key,arm):
    with gzip.open(base/f"d{seed}_r{key}"/(arm+".json.gz"),"rt",encoding="utf8") as f:
        return json.load(f)["windows"]
def reward(w):
    return -w["penalized_ms"]/100 - .1*w["holding"]/.08 - (2.4/(10*23/272))*w["switch"]/.04
for key in [16043,16044]:
    for seed in [16041,16042]:
        x,y = read(seed,key,"block48"),read(seed,key,"fixed")
        assert all(a["outcome_sha256"]==b["outcome_sha256"] and a["layout"]==b["layout"]
                   for a,b in zip(x[:48],y[:48]))
        delta = list(accumulate(reward(a)-reward(b) for a,b in zip(x[48:72],y[48:72])))
        hours = next(2*i for i,v in enumerate(delta,1) if v>0)
        print(seed,key,hours,delta[-1])
    identity = json.loads((base/f"d27042_r{key}"/"identity.json").read_bytes())
    for arm in ["initial","block48","calendar"]:
        w=read(27042,key,arm)[78]
        s=w["by_service"][6]
        print(key,arm,identity["hosts"][str(w["layout"])][19],w["utilization"][25],
              s["n"],s["timeout"],s["cpu_ms"])
'@ | python -B -
```

## 完整物理复现

以下命令会重新执行 5,376 个评价窗，仅在确需复现物理过程时使用。务必另设空目录。使用 [项目依赖](../../requirements.txt)。尚未构建时先运行 `python -B main.py prepare`，已有构建可复用。下面示例使用本机原生构建目录，异机按构建输出相应指定。两套硬件由配置键指定，与运行计算机无关。

```powershell
$m = 'runs/results/ENV_MULTIDAY_PHYSICS_20261213/replay01'
$build = 'runs/results/ENV_REGIONAL_20261213/build'
$env:OMP_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:PYTHONUTF8='1'
python -B main.py audit-config --build-dir $build --output "$m/audit.json"
if ($LASTEXITCODE) { throw 'configuration' }
foreach ($k in 16043,16044) {
    python -B main.py city-ready --build-dir $build --city-profile regional_multiday --city-key $k --output "$m/multiday_$k.json"
    if ($LASTEXITCODE) { throw 'ready' }
}
foreach ($s in 16041,16042,27041,27042) {
    foreach ($k in 16043,16044) {
        python -B main.py city-check --build-dir $build --city-profile regional_multiday --city-key $k --continuous --seed $s --output "$m/d${s}_r$k"
        if ($LASTEXITCODE) { throw "d${s}_r$k" }
    }
}
python -B main.py city-review --continuous --input $m --output "$m/review"
```

本次同一需求下两套硬件并行，两进程，逐组命令与实际事件日志在 [logs](../../runs/results/ENV_MULTIDAY_PHYSICS_20261213/logs)。串行复现也使用相同的输入与部署序列。实际运行根为 `runs/results/ENV_MULTIDAY_PHYSICS_20261213`，默认构建即上列路径。首日仅使用强度，原城市第 1 天为物理第 0 秒，其后连续 691,200 秒，最终时钟 691,201.50001 秒。尾窗有外生请求但不进入计分队列。每窗 120 个分钟采样，原始记录中的 active 是在途量。

重新运行时不要直接比较含提交号、耗时的整文件哈希。核对两套配置 config_sha256、各组输入（含尾窗）、全部部署路径、逐窗 request_sha256 / matrix_sha256 / outcome_sha256、计数和收益。同一构建仅在指纹完全相同时声明逐请求结果一致。离线标量复算绝对容差 1e−8 或相对容差 1e−10，物理资源误差独立要求小于 1e−7。P99 由运行时对完整的完成请求样本取分位，存档不含逐请求原值，不支持从均值反算分位数。

## 回归

```powershell
python -B -m pytest -p no:cacheprovider -q tests/test_city_fair.py tests/test_city_profiles.py tests/test_city_bound.py tests/test_native_entry.py tests/test_city_mix.py tests/test_city_balance.py tests/native7200/test_city_demand.py tests/test_project_layout.py tests/test_regional_review.py tests/native7200/test_regional_links.py tests/test_city_coupling.py --basetemp runs/results/ENV_MULTIDAY_PHYSICS_20261213/repro_tests01
```

使用未占用的 basetemp。实测 [82 项通过](../../runs/results/ENV_MULTIDAY_PHYSICS_20261213/regression.txt)。本轮新增的检查覆盖动态规划与枚举一致、候选与持有周期约束、缺失组拒收。
