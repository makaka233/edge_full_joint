# 部署密度审计复算

从仓库根目录使用 Windows PowerShell，按本分支的交接提交运行。物理源码身份 `d6359604e8287b9399fee52f0f5229a4b67262bd`，后续提交只增加复核、图、证据和文档。实际 Python 3.11.7、PyTorch 2.11.0+cpu、NumPy 2.4.6、SciPy 1.17.1。保留原二进制与 Git 的文件字节，哈希验证对换行敏感。

## 查看与验证已提交的证据

只需本分支的小型证据及 Python 依赖。先核对[哈希清单](../../runs/results/URBAN_D_DENSITY_20261213/receipt.json)，再跑 104 项定向测试。原执行中 101 项先运行，追加 3 项账本复核后再跑下列完整命令。原始测试日志使用 PowerShell 重定向，按 UTF-16LE 读取。

```powershell
$r = 'runs/results/URBAN_D_DENSITY_20261213'
$tag = Get-Date -Format 'yyyyMMdd_HHmmss_fff'
python -B -c "from pathlib import Path; import hashlib,json; p=Path('$r'); seals=json.loads((p/'receipt.json').read_bytes())['evidence']; assert all(hashlib.sha256((p/f).read_bytes()).hexdigest()==h for f,h in seals.items()); print('verified',len(seals))"
python -B -m pytest -q -p no:cacheprovider tests/native7200/test_urban_density_evidence.py tests/native7200/test_density_head.py tests/native7200/test_urban_density_audit.py tests/native7200/test_urban_density_physics.py tests/native7200/test_graph_action.py tests/native7200/test_urban_graph.py tests/native7200/test_urban_graph_history.py tests/native7200/test_urban_graph_math.py tests/native7200/test_urban_profile.py tests/native7200/test_urban_review.py tests/native7200/test_urban_demand.py tests/native7200/test_urban_score_metrics.py tests/native7200/test_urban_score_physics.py tests/native7200/test_urban_score_audit.py --basetemp "$r/tests_$tag"
```

可选绘图使用 Matplotlib 和已安装的中文字体。只读取提交的计分和布局表。

```powershell
$env:MPLBACKEND = 'Agg'
python -B -c "from pathlib import Path; from edge_joint.native7200.validation.urban_density_services import plot; p=Path('$r'); plot(p/'physical', p/'density_$tag.png')"
```

## 重新生成动作与可选物理复验

原执行用 `check` 与 `physical`，以下命令改用新的输出目录防止覆盖。已有主程序的 `audit-d-score` 默认仍是上轮流程，须带 `--density`。没有 `--physics-from` 时仅复算输入和动作。求解遇时限或旧证据不匹配即阻断物理。不同计算环境的计时和求解器平局选择可能不同，先比连续评分和矩阵哈希，禁止拿相近均值替代配对检查。

```powershell
$check = "$r/check_$tag"
$phys = "$r/physical_$tag"
python -B -m scripts.native_7200s audit-d-score --density --output $check
if ($LASTEXITCODE -ne 0) { throw 'Score check failed' }
```

以下第二条运行命令会另消耗 18 个独立物理窗口，不是训练。需确认预算并持有原机原件。两条路径及哈希在 [physical.json](../../runs/results/URBAN_D_DENSITY_20261213/physical/physical.json) 的 source 中，启动时自动验证。无原件可以完成上面的记录复核，不能声称重新运行了物理仿真。

|本机文件|SHA256|
|---|---|
|`runs/results/URBAN_INFERENCE_20261213/study/2026122501/build/env_b_probe.dll`|`de789d13b129ff240645cd97d913e18c9babaaafae5b070ba320cf3201a893a3`|
|`runs/results/NATIVE7200_FORMAL_20261212/13/formal336_seed13_14/seed13_evaluation.pt`|`fe58ebb67f03839eea172fee0eabbb2df31d8a6624efb1f3436a59744973169d`|

```powershell
python -B -m scripts.native_7200s audit-d-score --density --output $phys --physics-from $check
if ($LASTEXITCODE -ne 0) { throw 'Physics check failed' }
```

日期 23 和 26 对应键 20270211 和 20270212。调度器保留先验、零探索、无更新。12 组评分各有一个均值和四个预登记噪声键。首期只执行均值和第一个键，矩阵与指纹见各组 JSON。两个工作线程分别处理两个初始化或日期。不得把这些独立窗口拼成训练时序。

## 在原机独立复算业务与时间

需另有 `$r/physical/physics/` 和 `runs/results/URBAN_D_SCORE_20261213/physical/physics/` 的本地原始 NPY，包括请求、终态、派单和时间戳。若只核查本轮原执行，直接使用下面的命令，无需重跑物理。输出进入新的同级目录。函数在写入前逐个核对原始数组哈希。

```powershell
python -B -c "from pathlib import Path; from edge_joint.native7200.validation.urban_density_services import analyze; p=Path('$r'); analyze(p/'physical',p/'services_$tag')"
if ($LASTEXITCODE -ne 0) { throw 'Analysis failed' }
python -B -c "import json,hashlib; from pathlib import Path; p=Path('$r'); a=json.loads((p/'receipt.json').read_bytes())['analysis']; assert all(hashlib.sha256((p/'services_$tag'/f).read_bytes()).hexdigest()==r['sha256'] for f,r in a.items()); print('verified',len(a),'tables')"
```

要对新物理输出执行同样的业务分析，传入新目录 `Path('$phys')` 作为第一个参数。时间分解只对本轮已确认全部完成的 Q 群体使用，若出现超时会停止该分解，保留物理原始文件。报告使用请求数加权时延、完成数加权完成时延、最差窗口完成 P99 和窗口等权 Reward。以下命令可独立打印组结果。

```powershell
@'
import json
from pathlib import Path
d = json.loads(Path('runs/results/URBAN_D_DENSITY_20261213/physical/physical.json').read_bytes())
for mode in ('mean','sample'):
    for arm in 'ABMQ':
        rows = [v for v in d['rows']+d['references'] if v['arm'].endswith(f'_{arm}_{mode}')]
        assert len(rows) == 4
        def avg(field, count):
            return sum(v[field]*v[count] for v in rows) / sum(v[count] for v in rows)
        print(mode, arm, avg('completed_ms','completed'), avg('penalized_ms','arrived'),
              max(v['p99_completed_ms'] for v in rows), sum(v['timeouts'] for v in rows),
              sum(v['holding'] for v in rows)/4, sum(v['reward_raw'] for v in rows)/4)
'@ | python -B -
```
