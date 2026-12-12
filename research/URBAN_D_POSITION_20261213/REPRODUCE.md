# 复核与运行

从仓库根目录使用 Windows PowerShell。本次环境为 Python 3.11.7、NumPy 2.4.6、PyTorch 2.11.0+cpu、SciPy 1.17.1，保留 Git 文件原始字节。绘图使用 Matplotlib 与微软雅黑。执行版见 [identity.json](../../runs/results/URBAN_D_POSITION_20261213/physical/identity.json)。所有命令中的新运行目录必须为空且尚未创建，父目录为本轮目录。用同一 checkout，不改历史文件。

## 无物理核验

以下命令核验 79 个已提交文件、逐动作与按窗口的账本、时钟及原始哈希。测试不调用物理引擎。最后一行可从提交的小型记录重新生成汇总和图表，不依赖本机大数组。

```powershell
$r = 'runs/results/URBAN_D_POSITION_20261213'
$tag = Get-Date -Format 'yyyyMMdd_HHmmss_fff'
python -B -c "from pathlib import Path; from hashlib import sha256; import json; r=Path('$r'); data=json.loads((r/'receipt.json').read_bytes()); assert all(sha256((r/f).read_bytes()).hexdigest()==h for f,h in data['evidence'].items()); print(len(data['evidence']))"
python -B -m pytest -q -p no:cacheprovider tests/native7200/test_urban_position.py tests/native7200/test_urban_position_evidence.py tests/native7200/test_urban_position_moves.py tests/native7200/test_urban_position_clocks.py tests/native7200/test_urban_density_evidence.py tests/native7200/test_density_head.py tests/native7200/test_urban_density_audit.py tests/native7200/test_urban_density_physics.py tests/native7200/test_graph_action.py tests/native7200/test_urban_graph.py tests/native7200/test_urban_graph_history.py tests/native7200/test_urban_graph_math.py tests/native7200/test_urban_profile.py tests/native7200/test_urban_review.py tests/native7200/test_urban_demand.py tests/native7200/test_urban_score_metrics.py tests/native7200/test_urban_score_physics.py tests/native7200/test_urban_score_audit.py --basetemp "$r/test_$tag"
python -B -c "from pathlib import Path; from edge_joint.native7200.validation.urban_host_report import summarize; p=Path('$r'); summarize(p/'physical',p/'summary_$tag')"
```

[计划原始日志](../../runs/results/URBAN_D_POSITION_20261213/plan.log) · [物理执行日志](../../runs/results/URBAN_D_POSITION_20261213/physical.log) · [汇总脚本](../../edge_joint/native7200/validation/urban_host_report.py)。PowerShell 的重定向日志按 UTF-16LE 读取。物理前用同一测试集合去掉 test_urban_position_evidence.py，121 项通过。

## 从零复算离线位置

实际使用的输出名为 plan、physical、summary。下列示例使用新目录防止覆盖。务必使用 `env-urban --position`，不带该开关是原有全日研究。

```powershell
$plan = "$r/plan_$tag"
$phys = "$r/physical_$tag"
python -B -m scripts.native_7200s env-urban --position --plan --output $plan
if ($LASTEXITCODE -ne 0) { throw 'Plan failed' }
python -B -c "import csv,pathlib; p=pathlib.Path('$r'); a=lambda d:[(r['day'],r['arm'],r['matrix_sha256']) for r in csv.DictReader((pathlib.Path(d)/'positions.csv').open())]; assert a('$plan')==a(p/'plan'); print('40 matched')"
if ($LASTEXITCODE -ne 0) { throw 'Different placements' }
```

同一组均值及首采样由种子 13、14，日序 23、26 重新生成。首样本键为 10000 × 初始化 + 100 × 日序。计划中保存两步的矩阵指纹、增删位置、平局数量、候选集合哈希与解析目标。默认运行以锁定的[上轮 Q](../../runs/results/URBAN_D_DENSITY_20261213/receipt.json)和[城市来源](../../runs/results/URBAN_INFERENCE_20261213/study/receipt.json)为准。实际计划耗时约 52.85 秒。复算会因平台、Git 身份与计时产生不同的计划文件哈希，需核对逐矩阵指纹。

## 可选本机物理复验

此命令会额外执行 42 个真实独立主窗，未计入原实验预算。若只需审核，不必执行。原机路径与哈希列于 [receipt.json](../../runs/results/URBAN_D_POSITION_20261213/receipt.json) 的 source 字段。无原件只能核验已有记录。原物理批次约 25.77 秒，不含后续时钟表生成。

|原件|SHA256|
|---|---|
|`runs/results/URBAN_INFERENCE_20261213/study/2026122501/build/env_b_probe.dll`|`de789d13b129ff240645cd97d913e18c9babaaafae5b070ba320cf3201a893a3`|
|`runs/results/NATIVE7200_FORMAL_20261212/13/formal336_seed13_14/seed13_evaluation.pt`|`fe58ebb67f03839eea172fee0eabbb2df31d8a6624efb1f3436a59744973169d`|

```powershell
python -B -m scripts.native_7200s env-urban --position --holdout --from-plan $plan --output $phys
if ($LASTEXITCODE -ne 0) { throw 'Physical checks failed' }
python -B -c "import json,pathlib; index=lambda d:{(r['day'],r['arm']):tuple(r[k] for k in ('request_sha256','matrix_sha256','hosts_sha256','ticks_sha256','terminal_sha256','reward_raw')) for r in json.loads((pathlib.Path(d)/'physical.json').read_bytes())['rows']}; assert index('$phys')==index('$r/physical'); print('42 matched')"
```

测试日键为 20270211、20270212。参考历史键为 20261221、20261222。首期无旧布局、无前缀或策略更新。验收看 [pairs.csv](../../runs/results/URBAN_D_POSITION_20261213/physical/pairs.csv) 中逐行 passed，physical.json 的 PASS 只说明物理一致性。saved_ms 取对照减挑战者，p99_delta_ms 与 timeout_delta 取挑战者减对照。服务贡献 weighted_ms 用同模式四个主窗的合计请求数作分母。

128 份大型 NumPy 数组仅在原机保留，路径与 SHA256 见 local_arrays。若只需在原机复算时间和派单，不用重放引擎。以下代码对原目录只读。

```powershell
python -B -c "from pathlib import Path; from edge_joint.native7200.validation.urban_position_clocks import analyze; r=Path('$r'); analyze(r/'physical',r/'clocks_$tag')"
```

[时钟计算](../../edge_joint/native7200/validation/urban_position_clocks.py)中的普通字段为全请求平均，idle 和 extra 为已完成者条件平均，timeout 为未完成者实际占用时间相对全请求的贡献。每个分量满足全请求平均 = 完成率 × (idle + extra) + timeout。另加 deadline 超时罚项才等于惩罚时延，不能把超时全部记入竞争。
