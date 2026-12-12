# Windows 复算说明

从分支 `research/urban-d-graph-action` 的项目根目录运行。无需模型、C++ 构建或新物理轨迹。原始运行提交 `c1f7bf4e052984fc54e5d8558434e9785c876fc2`，后续只增加交付、定向测试并移除协议一处行尾空格。该空格影响协议文件哈希。运行提交和最终交付提交的策略实现相同。

原机器使用 Windows、Python 3.11.7、NumPy 2.4.6、SciPy 1.17.1、PyTorch 2.11.0+cpu，均为已有环境。仓库 requirements.txt 版本不同，未修改依赖。浮点推理、平局选择及求解耗时可能随版本变化。请先核对 [identity.json](../../runs/results/URBAN_D_GRAPH_20261213/check/identity.json)。历史请求读取依赖同一仓库已跟踪的 [urban study](../../runs/results/URBAN_INFERENCE_20261213/study)；不要格式化原始 JSON 或转换换行。

## 主程序

本轮执行的主命令为 `python -B -m scripts.native_7200s audit-urban-d --output runs/results/URBAN_D_GRAPH_20261213/check`，标准输出、错误流合并留在 check.log。复算必须采用新目录。以下命令不会调用训练或原生仿真器。

```powershell
$root = 'runs/results/URBAN_D_GRAPH_20261213'
$tag = Get-Date -Format 'yyyyMMdd_HHmmss_fff'
python -B -m scripts.native_7200s audit-urban-d --output "$root/replay_$tag" *> "$root/replay_$tag.log"
if ($LASTEXITCODE -ne 0) { throw '审计失败，检查本次日志和 failure.json' }
Get-Content "$root/replay_$tag/summary.json"
```

核对两次输出时忽略墙钟耗时和本轮提交字段，分别比较 history 文件的请求、旧矩阵与利用率哈希、seed 文件的模型、连续评分与二值动作哈希。每个样本独立重新设置采样随机键，键为 `10000 * seed + 100 * day + period`。初始相同物理状态下不同日期使用不同采样键。时限内无法认证的求解不能改用次优矩阵。若有失败，留存首轮和失败文件。

## 定向测试

本轮最终执行下列测试，输出为 tests_final.log。首次测试少一项事后数学上界复验，输出为 tests.log。实际临时目录名分别为 pytest_final_temp 及 pytest_tmp。复算可使用下列命令，pytest 临时目录使用全新路径。

```powershell
$root = 'runs/results/URBAN_D_GRAPH_20261213'
$tag = Get-Date -Format 'yyyyMMdd_HHmmss_fff'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
python -B -m pytest -q -p no:cacheprovider tests/native7200/test_graph_action.py tests/native7200/test_urban_graph.py tests/native7200/test_urban_graph_history.py tests/native7200/test_urban_graph_math.py tests/native7200/test_urban_profile.py tests/native7200/test_urban_review.py tests/native7200/test_urban_demand.py --basetemp "$root/pytest_$tag"
```

## 不运行网络的证据复核

下列命令复验原始交付矩阵、双容量、位差和整数目标证书。容量上界的独立推导及见证检查在 test_urban_replica_upper_bound_and_feasible_witness。

```powershell
@'
from pathlib import Path
import hashlib, json, numpy as np
p = Path("runs/results")
hw = json.loads((p/"URBAN_INFERENCE_20261213/study/2026122501/scenario.json").read_bytes())["hardware"]
a = np.column_stack((hw["stage_ram_GiB"], hw["stage_ssd_GiB"]))
c = np.column_stack((hw["ram_GiB"], hw["ssd_GiB"]))
stats = []
for f in sorted((p/"URBAN_D_GRAPH_20261213/check").glob("seed*.json")):
    row = json.loads(f.read_bytes())
    actions = []
    for label in ("mean", "sample"):
        r = row[label]
        x = np.unpackbits(np.frombuffer(bytes.fromhex(r["matrix_hex"]), np.uint8)).reshape(28,32).astype(bool)
        assert x.any(1).all() and (x.T @ a <= c).all()
        assert hashlib.sha256(x).hexdigest() == r["matrix_sha256"]
        assert r["identical_replay"] and r["replicas"] == x.sum()
        assert abs(r["dual_upper"] - r["integer_objective"]) < 1e-4
        actions.append(x)
    u, v = actions
    stats.append((u.sum(), v.sum(), (u != v).sum(), (u.T @ a)[:,0].sum()))
assert len(stats) == 12
print("mean replicas, sample replicas, different bits, mean-action GiB", np.mean(stats,axis=0))
print("at exact maximum", sum(s[0] == 352 for s in stats))
'@ | python -B -
```
