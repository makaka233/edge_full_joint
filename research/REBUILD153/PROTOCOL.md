# REBUILD153 · Windows 运行与验收

[源码和测试 f5ec481d8cdae438bc25fa456b7ee237641c8867](https://github.com/makaka233/edge_full_joint/tree/f5ec481d8cdae438bc25fa456b7ee237641c8867) · [交接](AI_RESEARCH_REVIEW.md)

在原 Windows x64 服务器使用 Git、Python 3.11、PyTorch 2.11、NumPy 2.4，使用 CPU。旧任务结束后再切换版本。下面的 PowerShell 命令执行到 train 时将正式从零开始训练。保留此窗口，另开终端查询。不会自动停止旧任务或重启中断进程。

```powershell
& {
    $ErrorActionPreference = 'Stop'
    Set-Location 'E:\HQS\edge_full_joint'
    $old = Get-ChildItem '.\runs\results\REBUILD150' -Directory -Filter 'run-*' -ErrorAction SilentlyContinue |
        Sort-Object Name -Descending | Select-Object -First 1
    if ($old) {
        $status = Get-Content (Join-Path $old.FullName 'status.json') -Raw | ConvertFrom-Json
        if ($status.state -eq 'running' -and (Get-Process -Id $status.pid -ErrorAction SilentlyContinue)) {
            throw 'REBUILD150 still running. No checkout.'
        }
    }
    $dirty = git status --porcelain --untracked-files=no
    if ($LASTEXITCODE -ne 0 -or $dirty) { throw 'Check repository and tracked changes.' }
    git fetch origin refs/heads/rebuild/REBUILD153
    if ($LASTEXITCODE -ne 0) { throw 'Fetch failed. Do not use stale FETCH_HEAD.' }
    $target = git rev-parse --verify FETCH_HEAD
    if ($LASTEXITCODE -ne 0) { throw 'No commit.' }
    $verified = 'f5ec481d8cdae438bc25fa456b7ee237641c8867'
    git merge-base --is-ancestor $verified $target
    if ($LASTEXITCODE -ne 0) { throw 'Unexpected branch.' }
    git diff --quiet $verified $target -- agents training tests configs simulation
    if ($LASTEXITCODE -ne 0) { throw 'Unverified source changes.' }
    git switch --detach $target
    if ($LASTEXITCODE -ne 0) { throw 'Checkout failed.' }
    git log -1 --oneline
    $env:OMP_NUM_THREADS='1'
    $env:MKL_NUM_THREADS='1'
    $env:OPENBLAS_NUM_THREADS='1'
    $env:PYTHONIOENCODING='utf-8'
    python -B -m training.deployment check
    if ($LASTEXITCODE -ne 0) { throw 'Preflight failed.' }
    python -B -m unittest discover -s tests -v
    if ($LASTEXITCODE -ne 0) { throw 'Tests failed.' }
    if (Get-ChildItem -LiteralPath '.\runs\results\REBUILD153' -Filter 'run-*' -Directory -ErrorAction SilentlyContinue) {
        throw 'Existing run. Read its status. No restart.'
    }
    python -B -u -m training.deployment train
    if ($LASTEXITCODE -ne 0) { throw 'Stopped. Check status. No restart.' }
}
```

## 查看进度

```powershell
Set-Location 'E:\HQS\edge_full_joint'
$m = python -B -m training.deployment status | ConvertFrom-Json
$m | Select-Object state,current,calls,elapsed,remaining_s,error
$m.updates_by_seed
$run = Get-ChildItem -LiteralPath '.\runs\results\REBUILD153' -Directory -Filter 'run-*' |
    Sort-Object Name -Descending | Select-Object -First 1
$records = Get-Content (Join-Path $run.FullName 'metrics.jsonl') |
    ForEach-Object { $_ | ConvertFrom-Json }
$records | Where-Object { $_.kind -eq 'train' } | Select-Object -Last 16 |
    Format-Table seed,update,decisions,reward,risk,under_one,copies,single,forced_single,support_mean,cross_batch -AutoSize
$records | Where-Object { $_.kind -eq 'dev' } | Sort-Object seed,update |
    Format-Table seed,update,risk,severe,under_one,finished,observed_s,weighted_s,peak_pending -AutoSize
```

各批决策数见 decisions。risk 和 under_one 为次数。copies 是实际平均总份数，single 是每图只有一份的平均阶段数，forced_single 是每图只有一个可选位置的平均阶段数，support_mean 是每图可选边总数的平均值，cross_batch 是从上一批延续的轨迹条数。新奖励通常为负，越大越好。不可和 150 的奖励数值直接比较。

## 验收与回传

训练完成后自动复算并写入 audit.json。state 为 done 表示训练与评价完成，仍需确认审计文件及判定。若只需复算，执行 `python -B -m training.deployment audit`。此操作不加载权重、不启动仿真。中断后不要再次训练。沿用上面设置的 $run，读取结果和打包。

```powershell
& {
    $ErrorActionPreference = 'Stop'
    $m = Get-Content (Join-Path $run.FullName 'status.json') -Raw | ConvertFrom-Json
    if ($m.state -ne 'done') { throw 'Run incomplete.' }
    $audit = Get-Content (Join-Path $run.FullName 'audit.json') -Raw | ConvertFrom-Json
    $audit.conclusion
    $m.assessment | ConvertTo-Json -Depth 10
    $m.sampling | ConvertTo-Json -Depth 10
    $m.ablation | ConvertTo-Json -Depth 10
    $zip = Join-Path $run.Parent.FullName ("REBUILD153-results-" + $run.Name + ".zip")
    Compress-Archive -LiteralPath $run.FullName -DestinationPath $zip -CompressionLevel Optimal
    Get-FileHash -LiteralPath $zip -Algorithm SHA256
    Write-Output $zip
}
```

每次实际调用只输出一张图。若要单独推理，仅 predict 读取本次终版模型，输入 NPZ 提供 obs、valid、frame，示例为 `python -B -m training.deployment predict --run "$($run.FullName)" --seed 148101 --draw 0 --input observation.npz`。draw 指随机键。固定键可复现，不能试跑多张图后择优。

## 预算与独立性

- 原始配置两组随机初始化，8 路，每组 256 批。每 8 批其中 1 批为 3 期，其余 4 期，每组 7,936 个新决策。保持 150 的开发和两周场景，训练首个种子相同。停算会重置该路，训练中不主张逐期配对。更新后检查点为 1、4、8、16、32、64、96、128、192、256，另测初始化。无最佳版本筛选。
- 最多训练 15,872 次推进、训练结清 240 次、观察库核验 8 次、开发 704 次、两周 5,472 次、四期预测通道开关 128 次、额外首期重复 368 次，总计 22,792 次。额外首期检验复用四期启用组的首次调用。8 个新场景各抽 8 次，每个初始化分别对比未训练、末轮和只关闭位置打分的流量输入。不得将 64 次抽样视为 64 个独立场景。
- 单次上限 22,800 次推进、512 次更新，CPU 使用 8 个工作线程。5 小时在提交下一组推进前检查，已提交的任务可能跨过时限。日志追加前按 900 MB 留出余量，结果预算 1 GB。实际远端速度未经验证。
- 模型的参数、目标和动作分布已经变更。原始 150 只作为历史证据，153 不能续训。对照未单独识别每一项改动的因果效果。

## 回传轨迹复算

在本机原项目根目录执行以下 PowerShell。仅核验指定回传包，调用与主入口相同的离线审计函数。不会解压、加载模型或执行仿真。使用 Python 3.11，保留断言。JSON 中 same_nodes、same_size 的 1 表示单副本，under_one 的 1 表示完整走满首期且分摊低于一秒。箭头从初始化指向末轮。

```powershell
@'
import hashlib
import json
import zipfile
from collections import Counter
from pathlib import Path
from statistics import mean, median

from training.flow_checks import audit
from training.rollout import unpack

root = Path("runs/results/REBUILD153")
src = root / "REBUILD153-results-20261223-221629.zip"
sha = hashlib.sha256(src.read_bytes()).hexdigest()
assert sha == "b307bf737ceed96f50f15771874ad87f1a4a5707f03dba73435199b184ea8b5a"
result = {"zip_sha256": sha}
budget = 4436208000


def analyse(read, seed):
    completed = []
    lanes = [[] for _ in range(8)]
    errors, boundary = [], []
    for update in range(1, 257):
        log = read(f"{seed}-train-{update:04}")
        for step in log["transitions"]:
            for lane, r in enumerate(step):
                episode = lanes[lane]
                assert r["period"] == len(episode) + 1
                if episode:
                    p = episode[-1]
                    assert p["seed"] == r["seed"]
                    bootstrap = p["value_target"] - p["reward"]
                    if "previous_advantage_delta" in r:
                        expected = 0.95 * (r["value_target"] - bootstrap)
                        boundary.append(abs(expected - r["previous_advantage_delta"]))
                    else:
                        errors.append(abs(bootstrap - r["value"] - 0.95 * r["advantage"]))
                episode.append(r)
                if r["terminal"]:
                    errors.append(abs(r["value_target"] - r["reward"]))
                    first = episode[0]
                    assert r["reason"] == 2 and not r["settled"]
                    g = sum(x["reward"] for x in episode)
                    assert abs(g + 1 + sum(x["delta"] for x in episode) / budget) < 1e-9
                    completed.append(dict(update=update, length=len(episode), G=g,
                                          first_A=first["advantage"], first_V=first["value"]))
                    lanes[lane] = []
    assert max(boundary + errors) < 1e-6
    summary = dict(episodes=len(completed), censored=sum(bool(e) for e in lanes),
                   censored_steps=sum(map(len, lanes)), longest=max(e["length"] for e in completed),
                   crossings=len(boundary), error=max(errors), boundary_error=max(boundary))
    blocks = []
    for last in range(64, 257, 64):
        group = [e for e in completed if last-64 < e["update"] <= last]
        one = [e for e in group if e["length"] == 1]
        more = [e for e in group if e["length"] > 1]
        blocks.append(dict(end=last, n=len(group), mean_length=mean(e["length"] for e in group),
                           G=mean(e["G"] for e in group), first_stop=len(one),
                           first_G=mean(e["G"] for e in one), later_G=mean(e["G"] for e in more),
                           first_V=mean(e["first_V"] for e in one),
                           first_A=mean(e["first_A"] for e in one),
                           positive=sum(e["first_A"] > 0 for e in one)))
    summary["blocks"] = blocks
    arms = read(f"{seed}-probes")["arms"]
    matrix, counts, same, quality = Counter(), Counter(), Counter(), Counter()
    for a, b in zip(arms["initial"], arms["final"], strict=True):
        assert (a["rep"], a["seed"]) == (b["rep"], b["seed"])
        quality[tuple(r["status"] == "window" and r["sum_s"] < 1 for r in (a,b))] += 1
        x, y = a["steps"][0], b["steps"][0]
        left, right = unpack(x["domain"]), unpack(y["domain"])
        for j, (i, k) in enumerate(zip(x["copies"], y["copies"], strict=True)):
            if x["support"][j] == y["support"][j] >= 2:
                counts[i == 1, k == 1] += 1
                if (left[j] == right[j]).all():
                    same[i == 1, k == 1] += 1
                    matrix[j] += 1
    summary["stages_with_matches"] = len(matrix)
    for key, table in (("same_size", counts), ("same_nodes", same), ("under_one", quality)):
        summary[key] = {f"{i}->{j}": table[bool(i),bool(j)] for i in (0,1) for j in (0,1)}
    held = [read(f"{seed}-holdout-{k:04}")["rows"] for k in (0,256)]
    for k, rows in zip(("initial", "final"), held):
        assert all(r["reason"] == 2 for r in rows)
        summary[k] = dict(mean_hours=mean(r["seconds"] for r in rows)/3600,
                          median_hours=median(r["seconds"] for r in rows)/3600,
                          G=mean(-1-r["area"]/budget for r in rows))
    summary["earlier"] = sum(y["seconds"] < x["seconds"] for x,y in zip(*held))
    summary["earlier_and_higher_G"] = sum(y["seconds"] < x["seconds"] and y["area"] < x["area"]
                                           for x,y in zip(*held))
    return summary


with zipfile.ZipFile(src) as z:
    assert z.testzip() is None
    run = zipfile.Path(z, "run-20261223-193544-7f6bb5/")
    def read(name):
        return json.loads((run / (name + ".json")).read_bytes())
    meta = read("status")
    version = meta["version"]
    assert all(hashlib.sha256(Path(f).read_bytes()).hexdigest() == d for f,d in version["source"].items())
    assert audit(run,meta) == read("audit")
    result.update(commit=version["commit"], calls=meta["calls"])
    for s in meta["config"]["seeds"]:
        result[str(s)] = analyse(read, s)
out = root / "run-20261223-193544-7f6bb5-review.json"
out.write_text(json.dumps(result, indent=2), encoding="utf-8")
print(out)
'@ | python -B -
```
