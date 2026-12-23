# REBUILD154 Windows 从零训练与核验

[源码和测试 98e2e6996e13dda22ec17501bc702254f0ea8c66](https://github.com/makaka233/edge_full_joint/tree/98e2e6996e13dda22ec17501bc702254f0ea8c66) · [交接报告](AI_RESEARCH_REVIEW.md)

## 远端启动一次

适用于原 Windows x64 项目和 Python 3.11、Torch 2.11、NumPy 2.4、Git 环境。先确认其他版本已结束。下面一段在同一项目目录取回 GitHub 分支并核对已验证代码，执行零推进预检和单元测试，全部通过后才后台启动。不要反复执行或重启中断任务。后台运行期间保持 Windows 会话登录。不要在训练过程中切换仓库版本。

```powershell
& {
    $ErrorActionPreference = 'Stop'
    $root = 'E:\HQS\edge_full_joint'
    Set-Location $root
    $dirty = git status --porcelain --untracked-files=no
    if ($LASTEXITCODE -ne 0 -or $dirty) { throw 'Check tracked changes.' }
    $out = Join-Path $root 'runs\results\REBUILD154'
    if (Get-ChildItem $out -Directory -Filter 'run-*' -ErrorAction SilentlyContinue) {
        throw 'Existing 154 run. No restart.'
    }
    git fetch origin refs/heads/rebuild/REBUILD154
    if ($LASTEXITCODE -ne 0) { throw 'Fetch failed. Stop.' }
    $target = git rev-parse --verify FETCH_HEAD
    if ($LASTEXITCODE -ne 0) { throw 'No commit.' }
    $source = '98e2e6996e13dda22ec17501bc702254f0ea8c66'
    git merge-base --is-ancestor $source $target
    if ($LASTEXITCODE -ne 0) { throw 'Unexpected version.' }
    git diff --quiet $source $target -- agents configs training tests simulation
    if ($LASTEXITCODE -ne 0) { throw 'Unverified source changes.' }
    git switch --detach $target
    if ($LASTEXITCODE -ne 0) { throw 'Checkout failed.' }
    git log -1 --oneline
    $env:OMP_NUM_THREADS='1'
    $env:MKL_NUM_THREADS='1'
    $env:OPENBLAS_NUM_THREADS='1'
    $env:PYTHONIOENCODING='utf-8'
    $exe = (Get-Command python -CommandType Application | Select-Object -First 1).Source
    & $exe -B -m training.deployment check
    if ($LASTEXITCODE -ne 0) { throw 'Preflight failed.' }
    & $exe -B -m unittest discover -s tests -v
    if ($LASTEXITCODE -ne 0) { throw 'Tests failed.' }
    New-Item -ItemType Directory -Force -Path $out | Out-Null
    $stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
    $job = Start-Process -FilePath $exe -WorkingDirectory $root -WindowStyle Hidden -PassThru `
        -ArgumentList @('-B','-u','-m','training.deployment','train') `
        -RedirectStandardOutput "$out\$stamp.log" -RedirectStandardError "$out\$stamp.err"
    Write-Output "PID $($job.Id)   $out\$stamp.log   $out\$stamp.err"
    Start-Sleep -Seconds 12
    if ($job.HasExited) {
        Get-Content "$out\$stamp.err" -Tail 40
        throw 'Exited. Inspect logs. No restart.'
    }
    & $exe -B -m training.deployment status
}
```

## 进度和结果

在新 PowerShell 窗口可反复读取。初始阶段尚无 metrics.jsonl 属正常现象。remaining_s 是剩余预算。auditing 表示尚未完成复算。done 只说明执行结束，需结合 conclusion、assessment 和 comparison150 判断。

```powershell
Set-Location 'E:\HQS\edge_full_joint'
$m = python -B -m training.deployment status | ConvertFrom-Json
$m | Select-Object state,current,calls,elapsed,remaining_s,error,conclusion
$m.updates_by_seed
$run = Get-ChildItem '.\runs\results\REBUILD154' -Directory -Filter 'run-*' |
    Sort-Object Name -Descending | Select-Object -First 1
if ($run -and (Test-Path (Join-Path $run.FullName 'metrics.jsonl'))) {
    $records = Get-Content (Join-Path $run.FullName 'metrics.jsonl') | ForEach-Object { $_ | ConvertFrom-Json }
    $records | Where-Object { $_.kind -eq 'train' } | Select-Object -Last 16 |
        Format-Table seed,update,reward,copies,single,forced_single,risk,under_one,positive_stop_advantages -AutoSize
    $records | Where-Object { $_.kind -eq 'dev' } | Sort-Object seed,update |
        Format-Table seed,update,risk,severe,finished,under_one,weighted_s,peak_pending -AutoSize
}
if ($m.state -eq 'done') {
    $m.assessment | ConvertTo-Json -Depth 10
    $m.comparison150 | ConvertTo-Json -Depth 10
    $m.sampling | ConvertTo-Json -Depth 10
    $m.ablation | ConvertTo-Json -Depth 10
}
```

完成后沿用上面的 $run 打包。计算机会保留原目录。若中断，保留状态和错误记录，禁止续训。

```powershell
& {
    $ErrorActionPreference = 'Stop'
    $status = Get-Content (Join-Path $run.FullName 'status.json') -Raw | ConvertFrom-Json
    if ($status.state -ne 'done') { throw 'Incomplete.' }
    $audit = Get-Content (Join-Path $run.FullName 'audit.json') -Raw | ConvertFrom-Json
    $audit.conclusion
    $zip = Join-Path $run.Parent.FullName ("REBUILD154-results-" + $run.Name + ".zip")
    Compress-Archive -LiteralPath $run.FullName -DestinationPath $zip
    Get-FileHash -LiteralPath $zip -Algorithm SHA256
}
```

## 范围和判读

两组均随机初始化，无预训练、续训、已有权重或专家图。每组 256 批，8 路连续轨迹，每 8 批的最后一批为 3 步，其余为 4 步。训练决策 15,872，计入尾期、复核、开发、两周及独立抽样后计划最多 22,792 次推进。上限 22,800 次、512 次参数更新、5 小时、8 路和 1 GB。时间在提交下一组任务前检查，已提交工作可能稍晚结束。实际速度未经远端实测。新增概率核对只增加网络计算。两周开发对照保留历史种子，新首期场景为 154300001 到 154300008，各重复 8 次。

训练 reward 为当期平均正效用，risk、under_one 为当批次数，positive_stop_advantages 为停算当期出现正数量或选址优势的个数。出现正值会在更新前抛错。每 16 批 audit.json 汇总 credit。conditional_s 和 weighted_s 只描述对应窗口内筛选出的样本。独立抽样、开发场景、两周结清须分开阅读。原主入口 audit 可对已完成运行再次复算，predict 仅加载本次末轮推理模型。

## 复算历史样本

本段只用于已有两个原始包的本地仓库。无需服务器重算，文件名各自应只匹配一个包。不会运行仿真或接触权重。历史记录中按真实终止点切分，尾部未结束的训练片段不计入平均轨迹回报。

```powershell
@'
import json,zipfile,hashlib
from pathlib import Path
from statistics import mean
from training.learning import reward
from training.deployment_feedback import NOMINAL
base=Path("runs/results")
out=base/"REBUILD154"
out.mkdir(exist_ok=True)
gamma=json.loads(Path("configs/deployment.json").read_bytes())["gamma"]
results={}
for i in (150,153):
    path=next((base/f"REBUILD{i}").glob("REBUILD*-results-*.zip"))
    z=zipfile.ZipFile(path)
    idx={p.replace(chr(92),'/').split("/")[-1]:p for p in z.namelist()}
    def read(k):
        return json.loads(z.read(idx[k+'.json']))
    meta=read("status")
    assert meta['state']=='done'
    result=results[i]=dict(commit=meta["version"]["commit"],zip_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    for seed in meta["config"]["seeds"]:
        stats=result[seed]={}
        for name in ("dev","holdout"):
            groups=[]
            for u in (0,256):
                rows=read(f"{seed}-{name}-{u:04}")["rows"]
                scores=[]
                for row in rows:
                    steps=row["steps"]
                    g=0.
                    start=0.
                    for j,step in enumerate(steps[:168]):
                        f=(steps[-1] if j==167 else step)["risk"]
                        g+=gamma**j*reward(f["area"]-start,f["reason"])
                        start=f["area"]
                    scores.append(g)
                groups.append(scores)
            stats[name]=dict(before=mean(groups[0]),after=mean(groups[1]),higher=sum(x<y for x,y in zip(*groups)),lower=sum(x>y for x,y in zip(*groups)))
        lanes=[[] for _ in range(8)]
        blocks=[[] for _ in range(4)]
        stops=0
        for u in range(1,257):
            for step in read(f"{seed}-train-{u:04}")["transitions"]:
                for j,r in enumerate(step):
                    a=lanes[j]
                    assert len(a)+1==r["period"]
                    a.append(reward(r["delta"],r["risk"]))
                    if r["terminal"]:
                        g=sum(gamma**t*v for t,v in enumerate(a))
                        if r["risk"]:
                            assert (g==0)==(len(a)==1)
                            stops+=1
                        blocks[(u-1)//64].append((g,len(a)))
                        lanes[j]=[]
        stats.update(stops=stops,training=[dict(n=len(g),mean=mean(a for a,b in g),first=sum(b==1 for a,b in g)) for g in blocks])
        print(i,seed,stats)
(out/"archive-returns.json").write_bytes(json.dumps(results,indent=2).encode())
'@ | python -B -
```
