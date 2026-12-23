# REBUILD152 · Windows 运行与验收

[源码和测试 b27d415e98af6952e0918192fc4bc1d9ab329072](https://github.com/makaka233/edge_full_joint/tree/b27d415e98af6952e0918192fc4bc1d9ab329072) · [交接](AI_RESEARCH_REVIEW.md)

在原 Windows x64 服务器使用 Git、Python 3.11、PyTorch 2.11、NumPy 2.4，使用 CPU。旧任务结束后再切换版本。下面是完整的 PowerShell 前台启动命令。保留此窗口，另开终端查询。不会自动停止旧任务或重启中断进程。

```powershell
& {
    $ErrorActionPreference = 'Stop'
    Set-Location 'E:\HQS\edge_full_joint'
    foreach ($version in 'REBUILD150','REBUILD151','REBUILD152') {
        $old = Get-ChildItem ".\runs\results\$version" -Directory -Filter 'run-*' -ErrorAction SilentlyContinue |
            Sort-Object Name -Descending | Select-Object -First 1
        if ($old) {
            $status = Get-Content (Join-Path $old.FullName 'status.json') -Raw | ConvertFrom-Json
            if ($status.state -eq 'running' -and (Get-Process -Id $status.pid -ErrorAction SilentlyContinue)) {
                throw "$version still running. No checkout."
            }
        }
    }
    $dirty = git status --porcelain --untracked-files=no
    if ($LASTEXITCODE -ne 0 -or $dirty) { throw 'Check repository and tracked changes.' }
    git fetch origin refs/heads/rebuild/REBUILD152
    if ($LASTEXITCODE -ne 0) { throw 'Fetch failed. Do not use stale FETCH_HEAD.' }
    $target = git rev-parse --verify FETCH_HEAD
    if ($LASTEXITCODE -ne 0) { throw 'No commit.' }
    $verified = 'b27d415e98af6952e0918192fc4bc1d9ab329072'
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
    python -B -u -m training.deployment train
    if ($LASTEXITCODE -ne 0) { throw 'Stopped. Check status. No restart.' }
    python -B -m training.deployment audit
    if ($LASTEXITCODE -ne 0) { throw 'Audit failed.' }
}
```

## 查看进展

```powershell
Set-Location 'E:\HQS\edge_full_joint'
python -B -m training.deployment status
$run = Get-ChildItem '.\runs\results\REBUILD152' -Directory -Filter 'run-*' |
    Sort-Object Name -Descending | Select-Object -First 1
$records = Get-Content (Join-Path $run.FullName 'metrics.jsonl') | ForEach-Object { $_ | ConvertFrom-Json }
$records | Where-Object { $_.kind -eq 'dev' } | Sort-Object seed,update |
    Format-Table seed,update,risk,severe,under_one,finished,observed_s,weighted_s,peak_pending -AutoSize
$records | Where-Object { $_.kind -eq 'train' } | Select-Object -Last 16 |
    Format-Table seed,update,decisions,reward,risk,copies,single,risk_loss,cross_batch,location_grad -AutoSize
```

训练完成后可重复执行 `python -B -m training.deployment audit`，只读原始记录，在原运行目录输出 `audit.json` 和 `curves.html`。不加载权重，不推进仿真。状态 `done` 只表示程序完成。`consistent` 只表示所核对的记录相符。

`observed_s` 是含停算期的已发生驻留总秒数除以到达数。`weighted_s` 限走满窗口的场景。两周最终时延要求全部 8 个场景自然结清。抽样在相同 8 个场景每处重复 8 次，不能当成 64 个独立环境。每点合并连续 16 批，包含失败期。请同时看固定场景和开发集检查点，不对曲线另做平滑。

## 预算

两组独立随机初始化，每组 256 批、8 条并行轨迹。为在最坏情况下留足结清和独立抽样预算，每 8 批的末批 3 期，其余 4 期。每组 7,936 次新决策。最多训练 15,872 次、结清 240 次、开发集 704 次、两周验收 5,472 次、额外对照 416 次，共 22,704 次，批准上限 22,800。最多 512 次更新，8 个工作线程。5 小时按每次提交前检查，已提交的原生调用结束后再检查。结果达到 900 MB 时停止追加下一批，保留 100 MB 余量。尚无远端耗时实测。

## 单次推理

只有推理可以读取本次终版权重。观测 NPZ 含 `obs`、`valid` 和 `frame`。用上面的运行目录执行 `python -B -m training.deployment predict --run "$($run.FullName)" --seed 148101 --input observation.npz`。返回单一确定性矩阵。

## 核对积压

在 audit.json 中读取 seeds → 初始化编号 → boundary。started_below 和 started_high 只按期初在途数是否达到引擎计数线分组。每组分出 stops、ended_high_without_stop、ended_below_without_stop。训练按相同方式在 windows 中每 16 批统计。两周 boundary 只统计有部署调用的期间。结束后的结清过程仍纳入两周时延与停算判定。训练记录的 predicted_risk 是动作前对将来停算概率的估计，risk 是这一步实际观测的停算。尚未结束的轨迹没有最终标签，不能把本期未停算当作负标签校准预测。
