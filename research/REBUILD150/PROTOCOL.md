# REBUILD150 · Windows 运行与验收

[运行代码 ae161fc8a10580f2f94757cfdedb74d8c0ceedbc](https://github.com/makaka233/edge_full_joint/tree/ae161fc8a10580f2f94757cfdedb74d8c0ceedbc) · [交接说明](AI_RESEARCH_REVIEW.md) · [基础配置](../../configs/deployment.json) · [新增配置](../../configs/flow.json)

## 远端同步与启动

在 Windows x64 服务器上使用原来的 Python 3.11、PyTorch 2.11、NumPy 2.4 环境。计算在 CPU 进行。以下整段粘贴至 PowerShell。先核对远端引用、代码与预检，发生错误即退出。保留旧实验目录。服务器已有 REBUILD150 运行目录时，先查询状态。不会自动重跑。

```powershell
& {
    $ErrorActionPreference = 'Stop'
    Set-Location 'E:\HQS\edge_full_joint'
    $branch = 'refs/heads/rebuild/REBUILD150'
    git fetch origin $branch
    if ($LASTEXITCODE -ne 0) { throw 'Fetch failed. Do not use a stale FETCH_HEAD.' }
    $target = git rev-parse --verify FETCH_HEAD
    if ($LASTEXITCODE -ne 0) { throw 'Missing commit' }
    git merge-base --is-ancestor ae161fc8a10580f2f94757cfdedb74d8c0ceedbc $target
    if ($LASTEXITCODE -ne 0) { throw 'Unexpected source' }
    if (git status --porcelain --untracked-files=no) { throw 'Local tracked changes detected' }
    git switch --detach $target
    if ($LASTEXITCODE -ne 0) { throw 'Checkout failed' }
    git log -1 --oneline
    $env:OMP_NUM_THREADS='1'
    $env:MKL_NUM_THREADS='1'
    $env:OPENBLAS_NUM_THREADS='1'
    $env:PYTHONIOENCODING='utf-8'
    $out = Join-Path (Get-Location) 'runs\results\REBUILD150'
    New-Item -ItemType Directory -Force -Path $out | Out-Null
    if (Get-ChildItem -LiteralPath $out -Directory -Filter 'run-*') {
        python -B -m training.deployment status --flow
        throw 'Existing run. No restart.'
    }
    python -B -m training.deployment check --flow
    if ($LASTEXITCODE -ne 0) { throw 'Preflight failed' }
    $exe = (Get-Command python -CommandType Application | Select-Object -First 1).Source
    $stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
    $worker = Start-Process -FilePath $exe -WorkingDirectory (Get-Location).Path `
        -ArgumentList @('-B','-u','-m','training.deployment','train','--flow') `
        -WindowStyle Hidden -RedirectStandardOutput "$out\$stamp.log" `
        -RedirectStandardError "$out\$stamp.err" -PassThru
    Write-Output "PID $($worker.Id)   $out\$stamp.log   $out\$stamp.err"
    Start-Sleep -Seconds 10
    if ($worker.HasExited) {
        Get-Content -LiteralPath "$out\$stamp.err" -Tail 40
        throw 'Training exited. No restart.'
    }
    python -B -m training.deployment status --flow
}
```

上面已经启动训练时不要再执行 train。不带 `--flow` 的入口仍指向 REBUILD148。预检输出应包含 16 张相同初始图、8 个对照首帧和零仿真秒。同步和预检不读取历史模型。新分支包含原库、独立观察库和 [REBUILD148 验收摘要](../../tests/fixtures/edge/acceptance148.json)，无需安装 Zig 或传输旧运行目录。

## 查看与导出

```powershell
Set-Location 'E:\HQS\edge_full_joint'
python -B -m training.deployment status --flow
$run = Get-ChildItem '.\runs\results\REBUILD150' -Directory -Filter 'run-*' |
    Sort-Object Name -Descending | Select-Object -First 1
$m = Get-Content (Join-Path $run.FullName 'status.json') -Raw | ConvertFrom-Json
$m | Select-Object state,current,calls,elapsed,remaining_s,updates_by_seed,error
$records = Get-Content (Join-Path $run.FullName 'metrics.jsonl') | ForEach-Object { $_ | ConvertFrom-Json }
$records | Where-Object { $_.kind -eq 'train' } | Select-Object -Last 10 `
    seed,update,reward,risk,copies,traffic_loss,@{N='CPU_MAE';E={$_.traffic.cpu_shared_mae}},`
    @{N='Link_MAE';E={$_.traffic.link_shared_mae}},@{N='ControlGrad';E={$_.grad_by_head.control}}
$records | Where-Object { $_.kind -in @('dev','enabled','disabled') } |
    Format-Table seed,kind,update,risk,severe,finished,under_one,weighted_s,peak_pending
$m.assessment | ConvertTo-Json -Depth 10
$m.comparison148 | ConvertTo-Json -Depth 10
$m.ablation | ConvertTo-Json -Depth 10
```

`remaining_s` 是剩余预算。两个模型的更新分别记录在 `updates_by_seed`。状态为 done 时才能认为流程完成。若状态 stopped 或进程意外退出，保留状态和日志，不续训、不自动重启。运行完成后可在同一窗口打包该次结果。

```powershell
if ($m.state -eq 'done') {
    Compress-Archive -LiteralPath $run.FullName -DestinationPath (Join-Path $run.Parent.FullName ($run.Name + '.zip'))
}
```

推理从本次导出的终版读取权重，输入为决策前的 `obs`、`valid`、`frame` 三个 NPZ 数组。只有 predict 能加载权重。训练和独立检验均按相同概率分布采样。固定 draw 用于复现，线上重复调用时应使用独立随机键。

```powershell
python -B -m training.deployment predict --flow --run "$($run.FullName)" --seed 148101 --input observation.npz --draw 1
```

## 单次训练计划

- 使用相同场景种子范围、随机键生成规则、物理模型、固定调度、外部两小时调用、奖励和原有合法性约束。两组随机初始化 148101 和 148102，每组 256 次更新，各自有空 Adam 优化器。8 路并行，每批每路 4 次连续决策。风险终止时切换场景，未终止的环境延续。各模型因终止时间不同，后续训练样本并非逐条配对。
- 先在正式库做初始开发评价，两个种子各用前两个场景的至多前两期动作在观察库复核。输入、请求指纹、报告、风险、资源统计和矩阵须一致。派发、链路进入和共享计数须有效。任何校验异常即退出。观察库仅用于采集训练数据与上述核对，正式评价用 engine.dll。
- 原有网络学习率 0.0005，预测网络 0.004，动作修正网络 0.002。后两者为本次工程选择，尚无调参结果。每批只有一次联合 Adam 更新。预测模块梯度单独裁剪，动作修正与原策略一同裁剪，范数上限均为 1。预测器使用分离梯度的图网络表示，动作生成时停止梯度回到预测器。预测损失不会成为策略奖励或额外惩罚。
- 训练上限 512 次更新。总推进上限 22,800 次，CPU 工作线程 8 路，墙钟上限 18,000 秒，结果预算 1 GB。提交新推进前检查时间和调用总数，已提交的批次允许返回。分项写入前有 900 MB 保护线。真实用量受提前停算和结清影响，触及上限会保留已有结果并停止，不用缺失数据判定成功。
- 固定 8 个开发场景，初始及 1、4、8、16、32、64、96、128、192、256 次更新各走至多四期。只用末轮做验收，禁止按曲线选择最优版本。两周测试种子与 REBUILD148 相同，分别运行随机初始及末轮策略，最多 168 期并自然结清。初始重新随机构建并校验权重指纹，不加载模型。
- 额外 8 个新场景 150300001 至 150300008，每个末轮模型分别启用及关闭预测对动作的影响，各运行至多四期。相同权重、相同随机键和外生过程。只检验这条信息通道的即时贡献。关闭时保留其余参数，不能代替从零训练的独立基线。

## 观察库构建记录

随仓库交付的 observer.dll 为 Windows x64，SHA-256 为 `8c90ab2a5d4987d2a9210c7fc289df547caa4dc2f3d1f94d0403024ae45ee2dd`。从当前原生源码使用 Zig 0.13.0 构建。保留正式库的精确 CPU 记账、原始负载和结清期审计，仅额外启用派发和链路进入计数。没有改动 C++ 源码或替换原库。以下仅供审核编译选项，不属于服务器训练步骤。

```powershell
$flags = @('-std=c++17','-O2','-DREBUILD25_ACCEPTANCE','-DREBUILD29_ACCEPTANCE','-DREBUILD30_ACCEPTANCE',
    '-DREBUILD47_CAPACITY','-DREBUILD51_OPEN','-DREBUILD58','-DREBUILD60','-DREBUILD61',
    '-DREBUILD110','-DREBUILD111','-DREBUILD120_EXCEPTION','-DREBUILD121_AUDIT','-DREBUILD121_EXACT',
    '-DREBUILD129_LOAD','-DREBUILD130_TAIL','-DREBUILD95_AUDIT','-DREBUILD138_AUDIT')
zig c++ @flags -shared simulation/native/native_api.cpp -o runs/results/REBUILD150/observer-audit.dll
```

独立重编译的文件摘要可能因工具链和路径不同而不同。预检只接受随当前版本发布的库。
