# REBUILD158 Windows 研究原型复现

这是研究原型的复现步骤，不是已经推荐的正式长训练方案，也不是验收成功声明。训练配置中的训练、开发和末轮 test 都只观察 **4 个两小时周期**；另有独立 `evaluate-block` 尝试预注册的 168 周期任务。即使程序 `completed`、静态证书合法或奖励改善，也不能据此声称已通过两周运行、自然结清、持续承载或高维关系学习验收。

实际本地结果现已完成：两个最后模型在 30 条独立验收执行中全部首周期保护停算，见 [RESULTS_ANALYSIS.md](RESULTS_ANALYSIS.md)。当前模型不应作为已成功的正式训练方案；以下命令用于复核研究原型和失败证据，不是追加长训练的推荐。

服务器使用现有单一源码目录 `E:\HQS\edge_full_joint`。不要复制项目，不要恢复历史权重，不要接着中断任务继续训练，不要干预已经运行的远端训练。下面的同步步骤只适用于没有进程使用这一 checkout 的时候；发现已有进程时保留现状、等待其自然结束，不执行终止命令。

## 1. 指定分支与提交，同步前保留用户文件

发布分支：`rebuild/REBUILD158`。实验代码 SHA：`190b2ac35cc98bbf42a181fb539ea10a7e15183a`，与本地真实运行记录一致；运行文档及分析工具在后续文档提交中交付。禁止改成分支最新 HEAD 来绕过精确版本核验。

```powershell
$ErrorActionPreference = 'Stop'
$repo158 = 'E:\HQS\edge_full_joint'
$releaseBranch158 = 'rebuild/REBUILD158'
$releaseSha158 = '190b2ac35cc98bbf42a181fb539ea10a7e15183a'
if ($releaseSha158 -notmatch '^[0-9a-f]{40}$') { throw 'Fill the exact released SHA first.' }
Set-Location -LiteralPath $repo158

$active158 = @(Get-CimInstance Win32_Process |
    Where-Object { $_.Name -in @('python.exe','pythonw.exe') -and
                   $_.CommandLine -match 'training\.deployment|edge_full_joint' })
if ($active158.Count) {
    $active158 | Select-Object ProcessId,Name,CreationDate
    throw 'Existing research processes found. Preserve them and do not switch this checkout.'
}
$dirty158 = @(git status --porcelain=v1 --untracked-files=all)
if ($LASTEXITCODE -ne 0) { throw 'Cannot inspect Git status.' }
if ($dirty158.Count) {
    $dirty158
    throw 'Working tree has user changes/files. Preserve them before switching; no reset, clean, or force is used.'
}
git fetch origin "refs/heads/$releaseBranch158"
if ($LASTEXITCODE -ne 0) { throw 'Fetch failed.' }
git cat-file -e "$releaseSha158^{commit}"
if ($LASTEXITCODE -ne 0) { throw 'Exact release commit is unavailable.' }
git merge-base --is-ancestor $releaseSha158 FETCH_HEAD
if ($LASTEXITCODE -ne 0) { throw 'Release SHA is not on the fetched release branch.' }
git switch --detach $releaseSha158
if ($LASTEXITCODE -ne 0) { throw 'Switch failed. Preserve the checkout; do not force it.' }
if ((git rev-parse HEAD).Trim() -ne $releaseSha158) { throw 'HEAD mismatch.' }
if (git status --porcelain=v1 --untracked-files=all) { throw 'Checkout changed unexpectedly.' }
```

这里不执行 `git reset --hard`、`git clean`、强制切换、stash、文件移动或删除。已有忽略的 `runs/` 证据继续保留；未跟踪的用户文件也不会被自动处置。

## 2. Python、依赖、引擎与测试核验

本地实测环境为 Python 3.11.7、64 位、`torch==2.11.0+cpu`、`numpy==2.4.6`、`matplotlib==3.11.1`；最小依赖记录在 `requirements-research.txt`。这是实际环境记录，不等于已经在全新服务器验证过下载安装。新环境安装失败时停止，不能自动换版本或下载其他引擎。

现有本地全局环境的 `pip check` **没有通过**：`torchvision 0.28.0+cu130` 要求 `torch==2.13.0`，而当前 torch 的包元数据版本为 2.11.0。项目未导入 torchvision，本轮未修改用户全局环境。脚本记录这一已知冲突；任何其他依赖冲突都停止。下面先选用服务器已有的 Python；如需独立环境，可在本节末尾按说明创建一次共享 `.venv` 后重新选择解释器。

```powershell
$python158 = (Get-Command python -CommandType Application | Select-Object -First 1).Source
$round158 = Join-Path $repo158 'runs\results\REBUILD158'
New-Item -ItemType Directory -Force -Path $round158 | Out-Null
$checkTag158 = Get-Date -Format 'yyyyMMdd-HHmmss-fff'
$checkDir158 = Join-Path $round158 "preflight-$checkTag158"
New-Item -ItemType Directory -Path $checkDir158 | Out-Null
if (-not (Test-Path -LiteralPath 'requirements-research.txt')) { throw 'Release dependency record missing.' }
Get-Content -LiteralPath 'requirements-research.txt'

& $python158 -B -c "import sys,struct,torch,numpy,matplotlib; print(sys.executable); print(sys.version); print(torch.__version__,numpy.__version__,matplotlib.__version__); assert sys.version_info[:3]==(3,11,7) and struct.calcsize('P')==8; assert (str(torch.__version__),numpy.__version__,matplotlib.__version__)==('2.11.0+cpu','2.4.6','3.11.1'); assert __debug__" *> (Join-Path $checkDir158 'versions.log')
if ($LASTEXITCODE -ne 0) { throw 'Interpreter/dependency version mismatch. Inspect versions.log.' }
Get-Content -LiteralPath (Join-Path $checkDir158 'versions.log')
& $python158 -B -m pip check *> (Join-Path $checkDir158 'pip-check.log')
$pipExit158 = $LASTEXITCODE
$pipText158 = (Get-Content -LiteralPath (Join-Path $checkDir158 'pip-check.log') -Raw).Trim()
$pipText158
if ($pipExit158 -ne 0) {
    if ($pipText158 -ne 'torchvision 0.28.0+cu130 has requirement torch==2.13.0, but you have torch 2.11.0.') {
        throw 'Additional dependency conflict. Stop and inspect the environment.'
    }
    Write-Warning 'Known unrelated torchvision conflict recorded; pip check is NOT passing.'
}

$config158 = Get-Content -LiteralPath 'configs\deployment158.json' -Raw -Encoding UTF8 | ConvertFrom-Json
$engine158 = (Get-FileHash -LiteralPath 'tests\fixtures\edge\engine.dll' -Algorithm SHA256).Hash.ToLowerInvariant()
if ($engine158 -ne 'df31ab2ccf30741a4758a125cf51e96f34af745c1654aa848efd7647b154aa72' -or
    $engine158 -ne $config158.engine_sha256) { throw 'Simulation engine SHA mismatch.' }
$engine158 | Set-Content -LiteralPath (Join-Path $checkDir158 'engine-sha256.txt') -Encoding ASCII
$releaseSha158 | Set-Content -LiteralPath (Join-Path $checkDir158 'commit.txt') -Encoding ASCII
& $python158 -B -c "import json; from pathlib import Path; from training.deployment import setup; cfg=json.loads(Path('configs/deployment158.json').read_bytes()); assert cfg['experiment']=='REBUILD158'; dll,catalog,routes=setup(cfg); print('Engine loaded, catalog:',catalog.stages.shape,'routes:',routes.shape)" *> (Join-Path $checkDir158 'engine-load.log')
if ($LASTEXITCODE -ne 0) { throw 'Engine load/catalog check failed.' }

& $python158 -B -c "import unittest; suite=unittest.defaultTestLoader.discover('tests'); count=suite.countTestCases(); print('Discovered tests:',count); assert count==77" *> (Join-Path $checkDir158 'test-count.log')
if ($LASTEXITCODE -ne 0) { throw 'Test inventory incomplete.' }
& $python158 -B -c "import unittest,sys; suite=unittest.defaultTestLoader.discover('tests'); result=unittest.TextTestRunner(stream=sys.stdout,verbosity=2).run(suite); sys.exit(not result.wasSuccessful())" *> (Join-Path $checkDir158 'tests.log')
$testExit158 = $LASTEXITCODE
Get-Content -LiteralPath (Join-Path $checkDir158 'tests.log') -Tail 12
if ($testExit158 -ne 0) { throw 'Tests failed; do not launch training.' }
if (-not (Select-String -LiteralPath (Join-Path $checkDir158 'tests.log') -Pattern 'test_actual_constraint_learning')) {
    throw 'REBUILD158 analytic-credit tests did not run.'
}
```

该代码 SHA 本地完整测试为 77 项通过，覆盖原有 68 项基线及 158 新增的实际动作违反量、条件梯度、控制变量、跨周期非法样本保留等检查。服务器仍须独立执行并保存真实日志；测试通过只说明对应实现检查通过，不证明训练有效。测试运行器显式写 stdout，避免 PowerShell 5.1 在 `ErrorActionPreference=Stop` 下把 unittest 默认 stderr 的正常测试输出误判为 `NativeCommandError`；真实失败仍通过退出码停止。不要使用主入口旧的 `check/train/audit` 命令冒充 158 检查，它们仍关联历史实验。

仅在确实需要新 Python 环境时使用以下安装步骤：`.venv` 是整个 checkout 共用的环境，不是每轮复制项目。执行前仍须确认没有既有进程使用 checkout；不覆盖已经存在的 `.venv`。

```powershell
if (Test-Path -LiteralPath '.venv') { throw 'Shared .venv already exists; inspect it instead of recreating it.' }
& $python158 -m venv .venv
if ($LASTEXITCODE -ne 0) { throw 'Environment creation failed.' }
$python158 = (Resolve-Path -LiteralPath '.venv\Scripts\python.exe').Path
& $python158 -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-research.txt
if ($LASTEXITCODE -ne 0) { throw 'Pinned installation failed; do not substitute versions.' }
```

安装后重新执行本节的版本、pip、引擎及完整测试核验，使用 `.venv\Scripts\python.exe` 的绝对路径作为 `$python158`，不要重新赋回全局解释器。若基础 Python 不是 3.11.7，先提供匹配解释器；venv 不会改变 Python 版本。

## 3. 从零后台启动，一次新任务一个新结果目录

确认当前没有其他训练使用 checkout。训练启动后到进程结束前，不切换 Git 分支、不编辑源码或配置、不安装依赖。本轮参数来自已经核验的 `configs/deployment158.json`，不临时增加时长来掩盖失败。

```powershell
if ((git rev-parse HEAD).Trim() -ne $releaseSha158) { throw 'Release changed.' }
if (git status --porcelain=v1 --untracked-files=all) { throw 'Source is dirty.' }
$stamp158 = Get-Date -Format 'yyyyMMdd-HHmmss'
$nonce158 = [guid]::NewGuid().ToString('N').Substring(0,8)
$runRel158 = "runs/results/REBUILD158/run-$stamp158-$nonce158"
$run158 = Join-Path $repo158 $runRel158
if (Test-Path -LiteralPath $run158) { throw 'Run directory must not already exist.' }
$stdout158 = "$run158.stdout.log"
$stderr158 = "$run158.stderr.log"
$launch158 = "$run158.launch.json"
$env:PYTHONIOENCODING = 'utf-8'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$worker158 = Start-Process -FilePath $python158 -WorkingDirectory $repo158 -WindowStyle Hidden -PassThru `
    -ArgumentList @('-B','-u','-m','training.deployment','train-block','--config','configs/deployment158.json','--run',$runRel158) `
    -RedirectStandardOutput $stdout158 -RedirectStandardError $stderr158
[ordered]@{ pid=$worker158.Id; launched=(Get-Date).ToString('o'); run=$run158; python=$python158;
    commit=$releaseSha158; stdout=$stdout158; stderr=$stderr158; preflight=$checkDir158 } |
    ConvertTo-Json | Set-Content -LiteralPath $launch158 -Encoding UTF8
Get-Content -LiteralPath $launch158
```

不要提前创建 `$run158`：主入口要求它不存在，并以 `exist_ok=False` 创建。只有结果父目录及独立日志先存在。每次调用都会创建新模型、新优化器并记录初始化指纹；没有 resume 参数，不传入任何历史 `.pt` 文件。中断之后保留整个失败目录，若另行决定再做实验，重新产生新目录并重新随机初始化，不能称为旧任务续训。

## 4. 查询进度、训练数据与固定开发集

新 PowerShell 会话中，先按已打印的完整路径恢复变量，不自动选“最新目录”，以免混淆其他任务。

```powershell
Set-Location -LiteralPath 'E:\HQS\edge_full_joint'
$launch158 = 'E:\HQS\edge_full_joint\runs\results\REBUILD158\<本次run名称>.launch.json'
$started158 = Get-Content -LiteralPath $launch158 -Raw -Encoding UTF8 | ConvertFrom-Json
$run158 = $started158.run
$python158 = $started158.python
$stdout158 = $started158.stdout
$stderr158 = $started158.stderr
$checkDir158 = $started158.preflight
Get-Process -Id $started158.pid -ErrorAction SilentlyContinue | Select-Object Id,StartTime,CPU,WorkingSet64
Get-Content -LiteralPath $stdout158 -Tail 12
Get-Content -LiteralPath $stderr158 -Tail 20
if (Test-Path -LiteralPath (Join-Path $run158 'status.json')) {
    & $python158 -B -m training.deployment status-block --config configs/deployment158.json --run $run158
}
if (Test-Path -LiteralPath (Join-Path $run158 'metrics.jsonl')) {
    $metrics158 = Get-Content -LiteralPath (Join-Path $run158 'metrics.jsonl') -Encoding UTF8 |
        ForEach-Object { $_ | ConvertFrom-Json }
    $metrics158 | Where-Object kind -eq 'train' | Select-Object -Last 8 |
        Select-Object seed,update,reward,mean_copies,illegal,risk,executed_calls,decisions,history_decisions,certificate
    $metrics158 | Where-Object kind -eq 'dev' |
        Select-Object seed,stage,update,illegal,risk,pending,observed_residence_per_arrival_s,certificate
}
```

状态文件短暂不存在可能是初始化尚未完成；应检查 stderr，不创建替代状态。PID 可能被系统复用，应同时核对启动时间与状态文件；不凭 PID 存在就宣布任务仍正常。读取正在追加的 `metrics.jsonl` 若遇到未写完的一行，稍后重读，不截断或删掉它。

观察 `calls`、`engine_feedback_updates`、`history_decisions`，不能把大量非法代价更新当成实际多周期物理学习。`hard_copies` 仅是可选端点的阈值位数，未加入 categorical base；完整动作数量必须从 `proposal_packed` 重算。

## 5. 完成、异常与趋势分析

完成后读取状态及完整日志，再做分析。`state=completed` 表示预设程序流程完成，`research_goal` 不是成功验收标记；证书合法也只证明合法性。`stopped`、`error`、预算耗尽、未知成本、DLL 异常或非有限梯度均保留为失败证据，不重启同一目录，不删样本，不挑最好 checkpoint。

**训练进程结束之后**才切换到评估/分析提交 `6c1df16f4825f0987df2139b7e31b5a40d801301`。该提交新增评估入口与分析口径，训练过程 `block_run` 未改；本次已完成训练的真实代码 SHA 仍为 `190b2ac35cc98bbf42a181fb539ea10a7e15183a`，不能回写成评估 SHA。评估版本本地完整 86 项测试通过，包含 9 项新增评估测试；服务器仍须核验。

```powershell
$status158 = Get-Content -LiteralPath (Join-Path $run158 'status.json') -Raw -Encoding UTF8 | ConvertFrom-Json
$status158 | Select-Object state,error,calls,policy_updates,engine_feedback_updates,elapsed,research_goal
Select-String -LiteralPath $stderr158 -Pattern 'Traceback|Error|Exception|nonfinite|budget|unknown cost'
if ($status158.state -eq 'running') { throw 'Wait for this process to finish; do not alter or stop existing training.' }
$active158 = @(Get-CimInstance Win32_Process |
    Where-Object { $_.Name -in @('python.exe','pythonw.exe') -and
                   $_.CommandLine -match 'training\.deployment|edge_full_joint' })
if ($active158.Count) { throw 'A research process still uses this checkout. Preserve it; do not switch.' }
if (git status --porcelain=v1 --untracked-files=all) { throw 'Preserve user changes before switching.' }
$evaluationSha158 = '6c1df16f4825f0987df2139b7e31b5a40d801301'
git fetch origin refs/heads/rebuild/REBUILD158
if ($LASTEXITCODE -ne 0) { throw 'Evaluation version fetch failed.' }
git cat-file -e "$evaluationSha158^{commit}"
if ($LASTEXITCODE -ne 0) { throw 'Exact evaluation commit missing.' }
git merge-base --is-ancestor $evaluationSha158 FETCH_HEAD
if ($LASTEXITCODE -ne 0) { throw 'Evaluation SHA is not on the release branch.' }
git switch --detach $evaluationSha158
if ($LASTEXITCODE -ne 0) { throw 'Evaluation version switch failed; do not force.' }
if ((git rev-parse HEAD).Trim() -ne $evaluationSha158) { throw 'Evaluation version mismatch.' }
if ((Get-FileHash -LiteralPath 'tests\fixtures\edge\engine.dll' -Algorithm SHA256).Hash.ToLowerInvariant() -ne
    'df31ab2ccf30741a4758a125cf51e96f34af745c1654aa848efd7647b154aa72') { throw 'Engine changed.' }
$evaluationSha158 | Set-Content -LiteralPath (Join-Path $checkDir158 'evaluation-commit.txt') -Encoding ASCII
& $python158 -B -c "import unittest; suite=unittest.defaultTestLoader.discover('tests'); count=suite.countTestCases(); print('Discovered tests:',count); assert count==86" *> (Join-Path $checkDir158 'evaluation-test-count.log')
if ($LASTEXITCODE -ne 0) { throw 'Evaluation test inventory incomplete.' }
& $python158 -B -c "import unittest,sys; suite=unittest.defaultTestLoader.discover('tests'); result=unittest.TextTestRunner(stream=sys.stdout,verbosity=2).run(suite); sys.exit(not result.wasSuccessful())" *> (Join-Path $checkDir158 'evaluation-tests.log')
if ($LASTEXITCODE -ne 0) { throw 'Evaluation version tests failed.' }
& $python158 -B research/REBUILD156/analyze.py --run $run158
if ($LASTEXITCODE -ne 0) { throw 'Evidence analysis failed; preserve raw files.' }
Get-Content -LiteralPath (Join-Path $run158 'analysis.json') -TotalCount 35
Get-ChildItem -LiteralPath $run158 -Filter '*.png' | Select-Object Name,Length
```

分析脚本位于既有研究工具目录，读取本次目录，不继承旧模型；它生成原始 Reward、完整提案 K、非法与停算比例、固定开发驻留量趋势及最终权重静态分析。它包含非法/停算样本、不平滑、不选择最好部署。`observed_residence_per_arrival_s` 是停止时已经发生的驻留量/已到达请求数，包含未完成年龄，但不是所有请求自然结清后的真实 E2E。零到达保留 `null`。

本训练配置最终 test 也只有 4 周期。下一节是独立的 168 周期验收尝试；运行命令不能预先提供“已经通过”的结论。更大规模的可靠性、时延分布及数量/位置/高维状态贡献检验仍须分别给出证据，不能只修改时域数字便宣布完成。

## 6. 尝试预注册的 168 周期验收

使用 [FINAL_EVALUATION_PROTOCOL.md](FINAL_EVALUATION_PROTOCOL.md) 和 `configs/evaluation158.json`：两个固定最后模型各在 8 个未见场景上运行 draw0，另对第一个场景运行 draw1–7，连同已执行的 draw0 构成同一初始状态的 8 次抽样。每模型 15 条不重复轨迹，总计 30 条；不筛选动作、不挑 checkpoint、不反馈训练。每条最多 168 周期及 3 次保持最后矩阵的结清调用。5200 次调用和 1200 秒预算不会变成删积压或修改物理的理由；预算耗尽时未观察的轨迹仍是未观察，不能填成成功。

只在训练 `completed`、两组最后权重可核验且当前为上节评估 SHA 时执行。入口还会核验固定训练提交、权重 SHA、参数指纹、物理资源及静态合法证书。证书失败的模型记录为无验收资格，不换成早期权重。

```powershell
$status158 = Get-Content -LiteralPath (Join-Path $run158 'status.json') -Raw -Encoding UTF8 | ConvertFrom-Json
if ($status158.state -ne 'completed') { throw 'Training incomplete; retain failure evidence and do not evaluate replacement weights.' }
if ((git rev-parse HEAD).Trim() -ne '6c1df16f4825f0987df2139b7e31b5a40d801301') { throw 'Wrong evaluation version.' }
if (git status --porcelain=v1 --untracked-files=all) { throw 'Evaluation source is dirty.' }
$acceptance158 = Join-Path $run158 'acceptance-new'
if (Test-Path -LiteralPath $acceptance158) { throw 'Acceptance already exists. Inspect it; do not delete, overwrite, or retry.' }
$acceptanceOut158 = Join-Path $run158 'acceptance.stdout.log'
$acceptanceErr158 = Join-Path $run158 'acceptance.stderr.log'
$acceptanceLaunch158 = Join-Path $run158 'acceptance.launch.json'
$acceptanceWorker158 = Start-Process -FilePath $python158 -WorkingDirectory 'E:\HQS\edge_full_joint' -WindowStyle Hidden -PassThru `
    -ArgumentList @('-B','-u','-m','training.deployment','evaluate-block','--run',$run158,'--evaluation-config','configs/evaluation158.json') `
    -RedirectStandardOutput $acceptanceOut158 -RedirectStandardError $acceptanceErr158
[ordered]@{ pid=$acceptanceWorker158.Id; launched=(Get-Date).ToString('o'); training_run=$run158;
    evaluation_commit='6c1df16f4825f0987df2139b7e31b5a40d801301'; stdout=$acceptanceOut158; stderr=$acceptanceErr158 } |
    ConvertTo-Json | Set-Content -LiteralPath $acceptanceLaunch158 -Encoding UTF8
Get-Content -LiteralPath $acceptanceLaunch158
```

查询只读状态；不要再次调用入口来“查询”，因为它会拒绝已经存在的 `acceptance-new` 目录。

```powershell
Get-Content -LiteralPath $acceptanceErr158 -Tail 15
if (Test-Path -LiteralPath (Join-Path $acceptance158 'status.json')) {
    $acceptanceStatus158 = Get-Content -LiteralPath (Join-Path $acceptance158 'status.json') -Raw -Encoding UTF8 | ConvertFrom-Json
    $acceptanceStatus158 | Select-Object state,calls,planned_episodes,observed_episodes,elapsed,research_goal
}
if (Test-Path -LiteralPath (Join-Path $acceptance158 'results.json')) {
    $acceptanceResults158 = Get-Content -LiteralPath (Join-Path $acceptance158 'results.json') -Raw -Encoding UTF8 | ConvertFrom-Json
    $acceptanceResults158.overall | ConvertTo-Json -Depth 8
    $acceptanceResults158.models | ConvertTo-Json -Depth 8
}
```

`acceptance-new/status.json` 的 `completed` 仍只表示预定流程完成。必须查看自然结清、保护停算、未完成请求和未观察条数；第一周期保护停算是“168 周期任务提前失败”，绝不是跑完两周。已完成请求均值、已发生驻留量/到达、未完成驻留量分别报告；未全部自然结清时总体 E2E 为 `null`，现有聚合 DLL 无法恢复请求级分位数，分位数保持 `null`。draw0 同时属于“新场景”和“重复初始状态”统计组，但只实际执行一次，不把两组人数再相加。

## 7. 打包完整证据，不删除原文件

只在本次进程结束之后归档。包中保留最后模型用于完整复核，不使用它继续训练；不要仅挑选成功文件。失败运行同样可以打包并明确标记失败。

```powershell
$status158 = Get-Content -LiteralPath (Join-Path $run158 'status.json') -Raw -Encoding UTF8 | ConvertFrom-Json
if ($status158.state -eq 'running') { throw 'Do not package an actively changing run.' }
if (Test-Path -LiteralPath (Join-Path $run158 'acceptance-new\status.json')) {
    $acceptanceStatus158 = Get-Content -LiteralPath (Join-Path $run158 'acceptance-new\status.json') -Raw -Encoding UTF8 | ConvertFrom-Json
    if ($acceptanceStatus158.state -eq 'running') { throw 'Acceptance is still running; wait without interference.' }
}
$round158 = Split-Path -Parent $run158
$bundle158 = Join-Path $round158 ((Split-Path -Leaf $run158) + '-evidence.zip')
if (Test-Path -LiteralPath $bundle158) { throw 'Archive already exists; preserve it.' }
$packageInputs158 = @($run158,$launch158,$stdout158,$stderr158,$checkDir158)
foreach ($item158 in $packageInputs158) {
    if (-not (Test-Path -LiteralPath $item158)) { throw "Missing evidence: $item158" }
}
Compress-Archive -LiteralPath $packageInputs158 -DestinationPath $bundle158
Get-FileHash -LiteralPath $bundle158 -Algorithm SHA256
```

压缩命令保留原文件。发布源码用已记录的 Git SHA；结果 ZIP 不能替代对应源码版本。已有远端进程、旧实验原始证据与用户文件均不在此流程的清理范围内。
