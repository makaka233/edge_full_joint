# Agent-D REBUILD170 · Windows 服务器操作手册

仅在 Windows x64、同一仓库根目录运行。下面用 Windows PowerShell，逐块执行，上一块出错先停止。测试提交为 5d2ced13aa466dac9453fe6581ade433234d2d91。首次交付为 0ff9817377529d9bf067da408070ab969b8f74fc。后续手册勘误不改变受测提交。建议训练直接锁定受测提交。训练期间不改工作树、环境、构建目录或处理器配置。

## 1　保护旧项目与锁定源码

```powershell
Set-Location E:\HQS\edge_full_joint
$ErrorActionPreference = 'Stop'
function Confirm-ExitCode { if ($LASTEXITCODE -ne 0) { throw "程序退出码 $LASTEXITCODE" } }
& {
    git status --short --branch
    Confirm-ExitCode
    git remote -v
    git reflog -5 --date=local
    $remote = git remote get-url origin
    Confirm-ExitCode
    if ($remote -notmatch '^(https://github\.com/|git@github\.com:)makaka233/edge_full_joint(\.git)?/?$') { throw 'origin 不匹配，先核实仓库' }
    $dirty = git status --porcelain --untracked-files=normal
    Confirm-ExitCode
    if ($dirty) { throw '请先独立保存现有改动或检查合并状态' }
    $tested = '5d2ced13aa466dac9453fe6581ade433234d2d91'
    $tracking = 'refs/remotes/origin/rebuild/REBUILD170'
    git fetch origin 'refs/heads/rebuild/REBUILD170:refs/remotes/origin/rebuild/REBUILD170'
    Confirm-ExitCode
    $delivery = git rev-parse --verify $tracking
    Confirm-ExitCode
    git merge-base --is-ancestor $tested $delivery
    Confirm-ExitCode
    git diff --name-status $tested $delivery
    Confirm-ExitCode
    git diff --exit-code $tested $delivery -- . ':(exclude)research/REBUILD170/**'
    Confirm-ExitCode
    git switch --detach $tested
    Confirm-ExitCode
    $actual = git rev-parse HEAD
    Confirm-ExitCode
    if ($actual -ne $tested) { throw '受测提交未锁定' }
    git status --short --branch
    Write-Host "受测版本已锁定 $actual"
}
```

请整块执行。固定 refspec 使用单引号，避免 PowerShell 将冒号解析为变量作用域。已有或没有同名本地分支均可直接锁定受测提交，不需要在原分支运行 git pull。若曾在切换失败后运行过 git pull，先用 git status 和 git reflog -5 检查是否进入合并或移动了原分支，必要时先保留现场。分离 HEAD 不会撤销此前的合并或快进。若 origin 不匹配，先核实仓库来源。切换后可用 git show origin/rebuild/REBUILD170:research/REBUILD170/WINDOWS_TRAINING_GUIDE.md 查看本手册。

## 2　检查工具链、机器和运行时

```powershell
Get-Command git,python,py,'g++' -ErrorAction SilentlyContinue
python -V
python -m pip --version
$env:VIRTUAL_ENV
Get-CimInstance Win32_Processor | Select-Object Name,NumberOfCores,NumberOfLogicalProcessors
Get-CimInstance Win32_OperatingSystem | Select-Object Caption,Version,FreePhysicalMemory,TotalVisibleMemorySize
Get-PSDrive E
Get-ChildItem Env: | Where-Object Name -Match 'THREAD|OMP|MKL|OPENBLAS|VIRTUAL_ENV'
g++ --version
Confirm-ExitCode
g++ -dumpmachine
$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
if (Test-Path $vswhere) { & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath }
Get-Item "$env:SystemRoot\System32\vcruntime140*.dll"
```

需要 Git、CPython 3.11 x64、MinGW-w64 g++ x64、Visual Studio Build Tools 的 C++ 桌面工作负载和 Windows SDK。g++ 负责 engine.dll，MSVC 经 setuptools 编译 _joint165 扩展。缺工具时安装匹配的 x64 版本，补好 PATH 和 VC++ 运行库后重开 PowerShell。缺 py 启动器时用已核实的 python.exe 完整路径替换下段的 py -3.11。虚拟环境放入仓库已忽略目录，已有同名环境时先核实其路径和版本。

```powershell
if (!(Test-Path .\.venv\agent170\Scripts\python.exe)) {
    py -3.11 -m venv .\.venv\agent170
    Confirm-ExitCode
}
$py = (Resolve-Path .\.venv\agent170\Scripts\python.exe).Path
& $py -c "import sys,struct;print(sys.executable,sys.version);assert sys.version_info[:2]==(3,11) and struct.calcsize('P')==8"
Confirm-ExitCode
& $py -m pip --version
& $py -m pip install -r configs/requirements170.txt --extra-index-url https://download.pytorch.org/whl/cpu
Confirm-ExitCode
& $py -m pip check
Confirm-ExitCode
& $py -m pip show numpy torch pybind11 setuptools psutil
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$base = Join-Path $PWD 'runs\results\REBUILD170'
& $py -B -u -m training.deployment prepare170
Confirm-ExitCode
& $py -B -u -m training.deployment check170
Confirm-ExitCode
$stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
& $py -B -u -m training.deployment verify170 --case math --run "math-$stamp"
Confirm-ExitCode
& $py -B -u -m training.deployment verify170 --case smoke --run "smoke-$stamp"
Confirm-ExitCode
```

BUILD 输出原生缓存位置及版本，READY 表示四配置均已实例化并实际采样。PASS smoke 要求一次接受后继续部署以及进程退出后续训。更完整检查还可把 --case 换成 continuity 和 tail，使用不同 --run 名称。缺包时对同一解释器重装锁定依赖。下载超时检查网络、代理与 CPU wheel 源。缓存位于 runs/results/REBUILD170/native，构建身份改变会创建新缓存。已损坏缓存需在停机后隔离。旧任务需要完全相同的构建及哈希，先保留原始缓存和版本。不要在其他种子首次编译时同时创建相同缓存。

## 3　选择预算并启动

smoke 为正式负载 3 在线批，short 为 42，formal 为 210。默认模型种子 16601，Critic 种子加 169000。--seed 只改变模型初始化，训练场景表和部署抽样流有意配对。--online 提前固定在线批数。--run 只接受共享结果根目录下的单个子目录名，必须尚不存在。不要根据曲线修改预算。以下前台、后台、多种子命令按需择一。

```powershell
$run = "short-16601-$(Get-Date -Format yyyyMMdd-HHmmss)"
$dir = Join-Path $base $run
& $py -B -u -m training.deployment train170 --profile short --seed 16601 --online 42 --run $run
Confirm-ExitCode
```

后台启动。可用于恢复时重新启动独立进程。启动记录另存于结果根目录，训练目录由程序独占创建。

```powershell
function Start-AgentTraining170 {
    param([string]$RunName,[int]$Seed=16601,[int]$Budget=42,[switch]$Resume)
    $target = Join-Path $base $RunName
    if (!$Resume -and (Test-Path $target)) { throw '运行名已存在' }
    $prefix = Join-Path $base "$RunName-$(Get-Date -Format yyyyMMdd-HHmmss)"
    $argv170 = @('-B','-u','-m','training.deployment')
    if ($Resume) { $argv170 += @('resume170','--run',$RunName) }
    else { $argv170 += @('train170','--profile','short','--seed',"$Seed",'--online',"$Budget",'--run',$RunName) }
    $process170 = Start-Process -FilePath $py -ArgumentList $argv170 -WorkingDirectory $PWD.Path -WindowStyle Hidden -RedirectStandardOutput "$prefix.out.log" -RedirectStandardError "$prefix.err.log" -PassThru
    $meta = [pscustomobject]@{Run=$RunName;Directory=$target;ProcessId=$process170.Id;Started=(Get-Date);SHA=(git rev-parse HEAD);Stdout="$prefix.out.log";Stderr="$prefix.err.log";Arguments=$argv170}
    $meta | ConvertTo-Json | Set-Content -LiteralPath "$prefix.launch.json" -Encoding UTF8
    $meta
}
$run = "short-16601-$(Get-Date -Format yyyyMMdd-HHmmss)"
$dir = Join-Path $base $run
$job170 = Start-AgentTraining170 -RunName $run
$job170
```

两个独立初始化建议先串行或按实测资源并发，五种子为以后另行确定的计划。每个进程内部最多四环境并发。不要在现有运行上重复启动。

```powershell
$tag = Get-Date -Format yyyyMMdd-HHmmss
$jobs170 = foreach ($s in 16601,16602) { Start-AgentTraining170 -RunName "paired-$s-$tag" -Seed $s }
$jobs170
```

普通本机 PowerShell 的隐藏进程通常能在终端关闭或 RDP 断开后继续，取决于会话策略。注销、重启、会话超时清理以及部分远程管理工具会终止进程。本方案不承诺跨注销运行，重启后使用续训。未测试任务计划程序或服务账户，不宣称具备无人值守自启能力。

## 4　实时查询、停止与恢复

新终端重设目录、解释器和运行名。多任务时从列出的名称中明确选择，避免停止其他实验。

```powershell
Set-Location E:\HQS\edge_full_joint
$py = (Resolve-Path .\.venv\agent170\Scripts\python.exe).Path
$base = Join-Path $PWD 'runs\results\REBUILD170'
Get-ChildItem $base -Directory | Where-Object { Test-Path (Join-Path $_.FullName 'status.json') } | Select-Object Name,LastWriteTime
if (!$run) { $run = Read-Host '输入目标运行目录名' }
$dir = Join-Path $base $run
& $py -B -m training.deployment status170 --run $run
$st = Get-Content "$dir\status.json" -Raw | ConvertFrom-Json
$st.progress
$st.slots
Get-Process -Id $st.pid -ErrorAction SilentlyContinue | Select-Object Id,StartTime,CPU,WorkingSet64,Threads
Get-Content "$dir\updates.jsonl" -Tail 1
Get-Content "$dir\episodes.jsonl" -Tail 3
Get-Content "$dir\train.log" -Tail 50 -Wait
```

Ctrl+C 退出日志跟踪。status170 返回实际 PID、生存状态、进程 CPU 百分比、RSS、已用秒数、已提交批数及 GS、当前各槽、策略版本、最近奖励、失败、候选和检查点。eta_s 按已完成混合批均时粗估，存活变长会低估。训练 ERROR 查看 error.log 及启动前缀 err.log。

```powershell
& $py -B -m training.deployment stop170 --run $run
& $py -B -m training.deployment status170 --run $run
```

等到 stopped 或 complete 且 alive 为 false，确认检查点。STOP 仅在整批边界生效，长校准期间需要等待。中断后先确认旧进程已退出。自动恢复和显式恢复二选一。

```powershell
& $py -B -m training.deployment status170 --run $run --validate
Get-Content "$dir\identity.json" -Raw
Get-Content "$dir\config.json" -Raw
git rev-parse HEAD
& $py -B -u -m training.deployment resume170 --run $run
```

```powershell
$line = & $py -B -m training.deployment status170 --run $run --validate | Where-Object { $_ -like 'VALID batch-*' }
if (!$line) { throw '无完整检查点' }
$point = ($line -split ' ')[1]
& $py -B -u -m training.deployment resume170 --run $run --checkpoint $point
```

后台续训可单独执行 Start-AgentTraining170 -RunName $run -Resume。检查 RESTORED 行的 signature、progress 以及前一批 UPDATE。续训前检查源码、依赖、原生库、模型与环境身份，禁止跨构建直接迁移。若存在更晚的有效提交，不接受破坏性的旧点覆盖。校验损坏时自动寻找上一个完整点，残余数据留在 orphan。首个 batch-000000 提交前中断尚无学习状态。完成预算后 resume 不会增加新批。

## 5　研究导出与冻结评价

建议在停止或预算完成后读取，避免与检查点轮换冲突。

```powershell
Get-ChildItem $dir
Get-ChildItem "$dir\checkpoints"
Get-Content "$dir\actions.jsonl" -Tail 1
Get-Content "$dir\settlements.jsonl" -Tail 3
Get-Content "$dir\episodes.jsonl" | ForEach-Object { $_ | ConvertFrom-Json } | Where-Object f -eq 1 | Select-Object task,time,reason,cost
& $py -B -m training.deployment export170 --run $run
Get-ChildItem "$dir\figures"
$line = & $py -B -m training.deployment status170 --run $run --validate | Where-Object { $_ -like 'VALID batch-*' }
if (!$line) { throw '无完整检查点' }
$point = ($line -split ' ')[1]
& $py -B -u -m training.deployment evaluate170 --run $run --checkpoint $point --slot 0
Get-ChildItem "$dir\evaluation"
```

slot 取 0 至 3，来自配置独立场景表。评价为单次完整冻结任务，不更新统计、乘子或权重。原始曲线 HTML 和 ZIP 仅在服务器本地生成。完整动作矩阵、原始输入、观测与监督在 records/batch-*/trajectory.pt，按环境和物理区间排序。actions.jsonl 的 X 为矩阵摘要，changes 是逐位汉明距离，首装相对空部署。updates.jsonl 的 details 用 action 关联基线、目标和优势。保护效用、实际成本、当前 λ 的 Reward、固定 λ=0 回报和成功 E2E 分开。最后一次真实部署承担结清尾段。未完成任务没有终局成本。不要公开上传服务器原始数据、权重、二进制或凭据。
