# REBUILD49 · Windows 服务器操作

使用现有项目目录和 Python 3.11 x64。服务器此前的 PyTorch 2.11.0+cu128、NumPy 2.4.6 可先直接预检。训练与仿真使用 CPU。引擎随分支提供，服务器无需编译。三个独立进程共 24 路仿真，允许将 --jobs 降为 2 或 1。服务器磁盘需要容纳所有模型、动作档案和仿真状态。参考此前本机存档规模，建议启动前预留 60 GiB 以上，实际占用随部署变化。

## 1. 首次同步与检查

在服务器 PowerShell 中执行。原仓库只浅克隆过旧分支，以下显式拉取新分支并将同一工作树固定到这次提交。不删除旧版结果。遇到本地已跟踪文件改动先停止，不用 reset 或 clean。已有运行目录的续训跳到第 3 节。

```powershell
Set-Location -LiteralPath 'E:\HQS\edge_full_joint' -ErrorAction Stop
$changes = git status --porcelain --untracked-files=no
if ($LASTEXITCODE -ne 0 -or $changes) { throw 'Check repository and local changes' }
git fetch --depth 1 origin refs/heads/rebuild/REBUILD49
if ($LASTEXITCODE -ne 0) { throw 'Fetch failed' }
git switch --detach FETCH_HEAD
if ($LASTEXITCODE -ne 0) { throw 'Checkout failed' }
git log -1 --oneline
python -B -m training.deployment remote49 check --jobs 3
if ($LASTEXITCODE -ne 0) { throw 'Preflight failed' }
```

确认显示 3 个不同 PID、490000 至 490002、106803 streams 和 Preflight OK。若使用其他 Python 环境，后续所有命令都应使用同一个解释器。check 不启动环境和训练。旧入口 remote 继续属于 REBUILD41。

## 2. 启动一条三种子并行任务

预检通过后在同一目录运行一次。下列前台方式保留控制台，最便于检查错误。远程桌面可以断开连接，请保留账户登录状态及进程，避免休眠。

```powershell
python -B -u -m training.deployment remote49 start --jobs 3
```

如需隐藏后台运行，选择以下命令代替上面的前台命令。两种启动方式只能选一种。

```powershell
$dir = Join-Path $PWD.Path 'runs\results\REBUILD49'
New-Item -ItemType Directory -Force -Path $dir | Out-Null
$stamp = Get-Date -Format yyyyMMdd-HHmmss
Start-Process -WindowStyle Hidden -PassThru -FilePath (Get-Command python).Source -WorkingDirectory $PWD.Path -ArgumentList @('-B','-u','-m','training.deployment','remote49','start','--jobs','3') -RedirectStandardOutput "$dir\controller-$stamp.log" -RedirectStandardError "$dir\controller-$stamp.err"
```

每条线前 8 期包含两次正式更新，验证恢复、参考、双迹和参数变化后自动继续。末尾会依次做七版评估并打包。不要在运行期间切换代码、更新依赖或改动训练目录。

## 3. 查看状态和恢复

在另一 PowerShell 窗口执行以下命令。每条线应有自己的 PID，active 表示工作进程持锁。training.updates 的目标是 1008，training.group 的目标是 24，evaluations 的目标是 7。last_reward 是内部修正信号，performance_reward_s 和 last_settled_group_ms 在首组结清后才出现。最近四期的信号不能替代冻结评估。

```powershell
Set-Location -LiteralPath 'E:\HQS\edge_full_joint' -ErrorAction Stop
python -B -m training.deployment remote49 status
Get-Content '.\runs\results\REBUILD49\seed-490000\worker.log' -Tail 12
```

若某条线失败，先保留日志。在其他进程和控制器均已退出后，原目录、同一提交与依赖下运行以下命令。resume 跳过已完成种子并从最后提交的断点恢复。恢复过程中需要重建需求随机序列，越接近两周末尾等待越久。不要重新执行 start 或更换分支。

```powershell
python -B -u -m training.deployment remote49 resume --jobs 3
```

## 4. 回传分析包

控制器退出时自动打包。中途需要检查时也能手动打包最近已提交记录，包内 summary.json 的 finished 标明是否全程完成。中途打包不会停止训练。若 Windows 报 ZIP 被占用，请关闭正在查看该 ZIP 的程序后再打包。

```powershell
python -B -m training.deployment remote49 pack
Get-FileHash '.\runs\results\REBUILD49\REBUILD49-analysis.zip' -Algorithm SHA256
```

只需回传 `E:\HQS\edge_full_joint\runs\results\REBUILD49\REBUILD49-analysis.zip`。若要恢复，模型、动作、仿真状态和完整训练目录必须保留在服务器。精简包不能用于恢复。
