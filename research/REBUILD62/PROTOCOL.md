# REBUILD62　Windows 服务器操作与复核

[验收交接](AI_RESEARCH_REVIEW.md) · [原始配置](../../configs/rebuild58.json) · [引擎构建来源](../REBUILD61/PROTOCOL.md)

## 1　同步与预检

在已有项目的 PowerShell 中执行。先确认没有同目录运行中的训练。沿用已安装的 64 位 Python、PyTorch 和 NumPy，无须 C++ 编译器。显式拉取分支兼容此前的浅克隆。遇到切换冲突请保留本地改动。

~~~powershell
Set-Location -LiteralPath 'E:\HQS\edge_full_joint' -ErrorAction Stop
git fetch --depth 1 origin refs/heads/rebuild/REBUILD62
if ($LASTEXITCODE -ne 0) { throw 'Fetch failed' }
git switch --detach FETCH_HEAD
if ($LASTEXITCODE -ne 0) { throw 'Checkout failed' }
git log -1 --oneline
python -B -m training.deployment rebuild62 check
if ($LASTEXITCODE -ne 0) { throw 'Preflight failed' }
~~~

预检不写训练清单、不启动计时。核对 HEAD、64 位平台、代码差异、配置、DLL、路由读取、模型初始化和硬盘余量。引擎 SHA256 为 `6e36c06b4cfe6f3526ca449078aacb1c033e13acba779da86e2db7129d10fe3f`，带宽分别为 2000、4000、8000 Mbps，共 64、32、8 条。第一次应看到 `existing_run: false` 和 `Preflight OK`。已有清单时先查状态。

## 2　仅启动一次

可直接在保留的 PowerShell 窗口执行以下命令。训练和评估自动顺序完成。不要关闭运行窗口或注销用户。

~~~powershell
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python -B -u -m training.deployment rebuild62 start
~~~

如需后台日志，可用下段代替上段。两种方式选一种。恢复时把 start 改为 resume，保留原目录。

~~~powershell
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$out = New-Item -ItemType Directory -Force -Path '.\runs\results\REBUILD62'
$stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
Start-Process -FilePath (Get-Command python -CommandType Application | Select-Object -First 1).Source -WorkingDirectory $PWD.Path -ArgumentList '-B','-u','-m','training.deployment','rebuild62','start' -WindowStyle Hidden -RedirectStandardOutput "$($out.FullName)\$stamp.log" -RedirectStandardError "$($out.FullName)\$stamp.err" -PassThru
~~~

模型种子 580000，训练环境起点 58000000，评估起点 59000000，步长 16。一条训练线，每次 8 路各 4 期，168 次更新共 5376 张图。冻结 0、84、168 各在相同 8 条留出轨迹上最多推进 168 期。合计最多 9408 张计分图，另计自然结清。每期 2 小时。首次启动后 21600 秒涵盖训练、评估及中断时间。按边界停算，慢调用可能越界。不补选、不调参。

## 3　进度、恢复与回传

在项目根目录另一窗口按需查询。

~~~powershell
python -B -m training.deployment rebuild62 status
~~~

`active` 反映进程锁，`active_lanes` 表示最近一次并行推进的路数。`updates` 按已落盘更新统计。`pilot_verified` 在前两次正式更新通过后为真，第一批重载引擎和模型，两批均重放并核对参数变化，第二批检查图梯度。查看 `last_update` 的失败数、奖励、重放误差和梯度。三版冻结结果在训练结束后依次出现。进程正常结束时 `complete` 表示流程完成，具体成绩见报告。

若异常断开，先查锁和剩余秒数。原进程已退出且尚未完成、未超时，使用同一代码、依赖、可信本地断点和原线程设置执行下行。每四期保存，未提交部分按同一随机流恢复。不得用其他轮次断点。

~~~powershell
python -B -u -m training.deployment rebuild62 resume
~~~

流程完成或按时限返回时，[导出器](../../training/rebuild62_report.py) 自动生成 `E:\HQS\edge_full_joint\runs\results\REBUILD62\REBUILD62-analysis.zip`。异常退出或需重新打包时，仅在进程已停止且有清单的情况下执行下行。

~~~powershell
python -B -m training.deployment rebuild62 export
~~~

仅回传这个 ZIP。summary.json 标记覆盖范围，manifest.json 记录执行 SHA 和参数，updates.jsonl 保留更新与学习诊断，分阶段 slots.jsonl 包含逐期统计和按四期汇总的阶段位置次数。训练中 update_recorded 为假的记录仅作中断诊断。冻结结果在对应 results.json，完整报告在 assessment.json。缺失报告不能视为通过。不含模型、断点、日志、请求明细或动作序列。

## 4　离线复核

服务器仅需新入口检查。开发机有原 REBUILD58 引擎时可另跑旧测试。两项均不推进物理计分期。

~~~powershell
$env:PYTHONPATH = $PWD.Path
python -B tests/test_rebuild62.py -v
python -B tests/test_rebuild58.py -v
~~~
