# REBUILD41 · Windows 服务器操作手册

使用 Windows x64、Git 和 64 位 Python 3.11。建议在本地磁盘的简短英文路径下运行。训练用 CPU，无需在服务器编译引擎。以下命令在同一个 PowerShell 窗口中执行。只在同一份源码目录续训。

## 1　拉取并检查

在服务器准备存放项目的父目录执行。浅克隆只取该分支当前版本。已有同名目录时不要覆盖，尤其不要在存放断点的目录里重新克隆。

```powershell
git clone --depth 1 --single-branch --branch rebuild/REBUILD41 https://github.com/makaka233/edge_full_joint.git
Set-Location edge_full_joint
git rev-parse HEAD
py -3.11 -m venv .venv
$py = (Resolve-Path .\.venv\Scripts\python.exe).Path
& $py -m pip install numpy==2.4.6
& $py -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.11.0+cpu
& $py -B -m training.deployment remote check --jobs 3
```

本机验证环境为 Python 3.11.7、Torch 2.11.0+cpu、NumPy 2.4.6。若服务器没有 py 启动器，可用已有的 64 位 Python 3.11 完整路径代替 py -3.11。重新打开窗口后，在项目根目录重新执行设置 $py 的那一行即可。

看到三个不同 PID 的验证输出和 **Preflight OK** 后再启动。check 只读取版本、校验引擎与 R0 哈希、检查随机流、加载服务目录和路由。不会创建仿真环境或启动训练。检查无法测量正式负载。

每个种子独立占用最多 8 路环境，默认同时运行 3 个种子。按 24 路并发规划，逻辑处理器数并不等于可持续吞吐。此前单线速度折算约 7 小时 33 分，三线并行的用时取决于服务器负载、内存、磁盘和策略变化。原始文件估计合计约 30 GiB，建议至少留 40 GiB，运行时留意余量。容量告警不强制停止。如需降低并发，用 --jobs 2，一条结束后再启动第三条，训练规模不变。

## 2　首次启动

在项目根目录执行一次。以下后台命令将控制器输出单独存档，训练子进程各自写入种子目录。避免注销服务器登录会话、重启或关闭进程。

```powershell
$dir = Join-Path $PWD 'runs\results\REBUILD41'
New-Item -ItemType Directory -Force -Path $dir | Out-Null
$stamp = Get-Date -Format yyyyMMdd-HHmmss
Start-Process -FilePath $py -WorkingDirectory $PWD.Path -WindowStyle Hidden -PassThru -ArgumentList @('-B','-u','-m','training.deployment','remote','start','--jobs','3') -RedirectStandardOutput "$dir\controller-$stamp.log" -RedirectStandardError "$dir\controller-$stamp.err"
```

也可前台执行下列命令。两种方式只选一个。命令返回进程号只能说明控制器已创建，工作进程状态应另行确认。

```powershell
& $py -B -u -m training.deployment remote start --jobs 3
```

## 3　看进度与恢复

```powershell
& $py -B -m training.deployment remote status
Get-Content .\runs\results\REBUILD41\seed-410000\worker.log -Tail 12
```

- 训练线为 seed-410000、seed-410001、seed-410002。active 表示种子进程当前持有文件锁，stage 为最近写入的阶段。刚启动时可能暂为 pending。突然断电后可能显示旧阶段和 active=false，先确认控制器和工作进程是否仍在。
- pilot 为前两次正式更新与恢复核对。training.updates 为已提交更新数，满额 1008。training.group 为已结清训练组数，满额 24。training.tick 为共同边界数，满额 4032。last_reward 为最后一段修正奖励，last_settled_group_ms 为最近完整组的请求加权平均时延。二者时间尺度和度量不同。
- eval-000 等为冻结评估，fixed-r0 为固定对照。current.tick 在各评估中从 0 至 168。evaluations 最终为 8。三条均 complete 且回传包 finished=true 才表示全部完成。是否达到算法判据另看 comparisons。
- 单种子出现错误时保留失败信息，其他种子可以继续。若控制器意外结束而子进程仍在，不要重复启动。等待运行中的种子退出，再在同一目录执行恢复。真实错误时先生成分析包排查，避免盲目重试。

```powershell
& $py -B -u -m training.deployment remote resume --jobs 3
```

后台恢复可将第 2 节后台命令中的 'start' 换成 'resume'，重新生成日志时间戳。默认没有计时强停。恢复只处理未完成种子。不要切换分支、git pull、更换 Python 环境、手动移动状态或删除中间文件。原地续训依赖整套本地结果，单个权重文件或分析包无法恢复。只在本人可信的工作目录加载模型。

## 4　只传一个文件

控制器正常退出时自动生成以下文件。运行中或异常中断后也可用 pack 手动更新快照，不推进训练。

```powershell
& $py -B -m training.deployment remote pack
Get-FileHash .\runs\results\REBUILD41\REBUILD41-analysis.zip
```

**只回传 runs/results/REBUILD41/REBUILD41-analysis.zip**。运行中生成的快照只覆盖已提交的记录，各线进度可能不同。无需上传整个 runs、模型、仿真断点或每期轨迹。先保留服务器上的原始文件，直至本机确认包可读且分析结束。

| ZIP 内的文件 | 可回答的问题 |
|---|---|
| run.json | 源码 SHA、初始并发、各线配置与种子、评估版本、依赖版本、硬件概况、引擎与 R0 哈希 |
| summary.json | 各线状态、完成度、三项独立判据、去一对范围及后期平台。未完成时不发布三线重复通过结论 |
| 各线 pilot.json、failure-*.json | 首两次更新核验是否完成，异常发生时的诊断信息。强制关机可能来不及写入失败文件 |
| 各线 updates.json | 按编号保存奖励、参考时延、面积、接纳、优势平方和、价值误差、梯度、权重变化和重放误差。裁剪次数按裁剪前范数大于 1 统计 |
| 各线 groups.json | 每组 8 条完整轨迹的合计时延、分项、分业务、吞吐、在途峰值、副本均值和结清段优势占比 |
| 各线 frozen-*.json | 每个版本和 R0 的配对统计、外生摘要、资源占用、共置与保留率、条件熵和阶段评分诊断。R0 无神经策略指标 |
| 各线 acceptance.json | 终点分别对照初始、本线 168 和 R0 的配对验收 |

delay_s、parts_s、service_delay_s 为累计秒数。parts_s 顺序为无线、首跳有线、阶段间有线、CPU。各组总体平均毫秒数按 1000 × 总 delay_s / 总 arrived 重算。业务均值使用对应 service_counts。seconds_this_invocation 只包含最近一次进程在该组采集的时间，恢复前用时不计入该字段。指标足以复核预定验收和学习趋势，无法据此重放单个动作或重新计算未导出的逐请求统计。

## 5　版本和复核

- [训练工程提交 b7d350681b6728c2097b2aada31176630f68ad94](https://github.com/makaka233/edge_full_joint/commit/b7d350681b6728c2097b2aada31176630f68ad94)。后续文档提交会改变 HEAD。服务器 run.json 记录实际启动的完整 SHA，恢复时需要一致。
- tests/fixtures/rebuild41/engine.dll 复用 [REBUILD32 构建](../REBUILD32/PROTOCOL.md)和 [REBUILD39 验收](../REBUILD39/REPRODUCTION.md)的原始 Windows x64 二进制。SHA-256 为 5fa2ab1a040dea584fa0d4fd62f720f70aadc5bab8925ce842242aec8503898b。
- tests/fixtures/rebuild41/R0.bin 为 [REBUILD29](../REBUILD29/PROTOCOL.md)固定矩阵，704 字节。SHA-256 为 7747a80889a48c5441e53e7cc7627d03139b015ba0dec7d4fa4d53d4bcb96bae。
- 可单独执行以下合成测试。测试使用独立临时目录，不调用真实仿真。测试日志中故意构造的未完成状态用于验证恢复，不代表实际训练状态。

```powershell
& $py -B -m unittest discover -s tests -p test_rebuild41.py -v
```
