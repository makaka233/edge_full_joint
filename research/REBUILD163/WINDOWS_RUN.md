# REBUILD163 Windows 复现

这是从零短训协议，不是已通过可靠性验收的正式方案。不要中断服务器现有训练。本轮没有自动操作远端进程。每次实验使用同一源码目录和一个全新结果目录，禁止续训。

先在没有正在使用该源码目录的任务时同步。准确提交 SHA 在本轮交接文件的实际结果部分记录；将下面的 `REPLACE_WITH_RECORDED_SHA` 替换为它。

```powershell
Set-Location 'E:\HQS\edge_full_joint'
git status --short
git fetch origin rebuild/REBUILD163
$taskCommit = 'REPLACE_WITH_RECORDED_SHA'
git switch rebuild/REBUILD163
git checkout $taskCommit
if ((git rev-parse HEAD).Trim() -ne $taskCommit) { throw 'Version mismatch' }
python -c "import sys,torch,numpy; print(sys.executable); print(torch.__version__); print(numpy.__version__)"
Get-FileHash tests/fixtures/edge/engine.dll -Algorithm SHA256
Get-FileHash tests/fixtures/edge/observer.dll -Algorithm SHA256
```

引擎应为 `df31ab2ccf30741a4758a125cf51e96f34af745c1654aa848efd7647b154aa72`，观察库为 `8c90ab2a5d4987d2a9210c7fc289df547caa4dc2f3d1f94d0403024ae45ee2dd`。训练入口会再次核验。

单元检查及真实暖状态恢复检查：

```powershell
python -B -m unittest discover -s tests -p 'test_paired_*.py' -v
$env:EDGE_PAIRED_NATIVE_TESTS = '1'
python -B -m unittest discover -s tests -p test_paired_environment.py -v
Remove-Item Env:EDGE_PAIRED_NATIVE_TESTS
```

暖状态 fixture 只验证序列化，不进入任何训练或开发初始化。真实训练从空环境和随机神经参数开始。初始化记录与最终权重分别保留，没有 `--resume` 或训练权重输入参数。

后台启动：

```powershell
$taskRoot = (Get-Location).Path
$taskStamp = Get-Date -Format 'yyyyMMdd-HHmmss'
$taskResultRoot = Join-Path $taskRoot 'runs\results\REBUILD163'
New-Item -ItemType Directory -Force -Path $taskResultRoot | Out-Null
$taskRun = Join-Path $taskResultRoot ('run-' + $taskStamp)
$taskOut = Join-Path $taskResultRoot ($taskStamp + '-stdout.log')
$taskErr = Join-Path $taskResultRoot ($taskStamp + '-stderr.log')
$taskPython = (Get-Command python).Source
$taskProcess = Start-Process -FilePath $taskPython -WorkingDirectory $taskRoot -WindowStyle Hidden -PassThru -ArgumentList @('-B','-m','training.deployment','train-paired','--config','configs/deployment163.json','--run',$taskRun) -RedirectStandardOutput $taskOut -RedirectStandardError $taskErr
$taskProcess.Id
$taskRun
```

每个启动必须使用新目录；目录已存在时不得借用它继续训练。若程序报错，保留 stderr、status、已完成物理轨迹与中断标记；修复代码后以新提交和新 run 从零启动。

查询和检查：

```powershell
python -B -m training.deployment status-paired --run $taskRun
Get-Content $taskOut -Tail 30
Get-Content $taskErr -Tail 30
Get-ChildItem $taskRun
Get-Process -Id $taskProcess.Id -ErrorAction SilentlyContinue
```

查看数据时重点核对：原策略开发集停算率、全部请求已观察驻留量、未完成数量、数量分布；以及固定数量位置干预的完整长期成本差和实际概率变化。只有自然结清轨迹有真实全部请求端到端均值。失败吸收成本不是时延，不得把它画成秒延迟曲线；`None` 不能当作零。

绘图与结果打包：

```powershell
python -B research/REBUILD163/analyze.py --run $taskRun
$taskArchive = Join-Path $taskResultRoot ($taskStamp + '-results.zip')
Compress-Archive -LiteralPath $taskRun,$taskOut,$taskErr -DestinationPath $taskArchive
Get-FileHash $taskArchive -Algorithm SHA256
```

推理输入为 `.npz`，键为 `obs`、`valid`、`frame`，来自当前真实可观测状态；只接受该运行已完成且哈希正确的最终模型。示例：

```powershell
python -B -m training.deployment predict-paired --run $taskRun --seed 163101 --input 'observed-state.npz' --draw 0
```

推理只生成一张矩阵。严禁将重复推理结果送仿真后挑最好者部署。短训通过也不能代替多个随机初始化、未见场景、同状态质量分布与独立两周运行的正式验收。
