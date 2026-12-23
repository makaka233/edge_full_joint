# REBUILD155 Windows 复现协议

本轮是审查与计量实现，不是可启动的新部署训练算法。`train/check/predict`仍为REBUILD154；不要将它们用作155新算法命令。本轮没有触碰远端进程。以下只在服务器已有训练结束、且没有进程使用此工作区时同步；若仍运行旧训练，保留现状，暂不切换文件。

已验证实现提交：`7fecfef0e92548773e15039b6be5d0c02928619c`。服务器路径保持`E:\HQS\edge_full_joint`，不复制第二套项目。Python环境本机核验为3.11.7、Torch2.11.0+cpu、NumPy2.4.6；版本升级不是本轮工作。

## 获取准确版本与测试

```powershell
Set-Location -LiteralPath 'E:\HQS\edge_full_joint'
$ErrorActionPreference = 'Stop'
$tracked = git status --porcelain --untracked-files=no
if ($LASTEXITCODE -ne 0 -or $tracked) { throw 'Preserve tracked changes before switching.' }
git fetch origin refs/heads/rebuild/REBUILD155
if ($LASTEXITCODE -ne 0) { throw 'Fetch failed.' }
$source = '7fecfef0e92548773e15039b6be5d0c02928619c'
git cat-file -e "$source^{commit}"
if ($LASTEXITCODE -ne 0) { throw 'Missing exact source commit.' }
git switch --detach $source
if ($LASTEXITCODE -ne 0) { throw 'Switch failed.' }
if ((git rev-parse HEAD).Trim() -ne $source) { throw 'Commit mismatch.' }
$engine = (Get-FileHash -LiteralPath 'tests\fixtures\edge\engine.dll' -Algorithm SHA256).Hash.ToLower()
if ($engine -ne 'df31ab2ccf30741a4758a125cf51e96f34af745c1654aa848efd7647b154aa72') { throw 'Engine mismatch.' }
python -B -c "import sys,torch,numpy; print(sys.version); print(torch.__version__,numpy.__version__)"
if ($LASTEXITCODE -ne 0) { throw 'Environment unavailable.' }
New-Item -ItemType Directory -Force -Path 'runs\results\REBUILD155' | Out-Null
python -B -m unittest discover -s tests -v *> 'runs\results\REBUILD155\tests-server.log'
if ($LASTEXITCODE -ne 0) { throw 'Tests failed. Inspect tests-server.log.' }
```

测试读取真实DLL目录与初始边界，物理推进被隔离；测试通过不代表部署性能通过。

## 历史复算与图

需要本地原始148/150/153结果ZIP，路径和SHA256见HISTORY_AUDIT.md。它们不在Git中，缺失时应报告缺失，不能制造替代数据。脚本只读取ZIP，不加载模型。新增结果不足数MB，没有大型临时checkpoint。

```powershell
python -B research/REBUILD155/audit_history.py
if ($LASTEXITCODE -ne 0) { throw 'Historical audit failed.' }
Get-Content -LiteralPath 'runs\results\REBUILD155\history_audit.json' -TotalCount 25
```

图输出`history_trends.png`，固定32次更新一块，150/153各自两初始化分别绘制。驻留/到达曲线包含失败和未完成年龄，明示不是自然结清时延；不同版本奖励定义不同。它不能满足155新训练曲线交付要求。

## 全人口计量主入口

输入是既有评价JSON，含`rows`及每条完整的`steps/report/risk`。可从150原ZIP读取两个末轮文件合并，生成仅用于审计的输入，不提取模型：

```powershell
@'
import json, pathlib, zipfile
p = pathlib.Path('runs/results/REBUILD150/REBUILD150-results-20261223-185312.zip')
with zipfile.ZipFile(p) as z:
    names = [n for n in z.namelist() if n.endswith(('/148101-holdout-0256.json', '/148102-holdout-0256.json'))]
    assert len(names) == 2
    rows = [r for n in names for r in json.loads(z.read(n))['rows']]
out = pathlib.Path('runs/results/REBUILD155/accounting-input-150-final.json')
out.write_text(json.dumps(dict(source_archive=str(p), members=names, rows=rows)), encoding='utf8')
'@ | python -B -
if ($LASTEXITCODE -ne 0) { throw 'Input extraction failed.' }
python -B -m training.deployment accounting --input 'runs/results/REBUILD155/accounting-input-150-final.json' > 'runs/results/REBUILD155/accounting-150-final-server.json'
if ($LASTEXITCODE -ne 0) { throw 'Accounting failed.' }
Get-Content -LiteralPath 'runs/results/REBUILD155/accounting-150-final-server.json'
```

预期：16条、13停算、3结清；pending=1,671,388；完整总体E2E=null。实际停止时刻不同，已发生驻留/到达比只能按其标签解释。请求分位数=null，因为原始数据没有请求级分布。

## 保存版本与打包

本轮不后台运行、不恢复训练、不查询或结束远端训练进程。任何新的训练实施需已有满足合法性条件的具体算法，不能用此审计分支假冒。

```powershell
$sourceSha = (git rev-parse HEAD).Trim()
$stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
$zipPath = "runs\results\REBUILD155\REBUILD155-audit-$stamp.zip"
$files = Get-ChildItem -LiteralPath 'runs\results\REBUILD155' -File |
    Where-Object { $_.Extension -in '.json','.png','.log' }
if (-not $files) { throw 'No evidence to package.' }
Compress-Archive -LiteralPath $files.FullName -DestinationPath $zipPath
Get-FileHash -LiteralPath $zipPath -Algorithm SHA256
$sourceSha
```

归档保留原文件。不能用审计ZIP当训练结果包。若需要原始154复核，仍需其真实train/dev/status/最终验收记录；本轮没有访问服务器取得这些文件。
