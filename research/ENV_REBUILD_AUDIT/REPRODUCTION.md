# 复现入口

代码起点46676aa，诊断分支research/env-rebuild-audit-46676；正式源码/配置/物理模块没有修改。原仓库保留现有分支与文件；诊断使用独立worktree。本地根目录：

```powershell
$H = 'C:\Users\1\Desktop\edge_full_joint'
$R = "$H\runs\results\ENV_REBUILD_AUDIT"
$env:ENV_REBUILD_HISTORY = $H
Set-Location "$R\source"
$python = 'C:\tool\python\python.exe'
& $python -X utf8 -m scripts.prepare_joint_inputs
```

历史数据在 `$H/runs/results/DST_cold_v2_4400`，不随诊断分支一起复制。原始模型SHA和绝对路径见R0_BASELINE/source_manifest.json。每个物理输出receipt也包含加载模型的文件SHA、网络哈希及计数。35份指定快照实际可读取；冻结快照不含完整S history，不作为可精确续训状态。

## R0

```powershell
& $python -X utf8 -m pytest -q
& $python -X utf8 -m research.ENV_REBUILD_AUDIT.r0_audit --history $H --runtime "$R/R0_BASELINE"
& $python -X utf8 -m research.ENV_REBUILD_AUDIT.physical --tasks "$R/R0_BASELINE/registered_tasks.json" --history $H --output "$R/R0_BASELINE/physical"
& $python -X utf8 -m research.ENV_REBUILD_AUDIT.verify_r0
& $python -X utf8 -m research.ENV_REBUILD_AUDIT.historical_plots
```

## R1

每个种子各执行一次下列命令，最多并行两个种子。不重用其他版本的模型/目录。r1_run包含原oracle-initialized-online的诊断失误组，保留复现；严格当前信息B是r1_current_control。所有36个运行都进入结果表。

```powershell
& $python -X utf8 -m research.ENV_REBUILD_AUDIT.r1_run --seed 20261113 --history $H --output "$R/R1_PLACEMENT_VALUE"
& $python -X utf8 -m research.ENV_REBUILD_AUDIT.r1_current_control --seed 20261113 --history $H --output "$R/R1_PLACEMENT_VALUE"
# 对20261117重复以上两条命令
& $python -X utf8 -m research.ENV_REBUILD_AUDIT.summarize_r1 --runtime "$R/R1_PLACEMENT_VALUE"
```

## R2

R1验收文件必须通过后才启动。下列两类物理运行合计预登记3088窗口（含预先补充的S温度控制），不训练。

```powershell
& $python -X utf8 -m research.ENV_REBUILD_AUDIT.credit_audit --history $H
& $python -X utf8 -m pytest -q research/ENV_REBUILD_AUDIT/test_replay_routing.py
& $python -X utf8 -m research.ENV_REBUILD_AUDIT.r2_run --seed 20261113 --history $H --r1 "$R/R1_PLACEMENT_VALUE" --output "$R/R2_AGENT_CONTRIBUTIONS"
& $python -X utf8 -m research.ENV_REBUILD_AUDIT.r2_counterfactual --seed 20261113 --history $H --output "$R/R2_COUNTERFACTUAL/20261113"
# 对20261117重复以上两个物理命令
& $python -X utf8 -m research.ENV_REBUILD_AUDIT.summarize_r2 --runtime "$R/R2_AGENT_CONTRIBUTIONS" --counter "$R/R2_COUNTERFACTUAL"
& $python -X utf8 -m research.ENV_REBUILD_AUDIT.export_evidence --runtime $R
```

首次独立重放应使用新的空输出目录，并将摘要命令的runtime指向它。physical已有完整receipt时只读返回，不覆盖；不完整目录直接报错以保护失败记录。counterfactual同名case目录存在会报错，重跑需新目录。不要删除失败目录来使程序继续。

## 核验标准

1. 原代码范围 `git diff --exit-code 46676aa -- configs edge_d edge_s edge_joint scripts tests comparison requirements.txt run.ps1 run.sh` 无差异。
2. 历史窗口Reward误差小于1e-8，新窗口小于1e-9；完整轨迹总Reward与逐点相加误差小于1e-8。
3. CPU/链路守恒误差小于1e-6，容量误差小于1e-8，原引擎本身也执行原验证。
4. 各配对外生逐窗指纹完全相等；同策略重复试验逐请求记录完全相等。冻结前后网络哈希/原引擎完整state摘要相等。
5. R2分叉保留真实队列和在途目的地，比较前后事实状态摘要相同。各时域分别结算尾窗，不拼接为连续轨迹。

跨机器复现不应只看均值：先逐请求身份、布局、动作，再逐窗费用和时延核对。当前Windows/Python环境的重复试验为精确一致；本轮未验证其他CPU/依赖版本的跨平台误差。若改变平台，可另行报告误差，不擅自放宽科学等价标准。

## 原始文件和发布

完整periods.jsonl、requests.jsonl.gz、observations.json、反事实gzip分支留在共享结果根，evidence_index.json提供SHA和大小。Git提交小型表、全部曲线、每次运行身份及日志，不重复上传大型历史模型。结果CSV中空值表示缺证，绝非零。
