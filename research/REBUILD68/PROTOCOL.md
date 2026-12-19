# REBUILD68　Windows 远端验收操作与复核

[交接与限制](AI_RESEARCH_REVIEW.md) · [固定配置](../../configs/rebuild68.json) · [实现版本](https://github.com/makaka233/edge_full_joint/commit/9e0e11c2aecdff8d3cd4f2acea5bd450a1753bc4)

## 同步

在服务器已有项目操作，确认没有正在运行的旧训练。使用增量包时，将本机 runs\results\REBUILD68\REBUILD62-to-68.bundle 复制到服务器 E:\HQS 下。前置版本为 4ccf263d5eb228ba4d8f7491a39650558f8627e2。先核对交付的文件哈希。整段执行，失败就停止。

~~~powershell
& {
    Set-Location -LiteralPath 'E:\HQS\edge_full_joint' -ErrorAction Stop
    $bundle = 'E:\HQS\REBUILD62-to-68.bundle'
    git bundle verify $bundle
    if ($LASTEXITCODE -ne 0) { throw 'Invalid bundle or missing base' }
    git fetch $bundle refs/heads/rebuild/REBUILD68
    if ($LASTEXITCODE -ne 0) { throw 'Fetch failed' }
    git switch --detach FETCH_HEAD
    if ($LASTEXITCODE -ne 0) { throw 'Checkout failed' }
    git log -1 --oneline
    python -B -m training.deployment rebuild68 check
    if ($LASTEXITCODE -ne 0) { throw 'Preflight failed' }
}
~~~

若服务器可直连 GitHub，可将上段中从设置 $bundle 到 git fetch 的四行替换为下面一行，保留后续错误检查与切换。

~~~powershell
git fetch --depth 1 origin refs/heads/rebuild/REBUILD68
~~~

核对 ConditionalActor、PeriodCost、两组 Actor 学习率 0.0003 和 0.0015、horizon 为 1、zero_period_restored_lanes 为 8、首次 existing_run 为 false 和 Preflight OK。沿用引擎 SHA-256 为 6e36c06b4cfe6f3526ca449078aacb1c033e13acba779da86e2db7129d10fe3f。104 条有线链路为 2、4、8 Gbps 各 64、32、8 条。预检使用临时目录，不建立训练清单。禁止混用旧版模型和断点。

## 启动、检查和恢复

首次预检通过后，由负责人在服务器 PowerShell 单独启动一次。保持窗口打开。

~~~powershell
Set-Location -LiteralPath 'E:\HQS\edge_full_joint' -ErrorAction Stop
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python -B -u -m training.deployment rebuild68 start
~~~

在另一窗口按需查进度。

~~~powershell
Set-Location -LiteralPath 'E:\HQS\edge_full_joint' -ErrorAction Stop
python -B -m training.deployment rebuild68 status
~~~

前两次更新计入正式训练。首批重载检查物理状态及模型，两批核对重放、选边梯度和网络位移，第二批核对图编码梯度。pilot_verified 为 true 仅表示工程检查已通过。active 表示进程锁，active_lanes 为最近一次采集的并行路数。异常退出后，先核对进程已退出、尚有时间且未完成。保持原源码、环境、线程设置和同一可信运行目录，再执行恢复。

~~~powershell
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python -B -u -m training.deployment rebuild68 resume
~~~

每批保存一次。恢复从最近提交边界继续，未提交部分按同一随机流重放。首次启动起 21600 秒涵盖训练、评估和中断，按边界停止，慢调用可能越界。无额外训练或补选。

## 固定规模与回传

一条线从零启动，模型种子 580000、训练环境起点 58000000、留出环境起点 59000000、步长 16。每路第 j 条训练轨迹使用环境起点加 16 倍的 (路号 + 8j)，路号和 j 从零起算。每期动作随机流沿用模型种子、外生种子、期号和 58。训练遇风险重置该路，冻结遇风险保留终态。168 次更新共 5376 张图。0、84、168 三版依次在相同 8 路进行评估，各最多 168 期。合计最多 9408 张计分图，另计自然尾段。结清不足时不得据部分时延推断完整时延。

正常结束或到时后，自动生成 E:\HQS\edge_full_joint\runs\results\REBUILD68\REBUILD68-analysis.zip。只回传该文件。进程已停止但需再次导出时执行下行。

~~~powershell
python -B -m training.deployment rebuild68 export
~~~

核对 manifest.json 的源码提交、引擎、配置、种子和期限。用 summary.json、status.json、assessment.json 及三份冻结结果核对终态、完整配对和时延。updates.jsonl 的 targets 每个样本只有一项，boot 为空。empty_costs、coverage_cost、terminal_cost 是空图、首次覆盖、最后一步之前的预测。slots.jsonl 保留本期成本、风险、真实到达与完成、在途、时延分解及覆盖和停止信息，另按四期块汇总各位置次数。未提交的训练样本不能算作已学习样本。

policy 中 before、covered 分别对应首次覆盖前和自覆盖起的前缀。阶段和节点的 tv 是相对各自合法均匀分布的总变差，gap 为最大最小有效分数差。位置项按阶段选择概率加权。没有可比较选择时记空，按图再平均。coverage_counts 和 stage_counts 为首次覆盖和终图的 22 个实际副本数，coverage_free_gib 和 free_gib 为全网 RAM、SSD 剩余量。原始布局路径、权重和断点不进入分析 ZIP。判断规则见[交接](AI_RESEARCH_REVIEW.md)。
