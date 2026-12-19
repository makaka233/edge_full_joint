# REBUILD68　Windows 远端验收操作与复核

[交接与限制](AI_RESEARCH_REVIEW.md) · [固定配置](../../configs/rebuild68.json) · [实现版本](https://github.com/makaka233/edge_full_joint/commit/9e0e11c2aecdff8d3cd4f2acea5bd450a1753bc4)

## 2026-12-19 已完成验收的只读复核

正式运行提交为 96560e20bd3b8731b9d4582dd18f23ec0add4dc6。[回传包](../../runs/results/REBUILD68/REBUILD68-analysis.zip) 的 SHA-256 为 44ec4d27f647a5f5d91d2a6e7efbe6362a680d8580c162cefb2aa8320e5f6fe1。以下为现有记录的核算。后面的同步与启动步骤保留作历史复现说明，未安排第二次训练。

1. 核对 ZIP 全部成员 CRC、manifest.json 的运行提交、配置内容及文件哈希、DLL 哈希和[固定对照清单](../../runs/results/REBUILD63/fixed/manifest.json)。确认首两批通过、更新号连续 1 至 168、每批 32 张图、三版均有 8 条终态。status.json 与 assessment.json 结果一致。
2. 按 seed、period 连接 updates.jsonl 的 samples 和 train/slots.jsonl 含 lane 的记录。5,376 个键一一对应，核对路号、版本、单项实测或下界标签、空图单标量、空后继预测、每批失败数和奖励。最大重放误差约 $1.17\times10^{-7}$。按环境逐期差分已完成时延与在途年龄之和，除以 880200 复核成本。训练和冻结逐图核对计分到达守恒、覆盖时及终图副本数，逐块核对位置计数按节点求和与逐图阶段计数累计相等。
3. 从 [REBUILD63 已结清 R1](../../runs/results/REBUILD63/fixed/) 同种子记录取末行全期到达数 $N_e$，原运行提交为 68facab86b0e1131881f58d1cbfdd10fa29f13a0。每版按种子、期号对照双方已走完的相同边界。0、84、168 版本分别有 108、101、147 个完整边界，累计到达及八类计数全部吻合。每条最后的不足两小时区间不作整期配对。开放到达独立于部署，跨期不删除已到达任务。
4. 记停算时已完成时延之和为 $D_e$、仍在途请求当前年龄之和为 $A_e$。若保持此前历史继续运行至全期结清，新增等待和新到达请求的时延非负。因而两周按请求合并平均时延至少为 $\sum_e(D_e+A_e)/\sum_e N_e$。对每条轨迹，首次在保存的期末或停算时观测到 $D_e+A_e\ge N_e\times1\,\mathrm{s}$ 的期号见下表。该边界只能定位到所在期，不能识别导致问题的具体动作。

| 留出种子 | 初始触发小时 | 第 84 次触发小时 | 第 168 次触发小时 | 终点用尽亚秒预算的期号 | 终点全程均值下界，秒 |
|---|---:|---:|---:|---:|---:|
| 59000000 | 53.69 | 32.36 | 4.24 | 2 | 3.498 |
| 59000016 | 5.94 | 14.18 | 77.95 | 18 | 20.117 |
| 59000032 | 15.66 | 29.04 | 37.85 | 15 | 6.635 |
| 59000048 | 37.94 | 11.86 | 31.84 | 3 | 7.700 |
| 59000064 | 6.60 | 46.50 | 52.51 | 13 | 10.642 |
| 59000080 | 16.47 | 15.60 | 26.29 | 2 | 8.739 |
| 59000096 | 48.18 | 34.10 | 55.90 | 8 | 6.683 |
| 59000112 | 40.21 | 24.05 | 16.34 | 8 | 3.325 |

按 [risk.hpp](../../simulation/native/risk.hpp) 核对 24 条冻结路径均为 reason=2，滚动两小时内计分在途数至少 73,350 的累计时长达到 3,600 秒。初始及终点的比较以环境种子配对，不能将晚触发计作平均时延改善。

按图平均 before 和 covered 内有选择余地的阶段、节点 TV。用首次覆盖时索引和核验总数 3115+3511 除以终图总数 3218+3620 得到 96.90%。另计两类数量都没有增加的图数。按[原分组](../REBUILD63/PROTOCOL.md)使用零起算索引阶段 0、3、6、9、12、15、18、20，核验为对应序号加一。Critic 相关性仅在当期完整记录计算，三种预测与同一 cost 比较。最后 42 次更新的符号检查使用 pre_coverage_advantage 和 covered_advantage 的乘积。两段均值同号不能代替逐边优势或梯度方差的检验。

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
