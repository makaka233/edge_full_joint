# ENV_IMPLEMENT01　实施与一次性验收协议

执行 [ENV_SPEC01](../ENV_SPEC01/AI_RESEARCH_REVIEW.md) 第 4、5 节。在项目根目录使用同一份源码。仅做环境与因果基准验收，D/S/T 的训练更新数为零。部署只改矩阵，时间、未完请求、队列与已派发目的地连续。

- 正式运行前以独立样本 126300 和已有容量规划器生成初始矩阵，固定用于全部正式轨迹。126301 用于程序自检，126302 用于单期试跑。不得依据正式需求重选。
- 正式种子 126401、126402、126403。每条各运行 normal 和 stress，同分布同种子共用外生到达，分布之间分报。正常组的唯一主基准为 static。每条 168 × 7,200 秒，末期后保持矩阵，继续同源流至评分请求结清。
- static 为分阶段静态布局和已有负载感知调度。whole 为整链静态布局与相同调度。plain 只换用 P3。periodic 和 adaptive 与 static 共用首装及调度，前者每 12 期采用候选，后者每期根据预测收益能否抵消费用决定是否采用。候选由已结束期的外生到达生成，两者共享。预测分数只用于决策。所有策略只按原始奖励结算。
- 连续 30 秒系统未完成请求严格大于 2,500 时立即停止该分支并保留状态。回落到 2,500 即重置计时。未结清的总体时延与回报留空。三条正常主基准均结清且不触发停算才通过持续服务验收。另报请求加权约 350 ms 目标、各类别及最差期、实际切换、调度选项和传输分量。不能以早停截面的均值排名，不根据排名修改参数。

```powershell
$r = "runs/results/ENV_IMPLEMENT01"
$env:OMP_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
python -B main.py --build-dir "$r/build01" prepare
python -B main.py --build-dir "$r/build01" physical --env-acceptance smoke --output "$r/smoke03"
python -B main.py --build-dir "$r/build01" physical --env-acceptance formal --output "$r/run01"
```

复现使用新的输出子目录保留首次记录。程序在 manifest.json 记录运行提交和首装信息。每条轨迹输出逐期记录和各分支的统计、矩阵及停算现场。

## 独立的派发核对

正式运行启动后另加的测量，仅使用预留自检种子 126301，不改变正式实验。调用 `python -B main.py --build-dir "$r/build01" physical --env-acceptance paired --output "$r/pairs01"`。用原始 24 维负载感知回调重放同一段 30 秒到达。对前 24 秒逐秒、逐阶段选第一个符合条件的派发，分别比较首选与次选、可同机且可跨机时的同机与首选跨机。只改这一次动作，其后恢复同一调度规则。核对此前所有派发、当前时刻、全部特征和候选掩码相同。两边均取得该请求实际终点后才计算差值。抽样按阶段与时间分层，不能外推为全网请求加权效应。
