# EXP116 冷启动版正式冻结对比

**研究状态　阶段性成果** · Git 标签 `milestone/exp116-cold-start-2384gs`

里程碑记录冷启动版 2,384 GS 检查点的 EXP116 八场景五方案冻结评价。360 条轨迹及 72 组配对已核验。结论适用于登记的两个种子、36 个实际环境及对应请求流。

回查入口见[运行协议](PROTOCOL.md)、[生效登记](../../runs/results/EXP116_FIVE_SCHEME_COLD_START/registration.resume02.json)、[完整核验](../../runs/results/EXP116_FIVE_SCHEME_COLD_START/completed_audit.json)、[逐轨迹结果](../../runs/results/EXP116_FIVE_SCHEME_COLD_START/comparison.csv)和[八张平均任务时延图](../../runs/results/EXP116_FIVE_SCHEME_COLD_START/figures/average_task_latency/)。登记、原始账本及图表保存在项目本地结果目录。

本轮使用冷启动版共同可恢复的 2,384 GS 权重，按原 EXP116 八场景水平比较 P1–P5。环境、种子、需求、原始 Reward 与费用口径沿用已登记协议。训练预算为 0 GS。P2 的历史聚合权重独立加载并重新运行，P3–P5 按原对照定义采用相应的现版模块。 [运行协议](PROTOCOL.md)

正式扫描执行提交为 `caf061e678557d76d190decc3c37afea8b2c8b14`，生效登记为 `registration.recovery01.json`。源训练提交为 `2d86f127effbe9536f611ed1dc4d9065115ccd0e`，逐种子的源权重路径和 SHA256 见登记文件。原比较执行提交为 `2faecfd45011f1418ed6c4ca264b11a03b651312`。上轮的请求身份和指标已纳入本轮登记，用于核验历史配对。 [评价分支](https://github.com/makaka233/edge_full_joint/tree/research/exp116-five-scheme-cold-start)

初次基线执行提交为 `537e59fe0f7517bb6b60af7d93d03be46208462a`。该版的调度调用计数仅覆盖 PyTorch 前向，新版 S 的冻结 NumPy 推理未被计入。四条已完成物理运行的轨迹因此未通过审计，共 672 个额外评价窗口，保留原日志和进度。修正计数后仅补跑这四条，首批两条 P2 和两条 P3 的成功回执继续用于正式汇总。

## 默认容量基线

两个种子的十条轨迹均完成 168 窗，逐请求身份与本轮各方案和上一轮相应任务一致。种子 `20261113` 共 64,344 条请求，`20261117` 共 117,361 条。十条轨迹的截尾、丢弃、终态积压和严重 Reward 窗口均为 0。逐请求惩罚时延与逐窗总费用的独立复算见 `baseline_ledger_audit.json`。

| 种子 | 方案 | 惩罚 E2E（ms） | P99（ms） | 平均 Reward | 总费 | 实际布局变化 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 20261113 | P1 | 337.301 | 502.807 | -3.5011 | 17.0501 | 0 |
| 20261113 | P2 | 372.340 | 587.289 | -3.8617 | 19.8615 | 153 |
| 20261113 | P3 | 339.226 | 505.283 | -3.5173 | 17.0501 | 0 |
| 20261113 | P4 | 352.585 | 522.384 | -3.6156 | 10.6205 | 0 |
| 20261113 | P5 | 337.134 | 501.350 | -3.5134 | 19.3747 | 38 |
| 20261117 | P1 | 319.679 | 541.954 | -3.3013 | 19.4841 | 10 |
| 20261117 | P2 | 370.908 | 678.171 | -3.8140 | 21.0982 | 106 |
| 20261117 | P3 | 327.008 | 559.610 | -3.3709 | 19.4841 | 10 |
| 20261117 | P4 | 339.161 | 583.401 | -3.4330 | 9.8839 | 0 |
| 20261117 | P5 | 319.658 | 541.840 | -3.3018 | 19.6135 | 20 |

与上一轮 P1 相比，本轮 P1 两种子的惩罚 E2E 分别减少 8.330 和 10.883 ms，总费分别从 16.0998 和 17.4436 增至 17.0501 和 19.4841。与同轮 P5 相比，本轮 P1 两种子的平均惩罚 E2E 分别高 0.167 和 0.021 ms，总费分别低 2.3246 和 0.1294。P2 的基线惩罚 E2E 与历史逐种子结果一致。

其余 350 条已登记场景任务在默认容量基线配对通过后启动。本节仅总结基线容量的实测结果。

## 中断与接续

2026-12-08 18:58（北京时间）按用户指示停止评价。已完成 292 条轨迹和 58 组完整五方案配对。当时的状态保存在 `user_stop_receipt.json`。

23:46 接续同一轮实验。复核了执行提交、登记输入和模型摘要，以及 292 张已有回执的任务身份和历史请求摘要。`registration.resume02.json` 继承此前登记，只将 6 个中断任务的输出改到 `jobs/resume02/` 和 `logs/resume02/`。这 6 条从首窗重跑，另有 62 条首次启动。停止前的中断账本与日志保留，已完成的 292 条以原始回执接续。对应的登记和回执摘要见 `resume02.preflight.json`。

当前接续入口如下。`run.lock` 由进程持有，已有主进程运行时请查看进度。

```powershell
$root = 'runs/results/EXP116_FIVE_SCHEME_COLD_START'
python -u -m comparison.exp116_frozen.run run --root $root --registration "$root/registration.resume02.json" --workers 6
```

360 张回执齐备后，`python -m research.EXP116_FIVE_SCHEME_COLD_START.verify_results` 会核查冻结状态、配对身份、已保留回执及六条重跑任务的逐请求台账。核验结果写入 `completed_audit.json`。

## 八场景完成结果与图表

2026-12-09 01:56（北京时间）完成 360 条冻结评价轨迹，共 60,480 个评价窗口，覆盖 36 个实际环境、43 个登记水平及 72 组五方案配对。请求身份与同组各方案及上轮对应任务一致。全部回执通过模型摘要、时机调用和零梯度检查，六条重跑轨迹的请求账本也已独立复算。汇总见 `completed_audit.json`。

以每个环境的两种子等权均值比较，P5 在 35 个环境取得最低平均完成 E2E，P1 在 1 个环境取得最低值。逐种子配对时，P1 相对 P5 的平均完成 E2E 中位差为 +0.096 ms，总费用的中位差为 −0.693。P1 在全部 72 组降低总费用，在 68 组提高原始 Reward。两者时延接近，图中的红、蓝折线多处重叠。

P1 相对确定性调度 P3 在 72 组的平均完成 E2E 均下降，中位差为 −2.518 ms，费用逐组相同。P1 的两种子平均原始 Reward 在 36 个环境中的 34 个最高，P4 的两种子平均总费用在全部 36 个环境最低。

40% RAM 的 P2 在种子 `20261113` 下有 26,706 条截尾请求、22,433 条终态积压和 89 个严重 Reward 窗口，惩罚 E2E 为 12.696 秒。其余 359 条轨迹的截尾、终态积压和严重 Reward 窗口均为零。全轮丢弃为零。

八张 300 dpi 图保存在 `runs/results/EXP116_FIVE_SCHEME_COLD_START/figures/average_task_latency/`。纵轴为各轨迹已完成请求的平均任务时延，单位 ms，每个点取两个种子的等权均值。S5 将 RAM 与 SSD 分面，RAM 面板使用对数时延轴保留 P2 异常点。绘图沿用上一轮 `research/EXP116_FIVE_SCHEME_FROZEN/plot_results.py` 的 `render_average_latency`，源码提交为 `28ab9b216511911aa9aa5be3c903c46340b69fdd`。此次输入为 `registration.resume02.json` 所指的本轮回执。

本轮产物位于 `runs/results/EXP116_FIVE_SCHEME_COLD_START/`。`progress.json` 记录已完成的轨迹数，`comparison.csv` 是逐场景、逐种子的结果，`paired_deltas.csv` 报告同一场景和种子下各对照相对 P1 的差值，`historical_deltas.csv` 报告各方案相对上一轮的差值。各任务的 `receipt.json`、`requests.jsonl.gz`、`periods.jsonl.gz` 保留权重校验与原始评价记录。CSV 的时延原始单位为秒。

实时结果汇总可在仓库根目录查看。

```powershell
$root = 'runs/results/EXP116_FIVE_SCHEME_COLD_START'
Get-Content "$root/progress.json"
Import-Csv "$root/comparison.csv"
```
