# DST_FORMAL_5040 五种子联合训练交接

**本轮于 2026-12-07 23:17（北京时间）按负责人指示停训。五个种子最后共同完成并保存的检查点是 4,400 GS。** 固定需求 A 上，4,400 GS 的平均惩罚 E2E 为 344.62 ms，比 4,064 GS 再降 1.35 ms（0.39%），平均总费用从 16.29 升到 17.18。证据支持 A 上的后期收益收窄。跨需求收敛和 5,040 GS 终点没有实测结果。 [停训记录](../../runs/results/DST_FORMAL_5040/resume_01/user_stop.json) · [固定 A 五种子统计](../../runs/results/DST_FORMAL_5040/resume_01/report/frozen_A_means.csv)

## 运行身份与停点

- **执行源码**为 `research/dst-improved-from-zero-5040` 的 `3b9a22c52f847086ee442e3d10ef5319e896af1c`。本机为 Windows、Python 3.11.7、CPU Torch 2.11.0、NumPy 2.4.6、SciPy 1.17.1。正式计划为五个随机初始化种子 20261113–20261117，每个训练 5,040 个事实物理窗口，五路并行。训练配置沿用源分支的 `online_improvements`。 [执行源码](https://github.com/makaka233/edge_full_joint/tree/3b9a22c52f847086ee442e3d10ef5319e896af1c) · [登记与恢复指纹](../../runs/results/DST_FORMAL_5040/resume_01/run.json)
- **学习日程**沿用原生八窗 D/S 回合和连续 168 窗 T 轨迹。先进行 64 GS D/S 准备，随后 T 在首条轨迹的前 32 窗观察固定重部署，再进入自主 KEEP/REDEPLOY。首个连续周期结束于 368 GS，随后启用 T 的有界队列交互输入。D 在每条连续轨迹的第 56、136 期做额外物理配对输出层更新。T 用本种子已结算的配对做收益差校准，首次使用 63 对，之后每 21 对重新拟合。S 保持逐请求逐阶段调度和原训练更新。 [正式入口](../../scripts/train_formal_joint.py) · [运行时序](../../edge_joint/paired_runner.py) · [T 校准实现](../../edge_joint/online_timing_calibration.py)
- **首次中断**发生在首个 368 GS 可续训文件写出前，五个进程均收到 Windows 控制台关闭信号。96 GS 文件只支持冻结评价。五种子从各自的 32 GS 完整预热状态恢复至 `resume_01`，首段 32 个已结算窗原样纳入该分支统计。首次中断中超出 32 GS 的原始日志留在原目录，未与续训分支叠加计数。 [首次中断日志示例](../../runs/results/DST_FORMAL_5040/seed_20261113.log) · [本地恢复入口](../../runs/results/DST_FORMAL_5040/resume_01/resume.py)
- **最终停训**为人为结束进程。启动器通用回执中的 `error` 和退出码 `15` 对应这次显式停止。五个种子均未触发训练自动安全停机。末尾未完整结束的物理轨迹只有已结算前缀，不能据此填写终态积压。 [通用回执](../../runs/results/DST_FORMAL_5040/resume_01/outcomes.json) · [逐种子覆盖账](../../runs/results/DST_FORMAL_5040/resume_01/report/coverage.json)

| 种子 | 最后完整更新块 GS | 连续已结算账本范围 | 可续训检查点 GS |
| --- | ---: | ---: | ---: |
| 20261113 | 4,464 | 1–4,471 | 4,400 |
| 20261114 | 4,464 | 1–4,471 | 4,400 |
| 20261115 | 4,416 | 1–4,420 | 4,400 |
| 20261116 | 4,448 | 1–4,453 | 4,400 |
| 20261117 | 4,464 | 1–4,469 | 4,400 |

已结算训练记录合计 **22,284 个事实窗**，逐种子从第 1 GS 连续无缺口。记录中严重 Reward 窗（原始 Reward ≤ −20）、截止截尾和丢弃均为 0。最差窗为种子 20261115 的第 14 GS，Reward **−7.747812**。训练中附加的配对仿真及冻结评价均单列，未加入主 GS。 [逐窗原始数据](../../runs/results/DST_FORMAL_5040/resume_01/report/training_raw.csv)

## 固定需求 A 的审核结果

13 个共同检查点，每点五次完整冻结评价。全部 65 次使用 `EXP115.20261113.test.0` 的同一批 64,344 个请求和 168 窗。对比原记录中 168 个逐窗外生请求指纹，全部一致。将这些指纹用换行拼接后的 SHA256 为 `8ca8b8cfdbaa3d5a4f61e6f33c77057e8d5e1e1a68ad547ddc7c430fcba9ff98`。表中平均惩罚 E2E 和 P99 先按每个种子的全请求计算，再做五种子等权平均。原始 Reward 在各轨迹内逐窗等权平均。总费用包含首次部署、持有和后续切换。 [逐种子评价 CSV](../../runs/results/DST_FORMAL_5040/resume_01/report/frozen_A.csv) · [逐窗评价 JSON 示例](../../runs/results/DST_FORMAL_5040/resume_01/training/episodes/paired/20261113/holdout/gs_4400.json)

| 检查点 GS | 原始 Reward ↑ | 惩罚 E2E（ms） | P99（ms） | 总费用 | ≤350 ms |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 368 | −4.0519 | 395.19 | 787.93 | 8.293 | 0/5 |
| 704 | −3.7655 | 367.26 | 555.78 | 12.090 | 0/5 |
| 1,040 | −3.6795 | 357.85 | 530.81 | 13.175 | 1/5 |
| 1,376 | −3.6119 | 350.18 | 518.55 | 14.719 | 3/5 |
| 1,712 | −3.6165 | 350.80 | 521.27 | 14.374 | 2/5 |
| 2,048 | −3.6307 | 352.09 | 528.46 | 14.576 | 1/5 |
| 2,384 | −3.6292 | 352.00 | 524.50 | 14.613 | 2/5 |
| 2,720 | −3.6006 | 348.36 | 517.70 | 15.807 | 3/5 |
| 3,056 | −3.5880 | 347.25 | 515.57 | 15.670 | 5/5 |
| 3,392 | −3.6118 | 349.84 | 521.14 | 15.148 | 3/5 |
| 3,728 | −3.5953 | 348.00 | 517.33 | 15.536 | 4/5 |
| 4,064 | −3.5800 | 345.96 | 513.89 | 16.293 | 5/5 |
| **4,400** | **−3.5708** | **344.62** | **511.49** | **17.177** | **5/5** |

368 GS 的种子 20261114 在第 82 窗出现了唯一一个严重 Reward 窗（−20.203304）。其余 64 次评价均无严重窗。65 次评价的截尾、丢弃和终态积压均为零，因而这里的实际完成平均 E2E 与惩罚平均 E2E 一致。后期出现回退，4,400 GS 的总体均值在本轮 A 评价中最好。4,064 至 4,400 GS 的费用净增 0.883，其中平均持有费从 16.165 增至 17.060，后续切换费从 0.081 降至 0.067，平均实际矩阵变化从 16.4 次降至 15.2 次。当前停训为观察 A 后作出的运行决定，未预登记平台期阈值。 [冻结评价曲线](../../runs/results/DST_FORMAL_5040/resume_01/report/frozen_A.png)

| 4,400 GS 种子 | 原始 Reward | 惩罚 E2E（ms） | P99（ms） | 总费用 | 矩阵实变次数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 20261113 | −3.5750 | 345.632 | 512.496 | 16.100 | 18 |
| 20261114 | −3.5755 | 345.099 | 511.167 | 17.321 | 12 |
| 20261115 | −3.5751 | 344.929 | 510.881 | 17.377 | 14 |
| 20261116 | −3.5633 | 343.451 | 511.472 | 17.761 | 15 |
| 20261117 | −3.5653 | 343.982 | 511.415 | 17.323 | 17 |

## 权重、原始记录与完整性

`resume_01/snapshots/<seed>/` 分别保存 368、704、1,712、3,056、4,400 GS 检查点。五份 `4400.pt` 已从本地载入并核对种子、`checkpoint_gs=4400`、`cycle=12` 与状态字段。各自等于相应工作目录的 `last.pt`。每份含 D/基线优化器、S 和 T 的在线与目标网络及优化器、Replay 和随机数状态。主 GS 中含 2,216 个原生 D/S 窗和 2,184 个连续 T 窗。每个种子累计原生 D/S/T 优化分别为 **277 / 17,728 / 4,224 次**，另有 **26 次 D 物理配对更新**和 **273 对 T 校准样本、11 次重新拟合**。本次交接核验了文件可读和恢复字段，未启动 4,400 GS 之后的续训测试。 [检查点根目录](../../runs/results/DST_FORMAL_5040/resume_01/snapshots/) · [更新日志示例](../../runs/results/DST_FORMAL_5040/resume_01/training/workers/paired/20261113/online_deployment.jsonl) · [T 校准日志示例](../../runs/results/DST_FORMAL_5040/resume_01/training/workers/paired/20261113/online_timing.jsonl)

| 种子 | `4400.pt` 的 SHA256 |
| --- | --- |
| 20261113 | `65e2960bd6996a4d44757f7e0154261e44d253bf871a1d226c1295779fd52248` |
| 20261114 | `7c1ac73b2fc98af53f18bf4557ae668bee501920a98748a6670f3e93a5d70c6a` |
| 20261115 | `42515d3e00e3212430e828bd2d92a474fc730a3fadfe2abafa6ab2eee8650096` |
| 20261116 | `2ea57ecbbfbbc01092329d7900bbda91dffbb3dc461380ef093c4fe4bf387194` |
| 20261117 | `fecc1da429adb01009b986e30780c1fd7960a9646d598a241bf5794144225cc7` |

原始训练和展示数据均储存在本地实验目录。两张 40 GS 图先按同一 GS 计算五种子等权均值，再用当前及此前 39 个 GS 求滑动平均，覆盖所有种子均有记录的 1–4,400 GS 的绘图快照。图中浅色为逐 GS 均值，深色为滑动均值。训练流包含不同物理轨迹，固定需求比较以冻结评价为准。 [未平滑 Reward 图](../../runs/results/DST_FORMAL_5040/resume_01/report/training_raw_reward.png) · [未平滑时延图](../../runs/results/DST_FORMAL_5040/resume_01/report/training_penalized_e2e_ms.png) · [40 GS Reward 图](../../runs/results/DST_FORMAL_5040/resume_01/trend_40gs/mean_reward_40gs.png) · [40 GS 时延图](../../runs/results/DST_FORMAL_5040/resume_01/trend_40gs/mean_penalized_e2e_40gs.png)

## 复核步骤

从仓库根目录使用与执行提交一致的源码。需要能访问上面登记的本地 `runs/results/DST_FORMAL_5040/` 目录。GitHub 提供源码与本交接，模型和原始结果按仓库约定存放在本地。

1. 运行 `python -m scripts.prepare_joint_inputs --check-only` 检查冻结输入，用下列 PowerShell 命令核对五份末次权重的 SHA256。

   ```powershell
   $run = 'runs/results/DST_FORMAL_5040/resume_01'
   Get-ChildItem "$run/snapshots/*/4400.pt" | Get-FileHash -Algorithm SHA256
   ```

2. 用已结算原始日志重算训练账与 A 汇总。下面的命令已执行，所得 `coverage.json`、`training_raw.csv`、`training_pointwise.csv`、`frozen_A.csv`、`frozen_A_means.csv` 与 `post_budget_physics.csv` 均与原报告字节一致。为重复复算选择新的输出目录。 [本轮复算目录](../../runs/results/DST_FORMAL_5040/resume_01/review_recompute/)

   ```powershell
   python -m scripts.report_long_training --stage-root "$run/training" --target 5040 --output "$run/review_recompute_02" --seeds 20261113 20261114 20261115 20261116 20261117
   ```

3. 如需验证物理重放，使用下列命令把五个 4,400 GS 检查点在 A 需求上冻结复评。逐期核对 `flow_hashes.json` 与原记录的 `external_step_hashes`，再核对请求数、时延、P99、费用和故障。该命令会创建新的评估账，本交接未执行这一步。 [冻结复评入口](../../scripts/joint_compare_frozen.py)

   ```powershell
   $models = foreach ($seed in 20261113..20261117) { '--checkpoint'; "$run/snapshots/$seed/4400.pt" }
   python -m scripts.joint_compare_frozen @models --policy joint --demand-seed 20261113 --case-index 0 --periods 168 --output "$run/review_physical_A_4400"
   ```

## 审核边界

- 本轮固定评价只覆盖 A。正式入口原计划在训练完成后运行独立需求评价，本次主动停训后该流程未运行。本轮的 4,400 GS 权重仍需在 B、EXP115 test.2 及新需求上冻结验证。
- 五个种子共享 A 的同一条物理到达流，支持观察初始化差异。平台期判断的依据为 A 的收益收窄和持有费变化。现有日志无法单独归因于 D、S 或 T，也无法估计再训练到 5,040 GS 的收益。
- 本轮结果编号 `DST_FORMAL_5040` 对应原始目标预算。汇总 CSV 中 4,736 和 5,040 GS 是零覆盖的计划行。报告终点、可复用模型和效果对照统一标记 **4,400 GS**。审阅时保留 368 GS 的严重窗和所有已结算的停训前缀。
