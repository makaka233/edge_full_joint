# EXP094：冻结新D/S的真实部署时机学习



状态：**incomplete/stopped: RuntimeError('diagnostic failed/stopped; see runs\\results\\EXP094\\logs\\diagnostic.20261113.log; no automatic retry')**；更新 2026-11-30T11:55:46+08:00。

T正式训练：已完成672GS/668事实转移/1336梯度更新；独立评价：已完成五组同流。

目标是在任务时延与可靠性保持的条件下减少部署变化和资源代理成本。D一次产生28×32合法布局，S逐请求阶段调度，T选择KEEP/REDEPLOY。

work060、32节点/28阶段/3500用户、Finish-PF、24秒窗口/2小时宏观步/tail8秒均沿EXP093。E2E从已采集输入的到达到最终CPU完成，不含采集与结果下行。

EXP093两seed各5040GS、630D/40320S更新，四长期世界E2E约501.53→398.84ms。D/S独立质量通过；T因持续变化更新后462.74/456.26ms超过450ms而未运行。原失败及门槛不改。EXP094依据真实动作收益开启独立阶段。



## 冻结身份、目标与预算

只读源模型：{'20261113': {'path': 'runs/results/EXP093/seed20261113/last.pt', 'sha256': '5fe8c9ee792fbc0c977a11d6bda326641696334782e07cd41b3fee0eac77b016'}, '20261117': {'path': 'runs/results/EXP093/seed20261117/last.pt', 'sha256': '7375e7f966ef5e590685b7638d5062041d7cba7df138b014e9162db430057289'}}。正式T仅Seed13新last；Seed17仅恢复诊断。S target按原冻结评价契约复制online后保持不变；不声称与训练resume target相同。

T采用54维有限时域DDQN、gamma=1、lambda=1，训练效用=-C/C0-P/P0，固定正性能项，不是1%约束的数学保证。C0/P0只读新Seed13训练日志，尺度及SHA见scales.json。

每世界T参数冻结后采集167条事实经验，再334次更新；没有在线物理反事实择优，没有强制动作、最短保持或副本下限。每槽即使KEEP也生成一个候选。

实际预算：{'attempted_gs': 1694, 'completed_gs': 1694, 'events': 12208372, 'tail_seconds': 80, 'gradients': 1670, 'gradient_groups': {'smoke': 334, 'train.0': 334, 'train.1': 334, 'train.2': 334, 'train.3': 334}}；累计活动：{'active_seconds': 1609.6212842999958, 'jobs': [{'job': 'smoke', 'seed': 0, 'status': 'complete', 'at': '2026-11-30T11:27:54+08:00', 'reserved_seconds': 7020.0, 'elapsed_seconds': 164.1315789000073, 'pid': 8152, 'end': '2026-11-30T11:30:38+08:00', 'exit_code': 0, 'reason': None}, {'job': 'train', 'seed': 0, 'status': 'complete', 'at': '2026-11-30T11:31:47+08:00', 'reserved_seconds': 6845.5724453, 'elapsed_seconds': 602.4711870000174, 'pid': 33160, 'end': '2026-11-30T11:41:49+08:00', 'exit_code': 0, 'reason': None}, {'job': 'evaluate', 'seed': 0, 'status': 'complete', 'at': '2026-11-30T11:41:49+08:00', 'reserved_seconds': 6243.101258299983, 'elapsed_seconds': 816.6652434999996, 'pid': 35948, 'end': '2026-11-30T11:55:26+08:00', 'exit_code': 0, 'reason': None}, {'job': 'diagnostic', 'seed': 20261113, 'status': 'failed/stopped', 'at': '2026-11-30T11:55:26+08:00', 'reserved_seconds': 5426.436014799983, 'elapsed_seconds': 16.05729909997899, 'pid': 33692, 'end': '2026-11-30T11:55:42+08:00', 'exit_code': 1, 'reason': None}], 'includes_parent_overhead': True}。EXP093先前活动秒数：11814.620056900021。当前硬限制2016GS/2048梯度/2小时，且计入原12小时。

正式学习证明：{'complete': True, 'main_gs': 672, 'factual_transitions': 668, 'T_updates': 1336, 'D_updates': 0, 'S_updates': 0, 'DS_hashes': {'D': '115eca86eeae6335e4a7f0872e74a8f8e53ecd0ed99c0b4c7c222ca5f4a3ff44', 'S_online': 'dda4e3690ed5b694eabef33b310d58b47b958410aebca30028afe1ebeeb16b71', 'S_target': 'dda4e3690ed5b694eabef33b310d58b47b958410aebca30028afe1ebeeb16b71'}, 'regular_target_syncs': 20, 'initial_hash': 'f2ceffe5f143bbfc4290a175e0ebedb87cb5a76cf584ae7cd428cc8b3ef75dd0', 'last_hash': '61bcd519edf80440ea4f98c01708d3d7485d6e3492ee2db0aed1c65809c90c95', 'files': {'initial': '4f55ffa65bbc776ead603c656c901d4dae67ef51002d47beb1a9d243bfd3e091', 'last': 'e433ac4499823cf8f79d8036f91bfdd9743031fa0ca8b960df537e44d6c6679a', 'resume_latest': 'e433ac4499823cf8f79d8036f91bfdd9743031fa0ca8b960df537e44d6c6679a'}}。烟测使用独立世界，334次副本更新不计正式成果。



## 独立测试：统一last，不据测试调参

|策略|完成E2E ms|惩罚E2E ms|完成P99 ms|惩罚P99 ms|截尾/drop/末残留/严重|R/变化/no-op|初始费|持有费|后续switch|总费|

|---|---:|---:|---:|---:|---|---|---:|---:|---:|---:|

|initial|579.835|579.835|2103.574|2103.574|0/0/0/0|0/0/0|0.100865|33.890494|0.000000|33.991359|

|last|422.898|422.898|767.612|767.612|0/0/0/0|24/24/0|0.100865|38.963111|0.222885|39.286860|

|2h|417.086|417.086|742.695|742.695|0/0/0/0|167/157/10|0.100865|39.507172|0.739431|40.347468|

|24h|460.735|460.735|1318.371|1318.371|0/0/0/2|13/13/0|0.100865|39.201756|0.233189|39.535810|

|keep|579.835|579.835|2103.574|2103.574|0/0/0/0|0/0/0|0.100865|33.890494|0.000000|33.991359|



逐项验收：{'completed_e2e': False, 'penalized_e2e': False, 'censored': True, 'dropped': True, 'terminal': True, 'severe': True, 'fewer_changes': True, 'less_switch': True, 'no_more_total_cost': True}；综合通过=False。

initial→last差值（last-initial）：{'reward': 1.3072421725327734, 'task_e2e': -0.15693743810523286, 'task_penalized': -0.15693743810523286, 'p99': -1.3359623461987113, 'total': 5.295501288492169, 'switch': 0.22288525508154822, 'changes': 24}。

可行性不等于学习收益；费用降低而时延或失败超限属于不可行节省。只有一个新的独立世界，不支持统计收敛或广泛泛化。

initial保持行为：{'left_censored': False, 'complete_count': 0, 'complete_hours': [], 'median': None, 'mean': None, 'maximum': None, 'fraction_2h': None, 'ge24': 0, 'ge48': 0, 'ge72': 0, 'right_censored_hours': 336, 'actual_changes_per_day': 0.0, 'change_periods': [1], 'command_periods': [1], 'command_intervals_hours': []}。候选调用168次，BOOT单列；末段是右删失，不能算完成周期。

last保持行为：{'left_censored': False, 'complete_count': 24, 'complete_hours': [44, 76, 4, 6, 6, 38, 38, 6, 4, 2, 2, 8, 8, 4, 4, 14, 4, 2, 4, 2, 8, 2, 2, 2], 'median': 4.0, 'mean': 12.083333333333334, 'maximum': 76, 'fraction_2h': 0.2916666666666667, 'ge24': 4, 'ge48': 1, 'ge72': 1, 'right_censored_hours': 46, 'actual_changes_per_day': 1.7142857142857142, 'change_periods': [1, 23, 61, 63, 66, 69, 88, 107, 110, 112, 113, 114, 118, 122, 124, 126, 133, 135, 136, 138, 139, 143, 144, 145, 146], 'command_periods': [1, 23, 61, 63, 66, 69, 88, 107, 110, 112, 113, 114, 118, 122, 124, 126, 133, 135, 136, 138, 139, 143, 144, 145, 146], 'command_intervals_hours': [44, 76, 4, 6, 6, 38, 38, 6, 4, 2, 2, 8, 8, 4, 4, 14, 4, 2, 4, 2, 8, 2, 2, 2]}。候选调用168次，BOOT单列；末段是右删失，不能算完成周期。

2h保持行为：{'left_censored': False, 'complete_count': 157, 'complete_hours': [2, 2, 2, 4, 2, 2, 2, 2, 2, 2, 2, 4, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 4, 2, 2, 4, 2, 2, 2, 2, 4, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 4, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 4, 4, 2, 4, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 4], 'median': 2.0, 'mean': 2.127388535031847, 'maximum': 4, 'fraction_2h': 0.9363057324840764, 'ge24': 0, 'ge48': 0, 'ge72': 0, 'right_censored_hours': 2, 'actual_changes_per_day': 11.214285714285714, 'change_periods': [1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 96, 97, 98, 100, 101, 102, 103, 104, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 126, 127, 128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143, 144, 145, 146, 147, 148, 149, 151, 153, 154, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 168], 'command_periods': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127, 128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143, 144, 145, 146, 147, 148, 149, 150, 151, 152, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167, 168], 'command_intervals_hours': [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2]}。候选调用168次，BOOT单列；末段是右删失，不能算完成周期。

24h保持行为：{'left_censored': False, 'complete_count': 13, 'complete_hours': [24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24], 'median': 24.0, 'mean': 24.0, 'maximum': 24, 'fraction_2h': 0.0, 'ge24': 13, 'ge48': 0, 'ge72': 0, 'right_censored_hours': 24, 'actual_changes_per_day': 0.9285714285714286, 'change_periods': [1, 13, 25, 37, 49, 61, 73, 85, 97, 109, 121, 133, 145, 157], 'command_periods': [1, 13, 25, 37, 49, 61, 73, 85, 97, 109, 121, 133, 145, 157], 'command_intervals_hours': [24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24]}。候选调用168次，BOOT单列；末段是右删失，不能算完成周期。

keep保持行为：{'left_censored': False, 'complete_count': 0, 'complete_hours': [], 'median': None, 'mean': None, 'maximum': None, 'fraction_2h': None, 'ge24': 0, 'ge48': 0, 'ge72': 0, 'right_censored_hours': 336, 'actual_changes_per_day': 0.0, 'change_periods': [1], 'command_periods': [1], 'command_intervals_hours': []}。候选调用168次，BOOT单列；末段是右删失，不能算完成周期。

满足同样性能条件的简单基线：[]；其中总费低于T的：[]。

下一阶段：本轮T未达到综合目标；先按具体失败项研究，不能以减少部署次数掩盖性能或费用问题，不自动开启联合训练。



## 历史新模型基线与诊断（不作为本轮新测试）

EXP093 20261113/2h: E2E=0.367467s，惩罚=0.367467s，总费=42.842040，变化=163，截尾=0，严重=0。

EXP093 20261113/24h: E2E=0.374680s，惩罚=0.374680s，总费=41.441566，变化=13，截尾=0，严重=0。

EXP093 20261113/keep: E2E=0.419002s，惩罚=0.419002s，总费=34.384749，变化=0，截尾=0，严重=0。

EXP093 20261113/stable: 48h KEEP E2E=0.388099s，R=0.384707s。

EXP093 20261113/transient: 48h KEEP E2E=0.378817s，R=0.368511s。

EXP093 20261113/persistent: 48h KEEP E2E=0.963098s，R=0.462742s。

EXP093 20261117/2h: E2E=0.420743s，惩罚=0.420743s，总费=33.722596，变化=164，截尾=0，严重=0。

EXP093 20261117/24h: E2E=1.620181s，惩罚=0.913442s，总费=33.165406，变化=13，截尾=1494，严重=8。

EXP093 20261117/keep: E2E=142.805309s，惩罚=5.779494s，总费=27.613591，变化=0，截尾=17453，严重=99。

EXP093 20261117/stable: 48h KEEP E2E=0.349451s，R=0.350618s。

EXP093 20261117/transient: 48h KEEP E2E=0.374518s，R=26.997249s。

EXP093 20261117/persistent: 48h KEEP E2E=0.699720s，R=0.456263s。

Seed17短扰动时p13重部署之后长期KEEP暴露严重风险；不能据此推断T必然失败，也不能让该诊断重新阻止已授权Seed13试验。



## p15恢复诊断：同状态一次干预后KEEP

20261113：未完成。

20261117：未完成。



## 限制、复现与证据

CU仍为合成有效算力，不能等同某款处理器GHz；RAM/SSD为每副本配额抽象，不声称真实独占镜像字节。日内形状固定、相位随机，长期驻留/相关残差沿EXP093。本轮未修改环境或成本。24s代表窗口不等于完整两小时事件重放。

原Reward沿period_mean及原费用；T效用沿任务惩罚分子与资源总费，两者分别作图。已完成任务均值、原截止惩罚均值、末尾残留各自保留。

执行：python scripts/exp094_run.py --phase all；暂停：--phase pause；退出后恢复：--phase all --resume；只重绘报告：--phase report。

模型initial/last/resume_latest本地保存；完整账本worlds/、recovery.*.json；原始components/更新update_attempts.jsonl；预算budget.json、sessions.json；协议protocol.json、尺度scales.json；轻量证据compact/。

当前源码提交：d7f468243da9a0ed92f0ca2c6ee6ad215710a489。备份凭证backup_receipt.json；源EXP093及用户已有文件不覆盖。



![smoke](../../../runs/results/EXP094/figures/smoke.png)



![test.24h](../../../runs/results/EXP094/figures/test.24h.png)



![test.2h](../../../runs/results/EXP094/figures/test.2h.png)



![test.initial](../../../runs/results/EXP094/figures/test.initial.png)



![test.keep](../../../runs/results/EXP094/figures/test.keep.png)



![test.last](../../../runs/results/EXP094/figures/test.last.png)



![train.0](../../../runs/results/EXP094/figures/train.0.png)



![train.1](../../../runs/results/EXP094/figures/train.1.png)



![train.2](../../../runs/results/EXP094/figures/train.2.png)



![train.3](../../../runs/results/EXP094/figures/train.3.png)
