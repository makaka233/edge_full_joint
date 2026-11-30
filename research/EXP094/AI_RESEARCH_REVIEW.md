# ??????????

EXP094??????????T??672GS?668????1336??????????????????????????????????SHA256?????????????????????

????cohort????????requests???????????????????????????????????????????14GS???????????116GS???1810GS?1670????????1336+??334??tail112s?????29.224???????2016GS/2048??/2?????

Seed13 p15?36?KEEP????????E2E 360.304?353.820ms??????/????Seed17??????E2E 29.975880?0.350865s???E2E 16.425505?0.350865s???5624?0????825?0????22?0????CPU????941.080600?2.143941??2??(index1)??1?14???????????????D????????????T???????????T????????????????????tail????????

??T???????????2h????+1.39356%???1%?????157?24??????2.63%?????????initial??????????????????????????????????????????????4????24h?????p107??????????46h??????????endpoint_analysis.json?

??????c12d3d5?????b58c669???????/???????diagnostic_repair.json??????????????????????????????????????error.json??????????????????status.json?completion_audit.json???

---

# EXP094：冻结新D/S的真实部署时机学习



状态：**complete: all registered stages executed; scientific success is reported separately**；更新 2026-11-30T12:04:20+08:00。

T正式训练：已完成672GS/668事实转移/1336梯度更新；独立评价：已完成五组同流。

目标是在任务时延与可靠性保持的条件下减少部署变化和资源代理成本。D一次产生28×32合法布局，S逐请求阶段调度，T选择KEEP/REDEPLOY。

work060、32节点/28阶段/3500用户、Finish-PF、24秒窗口/2小时宏观步/tail8秒均沿EXP093。E2E从已采集输入的到达到最终CPU完成，不含采集与结果下行。

EXP093两seed各5040GS、630D/40320S更新，四长期世界E2E约501.53→398.84ms。D/S独立质量通过；T因持续变化更新后462.74/456.26ms超过450ms而未运行。原失败及门槛不改。EXP094依据真实动作收益开启独立阶段。



## 冻结身份、目标与预算

只读源模型：{'20261113': {'path': 'runs/results/EXP093/seed20261113/last.pt', 'sha256': '5fe8c9ee792fbc0c977a11d6bda326641696334782e07cd41b3fee0eac77b016'}, '20261117': {'path': 'runs/results/EXP093/seed20261117/last.pt', 'sha256': '7375e7f966ef5e590685b7638d5062041d7cba7df138b014e9162db430057289'}}。正式T仅Seed13新last；Seed17仅恢复诊断。S target按原冻结评价契约复制online后保持不变；不声称与训练resume target相同。

T采用54维有限时域DDQN、gamma=1、lambda=1，训练效用=-C/C0-P/P0，固定正性能项，不是1%约束的数学保证。C0/P0只读新Seed13训练日志，尺度及SHA见scales.json。

每世界T参数冻结后采集167条事实经验，再334次更新；没有在线物理反事实择优，没有强制动作、最短保持或副本下限。每槽即使KEEP也生成一个候选。

实际预算：{'attempted_gs': 1810, 'completed_gs': 1810, 'events': 12890935, 'tail_seconds': 112, 'gradients': 1670, 'gradient_groups': {'smoke': 334, 'train.0': 334, 'train.1': 334, 'train.2': 334, 'train.3': 334}}；累计活动：{'active_seconds': 1735.372537999996, 'jobs': [{'job': 'smoke', 'seed': 0, 'status': 'complete', 'at': '2026-11-30T11:27:54+08:00', 'reserved_seconds': 7020.0, 'elapsed_seconds': 164.1315789000073, 'pid': 8152, 'end': '2026-11-30T11:30:38+08:00', 'exit_code': 0, 'reason': None}, {'job': 'train', 'seed': 0, 'status': 'complete', 'at': '2026-11-30T11:31:47+08:00', 'reserved_seconds': 6845.5724453, 'elapsed_seconds': 602.4711870000174, 'pid': 33160, 'end': '2026-11-30T11:41:49+08:00', 'exit_code': 0, 'reason': None}, {'job': 'evaluate', 'seed': 0, 'status': 'complete', 'at': '2026-11-30T11:41:49+08:00', 'reserved_seconds': 6243.101258299983, 'elapsed_seconds': 816.6652434999996, 'pid': 35948, 'end': '2026-11-30T11:55:26+08:00', 'exit_code': 0, 'reason': None}, {'job': 'diagnostic', 'seed': 20261113, 'status': 'failed/stopped', 'at': '2026-11-30T11:55:26+08:00', 'reserved_seconds': 5426.436014799983, 'elapsed_seconds': 16.05729909997899, 'pid': 33692, 'end': '2026-11-30T11:55:42+08:00', 'exit_code': 1, 'reason': None}, {'job': 'diagnostic', 'seed': 20261113, 'status': 'complete', 'at': '2026-11-30T12:02:34+08:00', 'reserved_seconds': 5386.734355699999, 'elapsed_seconds': 48.05159580000327, 'pid': 27216, 'end': '2026-11-30T12:03:22+08:00', 'exit_code': 0, 'reason': None}, {'job': 'diagnostic', 'seed': 20261117, 'status': 'complete', 'at': '2026-11-30T12:03:22+08:00', 'reserved_seconds': 5338.682759899995, 'elapsed_seconds': 54.055297899991274, 'pid': 30828, 'end': '2026-11-30T12:04:16+08:00', 'exit_code': 0, 'reason': None}], 'includes_parent_overhead': True}。EXP093先前活动秒数：11814.620056900021。当前硬限制2016GS/2048梯度/2小时，且计入原12小时。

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

20261113: p15–36 KEEP/R完成E2E=0.360304/0.353820s，惩罚=0.360304/0.353820s，截尾=0/0，CPU终工作=7.048064/6.518921。第2阶段（index1）副本4→24；所有阶段列表：[6, 4, 7, 5, 6, 4, 5, 6, 7, 6, 6, 3, 5, 7, 5, 3, 3, 4, 20, 17, 14, 4, 8, 3, 3, 5, 3, 4]→[17, 24, 10, 7, 3, 3, 5, 5, 9, 5, 6, 5, 5, 7, 5, 3, 3, 4, 5, 4, 5, 5, 8, 1, 4, 8, 2, 3]。

20261113/K 首个此后cohort均无截尾的槽：15；距p15起点至该槽窗口结束：24物理秒/2宏观小时。这是回顾性截尾恢复描述，不保证队列已清空。

  p15: penalty=0.357975s，censor=0，CPU=6.029151，link=2.908481。

  p16: penalty=0.355200s，censor=0，CPU=2.882827，link=0.000000。

  p17: penalty=0.358522s，censor=0，CPU=2.469922，link=0.000000。

  p18: penalty=0.360239s，censor=0，CPU=5.969679，link=2.112627。

  p19: penalty=0.353767s，censor=0，CPU=2.749018，link=0.000000。

  p20: penalty=0.355033s，censor=0，CPU=0.811639，link=1.874003。

  p21: penalty=0.366731s，censor=0，CPU=4.941795，link=0.000000。

  p22: penalty=0.361759s，censor=0，CPU=5.271921，link=0.000000。

  p23: penalty=0.359565s，censor=0，CPU=4.559379，link=0.000000。

  p24: penalty=0.364374s，censor=0，CPU=4.400365，link=3.622152。

  p25: penalty=0.363770s，censor=0，CPU=4.647430，link=0.000000。

  p26: penalty=0.362365s，censor=0，CPU=5.142718，link=0.000000。

  p27: penalty=0.362555s，censor=0，CPU=8.601993，link=0.000000。

  p28: penalty=0.360460s，censor=0，CPU=8.225712，link=0.000000。

  p29: penalty=0.356684s，censor=0，CPU=1.767122，link=0.000000。

  p30: penalty=0.360180s，censor=0，CPU=2.755421，link=0.000000。

  p31: penalty=0.355497s，censor=0，CPU=4.416131，link=0.184769。

  p32: penalty=0.356724s，censor=0，CPU=2.344668，link=5.859777。

  p33: penalty=0.357417s，censor=0，CPU=4.594757，link=2.266948。

  p34: penalty=0.367837s，censor=0，CPU=10.898911，link=0.000000。

  p35: penalty=0.354629s，censor=0，CPU=3.056153，link=0.000000。

  p36: penalty=0.369356s，censor=0，CPU=7.048064，link=3.247840。

20261113/R 首个此后cohort均无截尾的槽：15；距p15起点至该槽窗口结束：24物理秒/2宏观小时。这是回顾性截尾恢复描述，不保证队列已清空。

  p15: penalty=0.349092s，censor=0，CPU=5.244938，link=3.673406。

  p16: penalty=0.349637s，censor=0，CPU=3.899636，link=0.000000。

  p17: penalty=0.350143s，censor=0，CPU=3.733799，link=0.000000。

  p18: penalty=0.349134s，censor=0，CPU=3.158530，link=2.094216。

  p19: penalty=0.348472s，censor=0，CPU=2.086512，link=0.000000。

  p20: penalty=0.351419s，censor=0，CPU=1.706579，link=1.874003。

  p21: penalty=0.359307s，censor=0，CPU=3.057877，link=0.000000。

  p22: penalty=0.357011s，censor=0，CPU=3.833150，link=1.713394。

  p23: penalty=0.358591s，censor=0，CPU=3.431625，link=0.000000。

  p24: penalty=0.357823s，censor=0，CPU=4.371422，link=3.402557。

  p25: penalty=0.357105s，censor=0，CPU=6.016001，link=0.000000。

  p26: penalty=0.351738s，censor=0，CPU=5.249655，link=0.000000。

  p27: penalty=0.354672s，censor=0，CPU=5.806781，link=0.000000。

  p28: penalty=0.351639s，censor=0，CPU=3.292985，link=2.325975。

  p29: penalty=0.349707s，censor=0，CPU=2.534281，link=0.000000。

  p30: penalty=0.352789s，censor=0，CPU=2.241112，link=0.000000。

  p31: penalty=0.353183s，censor=0，CPU=1.982515，link=0.726350。

  p32: penalty=0.351094s，censor=0，CPU=2.231127，link=3.165191。

  p33: penalty=0.355340s，censor=0，CPU=6.698251，link=2.250601。

  p34: penalty=0.357108s，censor=0，CPU=8.579127，link=0.000000。

  p35: penalty=0.350846s，censor=0，CPU=3.327161，link=0.000000。

  p36: penalty=0.363208s，censor=0，CPU=6.518921，link=3.247840。

诊断只说明指定旧状态及KEEP续策下当前候选的恢复能力；不进入Replay，不是T提前预测扰动恢复的证据。

20261117: p15–36 KEEP/R完成E2E=29.975880/0.350865s，惩罚=16.425505/0.350865s，截尾=5624/0，CPU终工作=941.080600/2.143941。第2阶段（index1）副本1→14；所有阶段列表：[2, 1, 6, 4, 1, 2, 7, 11, 10, 5, 3, 5, 1, 2, 1, 2, 1, 3, 11, 14, 12, 5, 4, 4, 2, 4, 3, 4]→[8, 14, 11, 4, 3, 2, 6, 5, 8, 6, 2, 6, 4, 8, 4, 2, 3, 1, 5, 5, 5, 5, 5, 4, 2, 8, 2, 3]。

20261117/K 首个此后cohort均无截尾的槽：None；距p15起点至该槽窗口结束：N/A物理秒/N/A宏观小时。这是回顾性截尾恢复描述，不保证队列已清空。

  p15: penalty=8.781125s，censor=162，CPU=252.693001，link=0.697985。

  p16: penalty=15.731393s，censor=263，CPU=366.982482，link=1.554010。

  p17: penalty=17.285095s，censor=285，CPU=440.619398，link=2.259928。

  p18: penalty=17.469667s，censor=262，CPU=474.416910，link=0.000000。

  p19: penalty=16.193660s，censor=212，CPU=417.408625，link=3.523753。

  p20: penalty=17.187177s，censor=235，CPU=402.199726，link=2.789215。

  p21: penalty=16.813697s，censor=245，CPU=410.044107，link=3.313454。

  p22: penalty=17.533854s，censor=251，CPU=415.903163，link=2.880986。

  p23: penalty=17.764833s，censor=310，CPU=532.329923，link=2.011914。

  p24: penalty=16.526621s，censor=288，CPU=611.397950，link=0.000000。

  p25: penalty=16.299948s，censor=297，CPU=699.179821，link=1.278734。

  p26: penalty=16.657062s，censor=270，CPU=744.760886，link=3.485467。

  p27: penalty=17.100053s，censor=249，CPU=758.703987，link=0.000000。

  p28: penalty=16.865465s，censor=268，CPU=801.802401，link=1.827244。

  p29: penalty=16.616346s，censor=270，CPU=849.730609，link=0.000000。

  p30: penalty=17.288449s，censor=260，CPU=874.751870，link=0.986160。

  p31: penalty=16.441453s，censor=216，CPU=832.379932，link=0.000000。

  p32: penalty=16.931315s，censor=223，CPU=790.798858，link=11.990868。

  p33: penalty=16.643941s，censor=208，CPU=741.339226，link=0.000000。

  p34: penalty=17.856212s，censor=279，CPU=802.552590，link=0.000000。

  p35: penalty=16.829261s，censor=272，CPU=850.987165，link=2.418777。

  p36: penalty=17.910938s，censor=299，CPU=941.080600，link=7.215300。

20261117/R 首个此后cohort均无截尾的槽：15；距p15起点至该槽窗口结束：24物理秒/2宏观小时。这是回顾性截尾恢复描述，不保证队列已清空。

  p15: penalty=0.362605s，censor=0，CPU=10.201488，link=0.712188。

  p16: penalty=0.354185s，censor=0，CPU=2.249171，link=0.000000。

  p17: penalty=0.340033s，censor=0，CPU=3.846529，link=2.195134。

  p18: penalty=0.358198s，censor=0，CPU=1.350840，link=0.233835。

  p19: penalty=0.348341s，censor=0，CPU=4.154474，link=3.523753。

  p20: penalty=0.344027s，censor=0，CPU=3.283738，link=2.789215。

  p21: penalty=0.359478s，censor=0，CPU=2.358826，link=3.143863。

  p22: penalty=0.337451s，censor=0，CPU=3.262464，link=1.684935。

  p23: penalty=0.358032s，censor=0，CPU=3.295274，link=2.013255。

  p24: penalty=0.354838s，censor=0，CPU=1.504133，link=0.000000。

  p25: penalty=0.367002s，censor=0，CPU=6.850774，link=0.000000。

  p26: penalty=0.359794s，censor=0，CPU=4.239397，link=0.000000。

  p27: penalty=0.351939s，censor=0，CPU=2.466393，link=0.000000。

  p28: penalty=0.345750s，censor=0，CPU=5.193032，link=1.827244。

  p29: penalty=0.344390s，censor=0，CPU=0.920230，link=0.000000。

  p30: penalty=0.333471s，censor=0，CPU=1.351633，link=0.000000。

  p31: penalty=0.345517s，censor=0，CPU=1.307269，link=0.000000。

  p32: penalty=0.344807s，censor=0，CPU=3.202063，link=8.872098。

  p33: penalty=0.343774s，censor=0，CPU=0.030405，link=0.000000。

  p34: penalty=0.344982s，censor=0，CPU=4.087565，link=0.000000。

  p35: penalty=0.357547s，censor=0，CPU=3.732535，link=2.420396。

  p36: penalty=0.348580s，censor=0，CPU=2.143941，link=4.708322。

诊断只说明指定旧状态及KEEP续策下当前候选的恢复能力；不进入Replay，不是T提前预测扰动恢复的证据。



## 限制、复现与证据

CU仍为合成有效算力，不能等同某款处理器GHz；RAM/SSD为每副本配额抽象，不声称真实独占镜像字节。日内形状固定、相位随机，长期驻留/相关残差沿EXP093。本轮未修改环境或成本。24s代表窗口不等于完整两小时事件重放。

原Reward沿period_mean及原费用；T效用沿任务惩罚分子与资源总费，两者分别作图。已完成任务均值、原截止惩罚均值、末尾残留各自保留。

执行：python scripts/exp094_run.py --phase all；暂停：--phase pause；退出后恢复：--phase all --resume；只重绘报告：--phase report。

模型initial/last/resume_latest本地保存；完整账本worlds/、recovery.*.json；原始components/更新update_attempts.jsonl；预算budget.json、sessions.json；协议protocol.json、尺度scales.json；轻量证据compact/。

当前源码提交：c12d3d53c6a328f5ae12b9772b749ad239982fa7。备份凭证backup_receipt.json；源EXP093及用户已有文件不覆盖。



![recovery.20261113](../../../runs/results/EXP094/figures/recovery.20261113.png)



![recovery.20261117](../../../runs/results/EXP094/figures/recovery.20261117.png)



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
