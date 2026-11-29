# EXP093 最终目标、实际执行与尚未完成工作

状态：**complete: D/S executed; new D/S quality or candidate repair evidence insufficient; T not launched**；更新时间 2026-11-30T04:10:26+08:00。
本轮使用新环境，正式学习收益只能来自同环境initial→last比较。校准成熟模型的结果不是新D/S学习成果。
冻结环境：work060。D/S和T以各自实际证明文件为准。
参数依据：[PARAMETER_BASIS.md](PARAMETER_BASIS.md)；总协议：[PROTOCOL.md](PROTOCOL.md)；条件学习：[LEARNING_PROTOCOL.md](LEARNING_PROTOCOL.md)。

|种子|完成训练GS|D更新|S更新|best GS|独立质量通过|
|---|---:|---:|---:|---:|---|
|20261113|5040|630|40320|2016|True|
final0: Reward -4.962735→-3.975193; 任务E2E 0.486105→0.367467s; P99 1.184975→0.697406s; last严重/截尾/drop/末残留 0/0/0/0。
final1: Reward -5.466966→-4.419194; 任务E2E 0.536927→0.416492s; P99 1.355536→0.645793s; last严重/截尾/drop/末残留 0/0/0/0。
|20261117|5040|630|40320|4032|True|
final0: Reward -5.216907→-4.335643; 任务E2E 0.524657→0.420743s; P99 1.210136→0.751392s; last严重/截尾/drop/末残留 0/0/0/0。
final1: Reward -4.600644→-4.008687; 任务E2E 0.453594→0.386954s; P99 1.286106→0.710147s; last严重/截尾/drop/末残留 0/0/0/0。

T尚未完成：不能把固定周期/KEEP比较或预登记规则称作T已学会。

校准预算：{'attempted_gs': 1080, 'completed_gs': 1080, 'tail_seconds_attempted': 288, 'events': 6622002, 'active_seconds': 885.2570079000143}。正式阶段活动累计：{'active_seconds': 11814.620056900021, 'T_active_seconds': 0.0, 'jobs': [{'id': 'estimate.0', 'job': 'estimate', 'seed': 0, 'at': '2026-11-30T00:47:50+08:00', 'status': 'complete', 'hard_seconds': 43200.0, 'pid': 36684, 'seconds': 16.103821199998492, 'exit_code': 0, 'end': '2026-11-30T00:48:06+08:00', 'reason': None}, {'id': 'train.20261113', 'job': 'train', 'seed': 20261113, 'at': '2026-11-30T00:51:17+08:00', 'status': 'stopped/error', 'hard_seconds': 43183.8961788, 'pid': 18120, 'seconds': 48.355047399993055, 'exit_code': 1, 'end': '2026-11-30T00:52:05+08:00', 'reason': None}, {'id': 'train.20261113', 'job': 'train', 'seed': 20261113, 'at': '2026-11-30T00:54:21+08:00', 'status': 'complete', 'hard_seconds': 43135.54113140001, 'pid': 22660, 'seconds': 4689.9364069, 'exit_code': 0, 'end': '2026-11-30T02:12:31+08:00', 'reason': None}, {'id': 'evaluate.20261113', 'job': 'evaluate', 'seed': 20261113, 'at': '2026-11-30T02:12:31+08:00', 'status': 'complete', 'hard_seconds': 38445.60472450001, 'pid': 34176, 'seconds': 884.2665640999912, 'exit_code': 0, 'end': '2026-11-30T02:27:16+08:00', 'reason': None}, {'id': 'diagnostic.20261113', 'job': 'diagnostic', 'seed': 20261113, 'at': '2026-11-30T02:27:16+08:00', 'status': 'complete', 'hard_seconds': 37561.33816040002, 'pid': 36052, 'seconds': 146.93129279999994, 'exit_code': 0, 'end': '2026-11-30T02:29:43+08:00', 'reason': None}, {'id': 'train.20261117', 'job': 'train', 'seed': 20261117, 'at': '2026-11-30T02:29:44+08:00', 'status': 'complete', 'hard_seconds': 37414.40686760002, 'pid': 32400, 'seconds': 4724.578568600002, 'exit_code': 0, 'end': '2026-11-30T03:48:28+08:00', 'reason': None}, {'id': 'evaluate.20261117', 'job': 'evaluate', 'seed': 20261117, 'at': '2026-11-30T03:48:28+08:00', 'status': 'complete', 'hard_seconds': 32689.828299000015, 'pid': 24392, 'seconds': 1155.4182418000128, 'exit_code': 0, 'end': '2026-11-30T04:07:44+08:00', 'reason': None}, {'id': 'diagnostic.20261117', 'job': 'diagnostic', 'seed': 20261117, 'at': '2026-11-30T04:07:44+08:00', 'status': 'complete', 'hard_seconds': 31534.410057200002, 'pid': 15592, 'seconds': 149.03011410002364, 'exit_code': 0, 'end': '2026-11-30T04:10:13+08:00', 'reason': None}]}。
实际物理计数：{'attempted': {'smoke': 8, 'evaluation': 2464, 'train': 10086, 'diagnostic': 360}, 'completed': {'smoke': 8, 'evaluation': 2464, 'train': 10085, 'diagnostic': 360}, 'events': 81446470, 'tail_seconds_attempted': 10728}。失败与恢复尝试保留在physical_attempts.jsonl。
环境准入修订见ENVIRONMENT_ADMISSION_NOTE.md：严格旧模型双通过结果保留；未修改20%/80ms或任何物理参数，旧模型迁移失败不单独阻止随机D/S学习。
本地模型best/last/resume按阶段保存；模型权重不上传。旧EXP081/086/090/091/092未改动。
复现/恢复：python scripts/exp093_run.py --phase all。安全暂停：python scripts/exp093_run.py --phase pause；恢复：同all命令加--resume，先核验此前子进程已退出。

## 原始校准证据与失败配置
# EXP093 原始校准证据

更新：2026-11-30T04:10:26+08:00。已完成校准 18/18；本节只报告校准，正式学习状态见报告开头。
这是新环境开发校准，不能称为新D/S已学会或T已通过。完整协议与参数依据见本目录。
校准决策：{'at': '2026-11-30T00:54:21+08:00', 'complete_cases': 18, 'expected_cases': 18, 'ranking': [{'candidate': 'work060', 'normal': True, 'useful': [False, True], 'normal_distance': 0.04273910165972861, 'eligible': False}, {'candidate': 'work070', 'normal': True, 'useful': [False, False], 'normal_distance': 0.002779159042634205, 'eligible': False}, {'candidate': 'work080', 'normal': False, 'useful': [False, False], 'normal_distance': 0.052298822161378294, 'eligible': False}], 'selected': None, 'training_started': False}。预算累计：{'attempted_gs': 1080, 'completed_gs': 1080, 'tail_seconds_attempted': 288, 'events': 6622002, 'active_seconds': 885.2570079000143}。

|配置/模型/场景|旧布局后48h E2E(s)|一次更新后 E2E(s)|改善(ms)|K/R相对差|资源费R-K|K/R截尾|
|---|---:|---:|---:|---:|---:|---|
|work060.20261113.persistent|0.496524|0.494560|+1.965|+0.397%|+0.185474|0/0|
|work060.20261113.stable|0.361255|0.353256|+8.000|+2.265%|+0.040714|0/0|
|work060.20261113.transient|0.387429|0.403036|-15.607|-3.872%|+0.307379|0/0|
|work060.20261117.persistent|0.984857|0.445322|+539.535|+121.156%|+0.105314|0/0|
|work060.20261117.stable|0.353266|0.345944|+7.322|+2.117%|+0.244276|0/0|
|work060.20261117.transient|0.355800|0.390079|-34.279|-8.788%|+0.002976|0/0|
|work070.20261113.persistent|0.576416|0.549404|+27.012|+4.917%|+0.189665|0/0|
|work070.20261113.stable|0.405106|0.405942|-0.835|-0.206%|+0.095560|0/0|
|work070.20261113.transient|0.433471|0.455675|-22.203|-4.873%|+0.297592|0/0|
|work070.20261117.persistent|4.900451|0.518580|+4381.871|+844.975%|+0.078702|1262/0|
|work070.20261117.stable|0.399548|0.396919|+2.629|+0.662%|+0.048110|0/0|
|work070.20261117.transient|0.414702|0.447929|-33.227|-7.418%|+0.015171|0/0|
|work080.20261113.persistent|0.666235|0.634379|+31.856|+5.022%|+0.255950|0/0|
|work080.20261113.stable|0.452339|0.453386|-1.047|-0.231%|-0.016629|0/0|
|work080.20261113.transient|0.519695|0.509587|+10.107|+1.983%|+0.271143|0/0|
|work080.20261117.persistent|27.886501|0.595634|+27290.866|+4581.815%|+0.116392|5873/0|
|work080.20261117.stable|0.452258|0.449903|+2.356|+0.524%|+0.042132|0/0|
|work080.20261117.transient|0.468372|0.506464|-38.092|-7.521%|-0.205935|0/0|

原始每请求延迟、逐槽Reward、队列、完整世界及24/48h统计：runs/results/EXP093/calibration/。所有失败配置保留。
400ms是合成工作负载目标；CU未标定到具体硬件。24s微观窗口不是7200s逐任务全量重放。
代码基线：9c03dc92e533b329a1a3e6ffc23d5e1f782b994c。运行入口：python scripts/exp093_run.py --phase calibrate。


![20261113.fixed.png](../../../runs/results/EXP093/figures/20261113.fixed.png)

![20261113.train.raw.png](../../../runs/results/EXP093/figures/20261113.train.raw.png)

![20261117.fixed.png](../../../runs/results/EXP093/figures/20261117.fixed.png)

![20261117.train.raw.png](../../../runs/results/EXP093/figures/20261117.train.raw.png)

![calibration.raw.png](../../../runs/results/EXP093/figures/calibration.raw.png)
