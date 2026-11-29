# EXP093 实际研究状态

更新：2026-11-30T00:28:03+08:00。当前已完成校准 1/18；正式D/S与T尚未启动。
这是新环境开发校准，不能称为新D/S已学会或T已通过。完整协议与参数依据见本目录。
校准决策：{'at': '2026-11-30T00:28:03+08:00', 'complete_cases': 1, 'expected_cases': 18, 'ranking': [], 'selected': None, 'training_started': False}。预算累计：{'attempted_gs': 60, 'completed_gs': 60, 'tail_seconds_attempted': 16, 'events': 355010, 'active_seconds': 48.850824599998305}。

|配置/模型/场景|旧布局后48h E2E(s)|一次更新后 E2E(s)|改善(ms)|K/R相对差|资源费R-K|K/R截尾|
|---|---:|---:|---:|---:|---:|---|
|work060.20261113.stable|0.361255|0.353256|+8.000|+2.265%|+0.040714|0/0|

原始每请求延迟、逐槽Reward、队列、完整世界及24/48h统计：runs/results/EXP093/calibration/。所有失败配置保留。
400ms是合成工作负载目标；CU未标定到具体硬件。24s微观窗口不是7200s逐任务全量重放。
代码基线：9c03dc92e533b329a1a3e6ffc23d5e1f782b994c。运行入口：python scripts/exp093_run.py --phase calibrate。
