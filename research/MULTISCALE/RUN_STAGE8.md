# Stage 8: 完整源码仓库中的独立运行说明

本轮成果的基线是 `makaka233/edge_full_joint` `46676aa13c1702d09ba8d23ab5a6f89f88ebd87c`，新功能位于 `research/dual-timescale-continuous-46676aa`，必须在该Git仓库根目录运行。独立ZIP是**新模块、测试和说明的覆盖包**，不是整个历史1.7GB仓库的无依赖副本。

## 目标区分

- `7200s demand epoch`：用户生命周期、负载中心、时段与宏周期每GS推进7200秒；这是**真实需求时间尺度**。
- `native 24s microprobe`：使用原始物理分配器和逐请求事件，计算抽样窗口中的真实E2E、P99以及S转移。
- `reward_sampled`：带有风险门控和统计置信区间的原生抽样目标。只能作为*采样模型实验*的训练信号，不等价于完整7200秒原生Reward。
- `reward_raw_full_7200`：始终保持`null`，不得用代理值补写。若需它，必须完成原生全7200秒逐请求模拟且完整截止结算。

## 流程

1. `python -m scripts.prepare_joint_inputs`，检查正式EXP112/114四份输入的身份指纹。
2. `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m pytest -q tests/test_representative.py tests/test_workload_risk.py tests/test_stage8_contract.py`。
3. `python -m research.MULTISCALE.calibrate_sampled --seeds 13 17 --factors 1.0 1.35 --out runs/results/MULTISCALE_STAGE8/calibration.json`。需要检查`estimate.status`和同请求192秒精细参考的误差；正常情形误差超过预先登记的80ms或出现截尾则停止。
4. `python -m research.MULTISCALE.representative_joint --seed 20261113 --gs 168 --stop-after 48 --root runs/results/MULTISCALE_STAGE8/smoke_20261113`。这是**工程中途前缀**，脚本返回非零代表没有完成正式168GS；只检查真实三个网络梯度/状态接口。
5. `python -m research.MULTISCALE.representative_joint --seed 20261113 --gs 336 --max-wall-seconds 3000 --root runs/results/MULTISCALE_STAGE8/seed_20261113`，另外对`20261117`独立重复。336包含GS168和GS336两个检查点及其独立冻结评价，各168GS训练轨迹身份不同。
6. `python -m research.MULTISCALE.stage8_summary --root runs/results/MULTISCALE_STAGE8 --gs 336 --out runs/results/MULTISCALE_STAGE8/acceptance.json`。未完成的种子保留现有原始前缀和错误日志，**不得默认重启直到成功或删除失败**。

## 物理与学习限制

原生S每个样本的事件/资源竞争与原仓库一致，但抽样窗口之间的长时间段不逐请求执行；物理队列连续性只在**每个被模拟的窗口内部**成立。每GS的`ResourceRiskLedger`是从原生窗口提供的CPU/链路/无线真实工作率推导的**有界大小预测状态**，可以触发拒绝，不是严格的真实队列上界，也不是E2E预测器。

研究团队必须保留`seed_*_train.jsonl`、`seed_*_probes.jsonl`、`seed_*_eval.jsonl`、`seed_*_eval_probes.jsonl`、`seed_*_updates.jsonl`，以及所有负向尖峰与被拒绝样本。图像不得平滑、裁剪负值或拼接独立轨迹。`D/S/T`更新为真实优化器动作，但若标签只来自代表性物理窗口，研究结论也必须限定为**采样式训练目标**。

## 未解决

- 高风险持续拥塞无法用无损固定内存的近似队列加以完整复原；这种GS必须拒绝或消耗精确物理预算。
- 192秒同请求验证仅是短时状态匹配的误差校准，不能冒充7200秒真实负载误差界。
- D/T条件净收益必须在同请求冻结评价和独立精确长时参考双重验证后，才能成为正式方法的证据。
- 若上述条件或168/336GS双种子独立改进不成立，必须判为未完成，不以绿色CI替代结论。
