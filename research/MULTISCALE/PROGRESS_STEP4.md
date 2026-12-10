# 原生物理精度校准与短联合训练接入（2026-12-10）

指定历史基准：46676aa13c1702d09ba8d23ab5a6f89f88ebd87c；独立分支保护既有模型和训练日志。

## 已实现
- 在稀疏聚合器保留无拥塞服务链时延的累计代理值。旧粗步长的队列面积在288个请求等价量全部完成时错误给出0请求·秒。现新增free_flow_latency_mass和latency_proxy_mean，只用于诊断，不能直接作为D/T Reward。
- 原生KKT事件引擎与聚合模型共同请求轨迹的精度校准接口，P99仅由精细事件引擎计算；支持三条独立的冷初始完整轨迹与明确误差门限。
- 真实PyTorch历史D/S/12D Gate的短训联通测试脚本，每GS更新S、每8GS更新D和Gate，双种子各两个独立8GS回合；保留原始Reward、E2E、P99、截尾、冻结评价及参数变化。
- GitHub Actions在完整仓库中执行原生校准与短训，所有失败保留，fail-closed验收明确不认定7200秒或完整74D Agent-T已完成。

## 已验证与未完成
在隔离原型目录：54项pytest通过、2项缺少完整历史引擎而跳过；32节点/52链路/28阶段合成任务8周期57,600秒模拟约2.42秒，工作量守恒最大残差7.28e-12，峰值约162.4MiB。这并非真实原生校准结果。

本地未实际运行原始KKT vs fluid同请求配对、也未实际运行D/S/T神经网络短训；需要完整GitHub checkout及其依赖。即使GitHub Actions通过历史12维Gate优化器冒烟，也**不能**视为真实74维Agent-T与新7200秒连续环境的联合收敛。

禁止将不同独立8GS物理回合拼成连续Reward；禁止聚合队列面积或无拥塞服务时间代理直接用于认证长期E2E/P99与D/T回报。

## 复现
```bash
python -m pytest -q tests
python -m research.MULTISCALE.calibrate_native --shape synthetic32 --seeds 13 17 19 --out runs/results/MULTISCALE_STEP4_CI/native_accuracy.json
python -m research.MULTISCALE.short_native_joint --episodes 2 --seeds 20261113 20261117 --out runs/results/MULTISCALE_STEP4_CI/native_short_training.json
```

下一关键门槛：针对非空队列与年龄、到期截尾的独立真实E2E/P99校准，随后使真正74维T及D/S在同一168周期持续状态中联合学习。
