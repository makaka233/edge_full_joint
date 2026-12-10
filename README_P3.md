# P3：正式28阶段物理环境的可选精确加速和风险感知抽样审计

## 身份与研究边界

本包继承 P2 独立无模型工程、P0 真实独立超时和任务取消、P1 7200秒真实宏观时间及延迟 Reward、P2 独立审计和回退入口。**源头基准为 GitHub `46676aa13c1702d09ba8d23ab5a6f89f88ebd87c`，仅15个关键源文件核对了 Git blob SHA，不代表该 ZIP 等同完整 Git checkout。**

P3 没有覆盖或修改原 `edge_d/_engine/edge_rl/physics.py`、`edge_joint/adaptive_physics.py`、KKT公式、原 D/S/T 训练入口。原项目的旧24s+8s训练评分仍不兼容P0/P1的每请求独立超时。**任何正式长训仍然禁用。**

## 两个互不混淆的功能

1. `edge_joint.physical_rebuild.p3_exact_fast.FastExactPeriodSimulator`：严格执行全部真实事件，只缓存与阶段、接入节点、网络静态参数相关的调度观测，另对空资源加速 outstanding() 查询；在目前经检验的24列竞争观测下启动，其余模式退回原观测函数。部署切换时失效几何特征缓存；KKT、排队、超时、到达和账本没有被近似。
2. `edge_joint.physical_rebuild.p3_risk_sampling`：在**完整外生到达清单已经声明且可校验**的前提下，根据每24秒到达数量与服务CPU工作代理选取高风险必采块，其他块在固定四个时间层内无放回抽样；对请求数、失败数、总惩罚延迟做包含概率加权。**它只处理离线已有真值，无法产生物理后继状态、不能用于Reward、不能用于 D/S/T 训练。**

## 安装与复验

在包解压后的项目根目录执行：

```bash
python -m pip install -r requirements.txt
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q \
  tests/test_physical_rebuild_production.py \
  tests/test_physical_rebuild_macro_P1.py \
  tests/test_physical_rebuild_P2.py \
  tests/test_physical_rebuild_P3.py
```

在28阶段引擎上复跑240秒、20req/s的精确对照：

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -m research.PHYSICAL_REBUILD_P3.exact_benchmark \
  --seconds 240 --out /tmp/p3_exact_240.json
```

重做6条**新的独立合成7200秒需求**的完整参考＋离线抽样对照：

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -m research.PHYSICAL_REBUILD_P3.holdout_sampling \
  --out /tmp/p3_holdout.json
```

高开销的完整7200秒、20次请求/s物理对照（需独立检查运行预算）：

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -m research.PHYSICAL_REBUILD_P3.exact_benchmark \
  --seconds 7200 --out /tmp/p3_exact_7200.json
```

可以在 P1 正式参考入口中将默认构造器显式换成
`edge_joint.physical_rebuild.p3_runtime.make_exact_reference`，它返回真实 `FullPhysicalMacroRunner`，**不会偷偷缩短7200物理秒，也不会更改宏观计分和费用公式**。

## 原始结果与审计文件

- `P3_RESEARCH_REPORT.md`：参数、样本量、实测速度、失败和适用限制。
- `research/PHYSICAL_REBUILD_P3/evidence/P3_BENCH_240.json`：240秒精确配对。
- `research/PHYSICAL_REBUILD_P3/evidence/P3_BENCH_7200.json`：完整20req/s压力配对。
- `research/PHYSICAL_REBUILD_P3/evidence/P3_HOLDOUT.json`：6条新7200秒完整物理参考，逐请求结果，所有1152组采样比较，失败保留。
- `research/PHYSICAL_REBUILD_P3/evidence/P3_RISK_SAMPLE_EXPLORATORY.json`：P2四条已见负载上的探索性重分析，**不能混入独立holdout统计**。
- `research/PHYSICAL_REBUILD_P3/evidence/P3_PYTEST.log`：正式物理及P0–P3的完整自动回归。
- `P3_RESULTS.json` 与 `P3_SHA256_MANIFEST.json`：机器可读报告与文件指纹。

## 未解决的关键问题

1. **任意新D/S/T策略的快速7200秒后继物理状态推进没有实现。** 精确加速只是减少每个事件的计算成本，不减少总事件数量，不能当作长期训练加速500倍的方案。
2. 24秒抽样估计的平均E2E、P99和极少数超时仍可能发生严重误差。P3统计不生成真实状态，必须继续阻断训练。
3. P1仍保留整个长期历史的请求对象与逐请求惩罚延迟，长达168周期的高请求率物理参考有潜在的内存增长问题。尚未实现安全的有界内存原始记录归档，**不能将单周期72百秒成功推断为14天可训练**。
4. 本轮合成需求与固定调度不代表原2500–4500用户的用户生命周期、成熟学习型S和复杂背景任务联合分布。后续需要对同一冻结成熟模型进行等物理预算验证。

**不得修改历史原始Reward曲线来制造渐进收敛，不得将独立物理轨迹拼接为一条训练曲线。**
