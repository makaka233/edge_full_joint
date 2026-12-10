# P2：真实7200秒状态的安全快速路径与24秒统计抽样审计

本包在 P1 的独立28阶段工程上新增 P2 模块。P0/P1原代码及旧 `edge_joint/adaptive_training.py` / `physics.py` / KKT / Reward 均未覆盖。**截至本轮，尚无能对任意新 D/S/T 策略安全快速推进7200秒的通用方法；不得以统计抽样替代真实后继队列。**

## 已实现

- `p2_runtime.py`：显式模式 `FULL_REFERENCE`、`EXACT_CACHE`、`SAMPLE_FAST`（拒绝）；D/S/T训练入口一律拒绝，避免混合旧信用语义。
- `p2_exact_cache.py`：P1真实物理检查点、完整外生请求流、部署动作和矩阵的内容寻址缓存。只对闭包为空且无可变全局的静态函数 S 启用。缓存命中恢复**完整请求/资源/费用/延迟Reward**，不是预测。新策略、新矩阵、新需求需要重新运行。
- `p2_sampling.py`：以完整、已经结算的7200秒请求为基准，对300个24秒块分层抽样、按抽中概率估计请求数量、加权E2E/失败率/请求级P99，并输出误差及独立holdout报告。仅供离线校准，任何结果不能授权在线训练。
- `p2_idle.py`：当完整流可证明最后一个最大TTL内没有到达、且无长期背景/迁移任务时，证明下一边界的**实时请求活动数**为0；不因此推断整周期Reward。
- `p2_regeneration.py`：当已登记的完整流中存在长度不少于最大TTL的无到达间隔，在无背景任务且调度决策与请求编号无关的条件下，从最后一次确定空闲处重放到7200秒边界。只恢复活动请求和CPU/链路工作状态，**不恢复原全局请求ID、累计Reward或P1完整检查点**；长时间连续高负载不适用。

## 安装

本 ZIP 若为 overlay 版，先准备 `46676aa` 已恢复、哈希匹配的正式物理源码，再将 overlay 内容复制到项目根目录。独立工程 ZIP 已同时包含 P30 恢复源码及 P0/P1/P2，实际恢复的物理核心均通过与 `46676aa` 对应文件哈希核对；**不等于完整Git checkout，也不包含历史模型权重。**

```bash
python -m pip install -r requirements.txt
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q \
    tests/test_physical_rebuild_production.py \
    tests/test_physical_rebuild_macro_P1.py \
    tests/test_physical_rebuild_P2.py
python -m research.PHYSICAL_REBUILD_P2.smoke --output p2_sampling.json
python -m research.PHYSICAL_REBUILD_P2.cache_smoke --out p2_cache.json
python -m research.PHYSICAL_REBUILD_P2.regeneration_smoke --out p2_regeneration.json
python -m research.PHYSICAL_REBUILD_P2.throughput_benchmark --out p2_load.json
# Optional: one full 7200s synthetic 20 req/s stress (previously ~83s wall time)
P2_STRESS_OUTPUT=p2_20rps_full.json python -m research.PHYSICAL_REBUILD_P2.full_rate_7200
```

P1验证：44项；P2新增：29项；合计73项。本轮独立物理抽样实验：4条真实7200秒合成低速/突发请求轨迹，另外1条20req/s×7200s完整合成压力基准（144891请求，单副本弱布局，并非原用户计划或成熟学习策略）。

## 重要限制

1. 统计抽样实验在**已得到真实完整轨迹**后对请求结果离线抽样，尚未演示使用4/8/16/32个真实短片段得到可靠7200秒后继状态。
2. 新布局、S权重改变、随机流不同或背景长期状态不同，不能命中精确缓存。状态可变的S缓存被拒绝。
3. `ExactMacroCache` 目前禁用 `advance_demand=True`，因为新随机需求过程必须由下一期的权威状态快照严格恢复；需求演化应走 FULL_REFERENCE。
4. 空闲间隔重放只可产生已校验的实时资源工作量，不可代替缺失的宏观Reward账本；不适用于长期背景任务、任意可变S或无空闲高负载。
5. 单次真实20req/s完整7200s基准耗时83.44秒，说明完整仿真不能直接替代大规模联合训练中的高效状态估计。
6. 当前不可将P2接入5040GS×5正式训练；下一步关键技术缺口仍是**经过完整高负载验证的动态状态近似**。
5. 原始数据、失败的统计估计和准确性限制保存在研究证据目录。实验负载不是用来人为证明 D/T 更好的环境。
