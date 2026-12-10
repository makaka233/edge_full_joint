# 第六轮：原生准确结算与可加速KKT的双时间尺度仿真架构

**原始基准：** `46676aa13c1702d09ba8d23ab5a6f89f88ebd87c`；开发仅限 `research/dual-timescale-continuous-46676aa`，历史结果不改动。

## 0. 本轮架构决策

以前的 `NativeSparseFluid` 能保证任务量和资源工作量守恒，但不能唯一恢复请求完成时间、P99和实际截止情况。因此：

- **不能再让流体代理值产生D/T训练Reward**；只作为负载估计、辅助决策和诊断。
- **只接受真实事件引擎在当前策略和完整实际队列下的逐请求结算**。不允许独立8GS回合冒充168周期连续状态。
- 新的跨尺度层不使用“24秒E2E×300”或者把24秒的物理状态直接跳到7200秒之后。
- 在真实需求、真实负载下，一次完整7200秒的精细事件仿真可能仍然昂贵。这是需量化的工程限制，不可提前宣称5040GS训练已可低成本完成。

## 1. 已实现：精确事件驱动的长期主状态

### `exact_stream.py`

- `ExactStreamingMixin`在原生`PeriodSimulator`上保留未完成请求、CPU/有线/无线作业、KKT事件回调。
- **只删除已完成请求对象**与generation过期的资源事件。持续拥塞下活跃作业仍必须真实存在。
- 请求ID单调唯一，避免删除旧请求后`len(requests)`被重用。
- `max_active`、`max_heap`和每微窗口事件上限超出时抛错，绝不把超限仿真伪装成准确完成。
- 允许显式`stream_training=True`和真实S经验消费回调；经验在每个微窗口进入Replay，未完成任务不能伪造`terminated=True`。

### `exact_macro.py`

- 一条真实事件队列，D/T每7200秒决策；S可以按24秒子窗口采集实际逐阶段经验。
- 2小时宏周期到达数据可分块生成，避免预存完整14天外生请求对象。
- 第`k`期请求按真实`end(k)+tail`截止，在第`k+1`期物理时间到达截止后**延迟结算**。该截止之前的新部署与新S策略实际影响在途任务的后续执行。
- 完成任务的真实E2E和P99由请求完成时间计算；截止仍未完成者记`deadline-arrival+failure_penalty`；不重置物理队列。
- Holding cost严格按每宏周期账单，Switch cost严格按一次`redeploy()`事件；不能隐式把旧24秒费用乘300。
- 原始Reward公式：`-(delay_weight × cohort_penalized_mean + holding + switching)`。
- `complete_last_cohort()`只能在明确的终止评估中使用，并显式记录终止后无额外到达；不能用于真实168周期内部。

### `factual_credit.py`

- `FactualCreditCollector`记录真实已执行的T动作、74维观测和后继观测；只有实际截止结算的回报才能进入T的事实经验。
- D只获得**实际执行矩阵的事实记录**；KEEP拒绝的D提案不会获得旧矩阵的执行收益。
- 注意：这个D记录并不包含DirectMatrixPolicy的完整`28×32×39`观测、采样潜变量及Actor对数密度，因此**不可冒充真正的D策略梯度**。真实D/T/S三个优化器的下一步接入仍必须完成。

## 2. 已实现：解析式快速CPU和链路KKT（另一种物理语义）

### `virtual_kkt.py`

原研究采用`f_i = F × sqrt(W_i) / Σsqrt(W_j)`。若连续时刻都重新计算，这个微分方程有精确虚拟进度表示：

- 定义`y_i = sqrt(W_i)`，则`dy_i/dt = -F/(2 Σy_j)`，所有作业的`y`以相同速度递减。
- 资源保存`x`（公共虚拟进度）、`Σy`和最小堆（每项的结束坐标），即能在`O(log 活跃作业数)`代价下插入、完成一个作业，而无须每次重新扫描整条CPU队列。
- 无线等分共享采用`y_i = W_i`，每任务虚拟速度`F/n`，与历史无线共享一致。
- 原生阶段执行、链路路由、回调和请求保留不变，使用`convert_empty_native_resources(sim)`在初始空状态下装配。

**极其重要的区别**：原始`physics.Resource`是在每次到达/完成时分配一次速率，并在下一事件发生前**保持固定**。新的解析求解器是在**整个事件间隔内连续重新分配速率**。二者并非严格等价，所以新物理版本必须单独标记、独立比较E2E/P99并按研究规定做正式校准，不能把性能收益归于相同模型的纯代码优化。

## 3. 使用方式与证据级别

```bash
# 常规全部本地原型测试（独立源码包中部分原生测试会skip）
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m pytest -q tests

# 在完整历史GitHub检出上，原生KKT连续宏周期逐请求等价对照
python -m research.MULTISCALE.exact_native_macro_smoke \
  --seeds 13 17 --epochs 8 --period-seconds 24 --rate .15 \
  --output runs/results/MULTISCALE_EXACT6/legacy_short.json

# 原生物理真正推进两次7200秒（2节点小负载，用于时钟和尾部结算）
python -m research.MULTISCALE.exact_native_macro_smoke \
  --seeds 13 17 --epochs 2 --period-seconds 7200 --rate .003 \
  --output runs/results/MULTISCALE_EXACT6/legacy_long_clock.json

# 两种KKT的物理模型差异对照，不是等价认证
python -m research.MULTISCALE.compare_kkt_models \
  --seeds 13 17 --rate .5 --duration 30 \
  --output runs/results/MULTISCALE_EXACT6/virtual_vs_legacy.json

# 正式EXP112/114业务的32节点原生连通测试（真实24秒，不冒充7200秒）
python -m research.MULTISCALE.exact_exp114_reference \
  --seconds-per-period 24 --periods 2 --physics original \
  --output runs/results/MULTISCALE_EXACT6/exp114_native_24s.json

# 真正的两小时原生物理评价（资源开销可能很大；需单独实测）
python -m research.MULTISCALE.exact_exp114_reference \
  --seconds-per-period 7200 --periods 2 --physics continuous-kkt \
  --output runs/results/MULTISCALE_EXACT6/exp114_virtual_2h.json
```

## 4. 验收与不可越级条件

1. 原生流式引擎必须在相同到达、布局和S策略下，与未压缩的原始KKT事件引擎逐时刻完成相同任务、取得相同原始E2E/P99和资源工作量（`exact_native_macro_smoke`）。
2. 真实7200秒周期不得使用跳过的时间、伪造的聚合历史和假的截止尾部；记录每条轨迹运行事件数、耗时与内存上限。
3. 新解析KKT首先独立比较与原物理模型的差异，并在正式业务资源和需求下校准后才可作为新研究模型。
4. 对实际不可持续负载，运行达到容量上限时必须保留原始失败前缀并标记未验收，不能简单清空队列继续。
5. 当前交付**尚不代表新的7200秒仿真已完成真实74维T优化器和D/S从零短联合训练**；需要后续真实优化器接入，且在独立冻结评价里给出原始Reward/E2E/P99随训练变化和D/T的独立贡献。

以上保留的边界是必要的。原始KKT在`max_active`内的精确参考可用于物理验证；新的解析KKT则旨在实现高并发加速，但需要单独的物理模型版本和实验结论。
