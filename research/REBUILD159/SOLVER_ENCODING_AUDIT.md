# REBUILD159 效用表求解表达审查

2026-12-24。此处只研究同一整数优化问题的等价表达，没有创建环境、调用仿真步、训练网络或筛选实际执行部署。

## 触发问题与范围

`run-20261224-122557-cdc12d/status.json` 记录：提交 `58a7edc0e88f62600996638972e142ea09826f5a` 的从零实验，在 update 0、12 次物理调用后因 CP-SAT 三秒返回 UNKNOWN 停止。该次异常前的原始分数没有保存，故本审查**没有复现相同实例**，也不能证明单一根因是 AddElement。修订前后均不允许 UNKNOWN 被替代布局掩盖。

仅修改 `solve_layout159` 的效用表辅助变量表达；保留 704 个二值部署变量、覆盖/RAM/SSD 约束、全部评分、共享量化比例、单次求解、单线程固定种子、三秒上限、无 hint、无重试，以及原样返回和独立整数审计。没有改变实际资源约束或物理过程。

## 每个整数部署的严格等价性

对一个服务阶段，记 `K=sum_j X_j ∈ {1,...,32}`，原量化效用表为 `t_k=round(a*w*log(k))`，其中 `a` 是整个线性与效用目标共享的正比例。不能因 log 凹而假定 round 后仍凹。

先逐行核验 `delta_k=t_(k+1)-t_k` 对 k=1,...,31 非递增，即整数二阶差都不大于 0。成立时定义

`L_k(K)=t_k+delta_k*(K-k)`，k=1,...,31。

若 K>k，`t_K-t_k` 是 k 至 K-1 的增量和，每项不大于 delta_k，因此 `t_K<=L_k(K)`。若 K<k，反向的增量每项不小于 delta_k，仍得相同不等式。在 K=k 或 K=k+1 时取等。故每个整数 K 都有

`t_K = min_{k=1,...,31} L_k(K)`。

实现使用 **AddMinEquality** 规定辅助效用变量等于这个最小值。因此对于每个合法 X，辅助值唯一且恰等于原整数表；反向投影不添加部署限制。此结论对任意已返回 FEASIBLE incumbent 成立，不仅对 OPTIMAL 成立。独立复算 `sum integer_score*X + sum_i t_i[K_i]`，并与求解器整数目标比较；不一致即停止。

量化后非凹的行继续使用原 AddElement 表约束。这是输入数学表达的选择，不是失败求解后的重试、布局候选或动作修复。全零效用行不需要辅助变量。元数据 `utility_encoding` 分别计数三种行，`actual_matrix_objective` 记录原表直接复算值。

另一被测试表达 `y<=L_k(K)` 的 hypograph 仅在最大化 y 后等价；中间 FEASIBLE 解可能 y<t_K。本次确实观察到辅助量低 1 的例子，最终实现没有采用该较弱表达。

## 增量布尔方案未采用

令 z_2,...,z_32 为二值，`z_k>=z_(k+1)`，`K=1+sum z`，则 z 必为长度 K-1 的前缀，`t_1+sum_(k=2)^32 (t_k-t_(k-1))*z_k=t_K`。该表达无需凹性且数学正确，但首轮 16 个样本中只有 13 个在三秒内找到 incumbent，另 3 个 UNKNOWN；不能仅凭等价证明宣称求解性能改善。

## 可复核静态基准

脚本：`research/REBUILD159/solver_encoding_benchmark.py`。资源取已保存的 `runs/results/REBUILD159/action_interface_probe.json`：真实仿真配置下资源种子 159900001 的 22×2 需求及 32×2 配额。请求强度取 `probe-20261224-121841/demand_log-15940000{1,2,3,4}.json` 每个场景的四个真实观测周期，共 4 cold 与 12 warm demand 向量。没有重新推进这些轨迹。

每个输入独立抽 `u~N(0,.3²)`、`v~N(0,.5²)`，`utility=demand*softplus(u)/log(2)`；原始分数、需求和共享量化参数全部保留。这是初始化附近的自然连续评分分布，不包含训练后任意漂移均值的保证。相同输入配对比较，固定求解器 seed=0、单线程，四个独立问题并发；每次只求解一次，三秒上限。Python callback 只记录首次 incumbent 时间。

| 静态组 | 样本 | 三秒内有解 | OPTIMAL | 最慢首解 | 平均求解秒 | 最大相对 gap |
|---|---:|---:|---:|---:|---:|---:|
| 首轮 AddElement | 16 | 16 | 4 | 2.212 | 2.820 | 8.083% |
| 首轮增量布尔 | 16 | 13 | 4 | 1.486（仅有解样本） | 2.827 | 1.109%（仅有解样本） |
| 扩展 AddElement | 64 | 64 | 14 | 2.450 | 2.830 | 12.182% |
| 扩展支撑线 minimum | 64 | 64 | 55 | 0.692 | 1.712 | 0.742% |

扩展 minimum 的相对 gap 中位数为 0。所有返回解都通过覆盖、RAM/SSD 及原表整数目标审计。该 64 样本中量化表都满足离散凹性；非凹回退由独立单测验证。

原始证据位于 `runs/results/REBUILD159/`：

- `encoding_benchmark16.inputs.json`、`.jsonl`、`.summary.json`：原表达与增量布尔。
- `encoding_envelope16.inputs.json`、`.jsonl`、`.summary.json`：minimum 与 hypograph。
- `encoding_compare64.inputs.json`、`.jsonl`、`.summary.json`：64 对扩展比较。

复现：

```powershell
python research/REBUILD159/solver_encoding_benchmark.py --samples 64 --workers 4 --encodings element minimum --output runs/results/REBUILD159/encoding_compare64_repeat
python -m unittest tests.test_solver159 tests.test_solver_rollout159 -q
```

修订后的 solver 与 rollout 测试 15 项通过。新增测试穷举多个量化尺度下的全部 32 个整数 K，验证支撑线等式；单独触发量化非凹行，验证 AddElement 精确回退和实际矩阵目标；原有测试继续覆盖 FEASIBLE/UNKNOWN/INFEASIBLE、只求解一次、无修复和返回矩阵只读。

## 结论与限制

数学结论：动作可行域和所有部署矩阵的量化目标保持完全相同。实测结论：上述静态分布上 minimum 表达明显更快、更经常证明最优，因此用于修订实现。

未证明任意输入在三秒内有解，未证明训练后评分漂移的可靠性，也未证明性能优于旧 run 那个未保存的具体异常实例。有限样本零 UNKNOWN 不能等同生产可靠性保证。后续 fresh 训练仍须保留求解状态/gap、异常前完整输入、原始物理结果并接受失败；本修订不构成部署学习成功证据。
