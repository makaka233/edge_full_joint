# 如何判定原 D 解码器能否生成一张给定部署矩阵

这里比较同一决策时刻、相同外生需求、硬件容量和原生解码随机键下的两张 28 阶段 × 32 节点矩阵。原 D 先生成必备支撑，再按可选副本分数添置。以下必要条件覆盖全部原生 latent 取值，也覆盖比实际 92 维头更宽的参数范围。

## 可选副本最多能解释哪些位置

`edge_d/placement.py` 的可选分数可以按阶段写为

\[
 o_{kn}=a_k+b_k L_{kn}+\eta_{kn}.
\]

其中 \(L_{kn}\) 为原解码器的标准化 locality，\(\eta_{kn}\) 为固定随机键产生的 logistic 场。原实现给各阶段的斜率和截距施加了共享参数与 `tanh` 范围限制。证书允许每个阶段分别选取任意实数 \(a_k,b_k\)，从而给可选副本更大的解释空间。

考虑目标矩阵最终未放置阶段 \(k\) 的一个节点 \(u\)。如果其最终 RAM 和 SSD 仍容得下这一阶段，贪心添加过程在更早时刻同样放得下。该位置的可选分数必须小于等于零。为了保守处理浮点数，实现只使用两项资源剩余量都至少多出 \(10^{-8}\) 的缺席位置。

若某个已在位节点 \(v\) 来源于可选添加，必须存在同一个阶段斜率，让它的分数高于所有这些缺席位置。因此对节点 \(v\)，每个缺席位置均给出一个关于 \(b_k\) 的半空间

\[
 (L_{kv}-L_{ku}) b_k \ge \eta_{ku}-\eta_{kv}-10^{-8}.
\]

交集是斜率区间，可能为空。该阶段所有已在位节点区间的最大重叠数，为可选层能解释的位置数上界。用阶段副本数减去上界，再对 28 个阶段求和，得到**至少必须由必备层提供的副本数**。使用闭区间和数值宽容都会放宽可选层。

## 必备层最多能提供多少位置

正常运输 LP 对每个阶段固定工作总量，对每个节点限制负载。项目使用冻结的 SciPy 1.17.0 `linprog(method='highs')` 运输基解。从正流量的阶段—节点二部图看，任一环都允许沿交替方向微量增减流量，同时保留所有阶段行和及节点列和。每条弧的上界为对应阶段的全部工作量，触及该上界的弧已经独占该阶段，无法位于正流量环上。因此环会与基解的极点性质矛盾。正支撑是一片森林，28+32 个顶点最多有 **59 条正边**。额外库存协调会删减允许弧并重新解相同结构的 LP。覆盖回退解按阶段各放一个副本，共 28 个。

如果目标矩阵的必备副本数下界大于 59，在这个状态和给定的解码随机键下，原实现的任何 latent 都无法生成该矩阵。该判断针对矩阵的精确生成。时延近似相同的其它可达矩阵依然需要以物理仿真评价。下界小于等于 59 的目标继续保留为未判定。

## 在实验中复核

`decoder_certificate.py` 实现上述区间计算。`matrix_redeployment.py` 从实际仿真状态保存解码几何。`summarize_matrix.py` 同时计算原生布局和直接矩阵两列下界，遇到任一已知原生布局被排除会立即报错。完整自主实验同时保存各期因果 locality，汇总时会核对同一需求各模型和各对照的状态几何一致性。物理原始 Reward、E2E、P99、切换费用与可达性证书分别记录，可通过需求、模型种子和时期关联。

正式检查点复验时，先在项目根目录用 `research.DST_5040.evaluate_policy_ablation` 生成该权重的自主原生基准，再将该目录作为 `--baseline` 交给 `research.DST_ARCHITECTURE_AUDIT.matrix_redeployment`。`--timing replay` 使用同一时期的原生部署命令，并逐窗核对持有费与各阶段数量。`--timing live` 在全部 168 个时刻读取本分支自身可见的需求，优化原 D 在当前物理状态提出的矩阵，再由冻结的原生 T 决定 KEEP 或 REDEPLOY；S 逐请求自主调度。实际费用、尾延迟和时机变化都由模拟器结算。

下面以 A 的首个种子为例。将 `checkpoint` 和 `out` 设为本地模型文件和实验输出根目录。

```sh
python -m research.DST_5040.evaluate_policy_ablation --case A --expected-seed 20261113 --expected-gs 4400 --checkpoint "$checkpoint" --output "$out/native/20261113_A"
python -m research.DST_ARCHITECTURE_AUDIT.matrix_redeployment --timing replay --checkpoint "$checkpoint" --baseline "$out/native/20261113_A" --output "$out/replay/20261113_A"
python -m research.DST_ARCHITECTURE_AUDIT.matrix_redeployment --timing live --checkpoint "$checkpoint" --baseline "$out/native/20261113_A" --output "$out/live/20261113_A"
python -m research.DST_ARCHITECTURE_AUDIT.summarize_matrix --timing replay --root "$out/replay" --features-from "$out/live" --output "$out/replay-summary" --seeds 20261113 --cases A
python -m research.DST_ARCHITECTURE_AUDIT.summarize_matrix --timing live --root "$out/live" --output "$out/live-summary" --seeds 20261113 --cases A
```
