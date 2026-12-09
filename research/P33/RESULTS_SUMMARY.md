# P33 results (2026-12-09)

Frozen P30 mature S336, original physics and reward unchanged. This is a diagnostic, not accepted joint training.

D was initialized from P30 0GS and trained with 34 genuine paired physical full-layout reward comparisons per seed (68 rows total including prior P32 physical comparisons). The actor updated its full observation network and cell biases for 160 optimizer iterations (not 160 GS). Legal 28x32 decode unchanged and no inference-time candidate pool or replica quota.

On H1004/H1005 (4 windows, 2 seeds) mean E2E improved 2.727 ms. On H1006-1008 (8 windows, 2 seeds) mean E2E improved 2.395 ms; count-preserving, position-only diagnostic improved 2.441 ms. On H1010 (24 windows, 2 seeds), full D improved 4.104 ms and position-only diagnostic improved 3.204 ms. All 12 paired evaluations improved net system Reward without censored/dropped requests. Static224 still outperforms P33 by approximately 18.81 ms on H1010; no claim of optimality or long-term convergence.

The additional full-layout value predictor was only a diagnostic: held-out generalization of subtle move values is insufficient for acting. No D/S/T continuous joint training is validated. P32 comparisons used unequal physical training budgets.

Source and full original evidence are available in the local complete archive `P33_完整部署矩阵价值学习_独立交接包.zip`, which is not yet uploaded to this GitHub branch. Do not claim this GitHub branch provides a self-contained reproduction until all P33 code and data have been pushed and verified.
