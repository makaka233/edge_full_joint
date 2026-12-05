# EXP125 D deployment repair: mathematics and executable contracts

This document describes implemented code, not demonstrated physical improvement. New physical GS consumed by its tests and deployment audit: **0**. The old EXP124 `PairPlacementPolicy` and `decode_scores` remain unchanged; EXP125 explicitly selects `FoundationPlacementPolicy` and `decode_foundation_scores`.

## Known failure and historical CPU method

EXP124 final B/C seed 20320112 used 28 copies; 19 or 17 stages shared one CPU node and every S action was forced. The same-state 12GS sampled-layout comparison is protected historical evidence, not new EXP125 success. The historical CPU certificate is implemented at `edge_d/world.py::cpu_lower_bound`, with the demand formula also used by `edge_d/placement.py::decode`. EXP125 reuses that ideal min-max flow LP. It does not copy the old coverage-first decoder, CPU transport ceiling or heuristic optional-copy loop.

## Decision-time information and CPU units

Let `d_k = sum_n known_node_demand[n,service(k)] * CPU_work[k]` (CU/s), `F_n` be actual node CPU capacity (CU/s), and `b_n` currently committed CPU plus already-dispatched inflight work (CU). `augment_cpu_state` reads these quantities without simulating, sampling arrivals, or inspecting future requests. The 24-second amortization of `b_n` is an algorithmic planning horizon; it does not change task execution or deadlines. Historical graph records can reconstruct d and F from their documented normalization using `foundation_cpu_inputs`.

The certificate minimizes rho subject to `sum_n y_kn=d_k`, `y_kn=0` outside X, and `sum_k y_kn+b_n/24 <= rho*F_n`. With b=0 this is the historical CPU LP. Rho>1 proves ideal splitting cannot clear this rate within capacity; rho<=1 does **not** prove real finish_pf scheduling, communication, burst arrivals or serial chains are stable. Committed work is not moved when deployment changes.

## Policy and removal of the shared-bias switch

The typed graph/pair encoder remains, with a direct learned residual from revealed stage-node features to avoid losing local contrasts in graph averaging. A shared scalar pair scorer produces raw preferences, then each stage row is centered. There is no final pair-head bias. The legal decoder centers again: adding any public constant b to all raw pair scores changes neither objective nor selected matrix (apart from numerical solver tolerances).

Redundancy is a separate stage-specific action, not that public offset. Each stage has independent marginal and curvature heads. Their learnable parameters are distinct stage rows and offsets; there is no single scalar broadcast redundancy bias. The integer count c_k has utility

`U_k(c) = m_k*c - a_k*c*(c-1)/2`, where `a_k = softplus(h_k)+1e-4`.

Both m and h are sampled policy coordinates. Curvature is therefore learned through the same real score-function credit, not an uncredited deterministic decoder parameter or a fixed replica cap. Every count 1..32 remains available. Centering alone would not solve count selection; the explicit decreasing marginal utility removes the prior all-positive/all-negative linear bang-bang mechanism. This does not prove that all possible trained policies avoid pathological counts. Coordinated changes of many stage heads or constrained resource exchanges can still make large changes, which must be monitored.

## Tractable structured exploration and deployed policy

For each stage, action z_k has N+1 coordinates: N-1 orthonormal Helmert node contrasts, marginal m_k, and log-curvature h_k. The neural mean is `(A_mean*H, m_mean, h_mean)`. Let P be row-normalized adjacency of the actual physical graph and `B=I+0.5P`. The node-contrast covariance is `0.20^2 H^T B B^T H + 1e-7 I`; marginal and curvature variances are `0.30^2` and `0.25^2`. Stage draws are independent, but within a stage nearby-node exploration is correlated. These constants are initial algorithmic exploration scales, not changed environment weights. They are fixed before physical experiments.

`z_k ~ Normal(mu_k, L L^T)` and `log pi = sum_k[-0.5||L^-1(z_k-mu_k)||^2 - sum(log diag L) -(N+1)/2 log(2pi)]`.

`A_k = H z_k[:N-1]`, m and a come from the last two coordinates. All Actor parameters that affect deployment occur inside this Gaussian mean. Actual sampled z is detached and saved. The gradient is `log pi(z|s)*(real_return-baseline)`; no MILP straight-through gradient or uncredited moving affine support is used. There are 924 sampled coordinates in the real system; structured coordinates improve semantics but do not eliminate high-dimensional gradient variance.

**Training and registered deployment both sample this same policy.** RNG identity and state are saved. `deterministic=True` is labelled `mean_diagnostic` and must never silently become official inference. At the same state, policy and RNG, train/deploy produce identical action and layout. This removes the old untested switch to Gaussian mean deployment; it does not establish stochastic policy reliability. Mean-vs-sample matrix differences remain logged as diagnostics, and independent stochastic evaluations are still required.

## One complete legal optimization

Solve once:

`max_X,y,z sum_kn A_kn X_kn + sum_k U_k(sum_n X_kn) - beta sum_n z_n`

subject to original binary X coverage/RAM/SSD constraints and

`sum_n y_kn=d_k; 0<=y_kn<=d_k X_kn; sum_k y_kn/F_n + b_n/(24F_n) <= 1+z_n; z_n>=0`.

The implementation scales y by d for numerical conditioning, and uses continuous rank variables to linearize concave count utility. For integer count c, strictly decreasing rank coefficients imply an optimal prefix; no new integer copy limit is introduced.

Default `beta=1` compares one dimensionless unit of overload with one unit of learned placement utility. It is a transparent algorithmic action-map parameter, **not** an environment Reward term or a calibrated physical price. The fixed zero-GS panel also reports beta 0 and 4. It is not selected by future physical outcome. True physical calibration is required before claiming default effectiveness.

All originally legal X remain feasible because z has no upper bound and each covered stage can send its ideal flow to an installed node. No CPU hard mask is added. Solver failure raises an error; no heuristic layout is returned. Thus CPU information changes actual deployment optimization rather than only logging a risk score.

For any legal X*, choose linear scores M(2X*-1), center them to A, and set `m_k=mean(linear_k)+a_k(c*_k-1/2)`. The utility becomes the original signed linear objective minus `a_k(c_k-c*_k)^2/2` plus a constant. Every wrong bit loses M. Since the soft-overload objective difference over the finite original legal set is bounded, sufficiently large M makes X* uniquely optimal even with beta>0. Thus no original legal action is removed; this says nothing about how easily the network learns it. The exhaustive small-instance test verifies the statement and MILP objective against an independent LP oracle.

## Verification and limitations

Commands from project root:

```
python -X utf8 -B -m pytest tests/test_exp125_deployment.py tests/test_exp124_deployment.py -q
python -X utf8 -B -m scripts.exp125_deployment_audit
```

The audit reads only protected EXP124 records: two seeds, historical row indices 0/167/335 and four fixed action seeds 12500..12503. It saves complete matrices, resource usage, ideal flows, rho, solver times, exact train/deploy identity, uniform-offset sensitivity, and mean diagnostic Hamming distances to `runs/results/EXP125/deployment_zero_gs.json`. It also reconstructs the two exact failed initial test layouts and uses their logged *known* service rates for CPU certificates.

A synthetic likelihood-gradient test checks that updates can change executed matrices and flow assignments across a fixed eight-draw panel. One initially tested individual draw remained unchanged after an update; discrete actions need not move at every step. Neither that unchanged draw nor later changed draws are physical learning evidence. Regression tests retain the old EXP124 path.

Pending physical questions: real CPU burst sharing, serial routing and link contention; actual E2E/Reward vs copy cost; whether the high-dimensional stochastic gradient learns meaningful mean differences; and whether T recognizes a better offered candidate. A zero-GS pass alone does not authorize Stage C or show learning success.

## Completed zero-GS results (2026-12-05)

- D contracts plus unchanged EXP124 regression: **20 tests passed**. Original `core_deployment.py` contents through `exact_layout_scores` remain a byte-normalized exact prefix of 42d9357 (SHA256 `88f0cc6fdb2ed53adde1dd944739aba5361ace9601bb1e6d90c649fb09ca2140`).
- Fixed panel: 24 sampled layouts, **74?92 copies**, every output legal. Maximum measured exact MILP time in the final run: **0.842 s**. This is not a long-run solver-time bound.
- Historical failed B/C initial layouts: known-rate ideal CPU rho **4.24608 / 5.36059**. First-window actual injected work can be smaller because serial downstream work has not yet reached CPU; that does not change the known full-chain offered-rate certificate.
- Uniform pair-score offset +0.01: **0 changed bits** for all six panel states. The count action remains independent and controllable.
- Official random train/deploy replay: identical action coordinates with identical RNG. Mean diagnostics still use **28?30 copies**, and differ from samples by **95?114 bits**. They are disclosed and are **not** registered inference.
- **Negative evidence retained:** 2/24 proposed layouts have rho>1. Both are historical seed20320112 / GS168: draw12501 has 92 copies, rho1.101003 (arrival-only1.098526); draw12502 has 86 copies, rho1.071046 (arrival-only1.067586). Whole-network arrival lower bound is0.306538; maximum committed-work lower bound is0.007449. Hence this is predominantly avoidable candidate-placement overload, not unavoidable old backlog. Default beta1 remains fixed; these draws were not filtered or replaced.

These results establish repaired structural interfaces and explicit risk detection. They do **not** establish that the repaired stochastic Actor has learned good deployments, or that CPU overload is eliminated. The finite soft penalty intentionally permits all old legal actions; actual reliability and E2E require the pre-registered small physical checks, and no Stage C launch is justified from these D results alone.
