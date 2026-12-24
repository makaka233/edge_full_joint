# REBUILD159: state-dependent neural scores with an explicit constrained optimizer

Status: design and implementation, no efficacy conclusion. This version uses the user's revised authorization to reconsider previously prohibited methods. The optimizer makes real deployment decisions; it is not described as neutral decoding or learned legality. Neural models, when trained, start with fresh random parameters. No historical weights or expert deployment datasets are used.

## Physical diagnostic protocol, registered before stepping the simulator

Run the original entry point: `python -B -m training.deployment probe-solver --config configs/probe159.json`. Four separate probe scenes are used for each of two fixed policies: random linear pair scores and the same scores plus demand-weighted logarithmic stage-copy utility. Each external call produces one CP-SAT solution; there is no simulation-based candidate selection. Coverage, exact RAM and exact SSD are solver constraints. The returned binary matrix is independently audited and passed unchanged to the official engine. Missing solver solutions stop the run; no fallback layout or repair is allowed.

The workload prior at cold start is the public nominal service arrival distribution. Later calls use only observed history. These are physical modeling assumptions, not learned skills. A positive concave copy utility can mitigate concentration on cheap stages; it is not a stability theorem. See PHYSICAL_REVIEW.md.

The four-period diagnostic preserves every pending request between calls and uses the original 168-period environment. Its final A/N is observed residence per arrival, not naturally settled end-to-end latency. All failed episodes and unfinished requests remain in the statistics. No test seeds are used for algorithm decisions. The exact execution commit is recorded by each run's status.json.

## Research boundary

This phase must establish whether the action interface can produce usable deployments before committing to long training. A successful solver-only baseline would establish only the usefulness of the physical objective, not autonomous reinforcement learning. Any neural benefit must be measured against this baseline, with the same stochastic train/inference policy and independent unseen scenes. Final reliability, latency quantiles and two-week acceptance remain unproven.

## Registered fresh training protocol

`configs/deployment159.json` specifies two fresh neural seeds, 16 updates each, eight independent four-period episodes per update, four fixed development scenes at updates 0/4/8/16, and four separate final test scenes. Every episode starts empty; queues remain intact between its four external deployment calls. This is explicitly a short-window research objective, not an unbiased substitute for the original two-week task. The test set is not used for checkpoint selection. Final weights are the last update, not the best development result.

The graph encoder outputs means for 22 quantity scores u and 704 location scores v. Fixed Gaussian standard deviations are 0.3 and 0.5. A raw sample defines the objective `sum_i d_i softplus(u_i)/log(2) log(K_i) + sum_ij v_ij X_ij`. Only this raw Gaussian density is scored, in float64. The fixed solver and positive utility transformation have no learned parameters. The optimizer enforces only original coverage/RAM/SSD; it supplies the matrix jointly. Neither training nor evaluation hardens the stochastic policy to its mean.

The terminal reward is negative cost. For native risk failure, cost is `2-min(time/(7200H),1)`; for a complete observed window it is `log1p(A/N)/(1+log1p(A/N))`. Thus every failed trajectory costs at least 1, every ordinary window costs less than 1, and early failure cannot benefit by omitting later negative rewards. All prior decisions receive the full terminal return; no unfavorable sample or later-deployment gradient is discarded. Unfinished full two-week administrative interruptions have unknown targets and cannot train. Gamma is 1. This objective trades risk probability against window latency; it does not prove zero risk.

PPO uses the entire 726-dimensional joint density ratio and analytic total KL, with two epochs maximum and a KL stopping threshold. The clipped/standardized surrogate is an engineering estimator, not the unbiased trajectory-gradient identity in LEARNING_REVIEW.md. The policy loss sums decisions and divides by episode count; it does not weight an early failure as a complete long successful trajectory. The critic fits the same negative return and has no gradient into the actor encoder. Both quantity and location gradients and actual matrix changes are logged; nonzero gradients alone do not demonstrate learned competence.

## First physical probe result

Run `runs/results/REBUILD159/probe-20261224-121841`, execution SHA `d33de1d1a258ab89ad0ed774800b42d7fcc118c2`: 32 engine calls, eight four-period windows, no repairs or solver retries. Demand-log policy observed residence per arrival is 0.275–0.318 seconds across four scenes (pooled 0.295358); random linear scores give 4.855–50.668 seconds (pooled 23.852727). These are untrained explicit-prior results and censored-window quantities, not proof of RL benefit or full two-week E2E latency.

## Aborted startup and exact solver reformulation

The first neural run `run-20261224-122557-cdc12d`, code `58a7edc0e88f62600996638972e142ea09826f5a`, stopped at development update zero when CP-SAT returned UNKNOWN within three seconds. No policy update occurred and no replacement matrix was executed. The status counted 12 earlier engine calls, but their detailed rows were not persisted before the exception. This evidence gap is explicitly retained; no request/latency/risk statistics are reconstructed for that run, and it is not resumed.

The replacement startup uses fresh seeds 159111/159112 and a new run directory. It records each completed period, proposals before execution, full solver failure inputs and mixed-batch execution errors. Partial windows remain `interrupted`, never successful windows. Every training update's weights are saved for auditing; only the final update is accepted for deployment and test, without checkpoint selection.

The count objective itself is unchanged. For each quantized utility table T(1..32) whose adjacent increments are nonincreasing, the supporting lines L_k(K)=T(k)+(T(k+1)-T(k))(K-k), k=1..31, satisfy T(K)=min_k L_k(K) at integer K. The new exact constraint uses AddMinEquality rather than a 32-entry AddElement table. Every integer matrix retains exactly its former utility, and the original deployment feasible set is unchanged. Nonconcave tables keep the exact AddElement representation; their utility is never repaired. The returned integer objective is independently recomputed from the emitted matrix. Static comparisons and first-incumbent timings are preserved in `encoding_*.jsonl`; finite benchmarks do not prove a universal three-second response bound.

## Registered independent acceptance

`configs/evaluation159.json` compares each final model against its own reconstructed random initialization on two new 168-period scenes with up to three unchanged-layout natural settlement calls. Eight additional independent draws from a third identical initial state use four-period windows. All calls use a single random score and single solver result; no matrix is selected based on simulation. These scenes are distinct from probe, training, development and short final-test scenes. The initial/final comparison is pre-registered before obtaining trained results. Full E2E is only reported if every scored request has naturally settled. Completed-request quantiles are unavailable from the current aggregate API and must not be invented.
