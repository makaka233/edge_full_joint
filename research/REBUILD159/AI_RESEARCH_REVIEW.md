# REBUILD159: state-dependent neural scores with an explicit constrained optimizer

Status: design and implementation, no efficacy conclusion. This version uses the user's revised authorization to reconsider previously prohibited methods. The optimizer makes real deployment decisions; it is not described as neutral decoding or learned legality. Neural models, when trained, start with fresh random parameters. No historical weights or expert deployment datasets are used.

## Physical diagnostic protocol, registered before stepping the simulator

Run the original entry point: `python -B -m training.deployment probe-solver --config configs/probe159.json`. Four separate probe scenes are used for each of two fixed policies: random linear pair scores and the same scores plus demand-weighted logarithmic stage-copy utility. Each external call produces one CP-SAT solution; there is no simulation-based candidate selection. Coverage, exact RAM and exact SSD are solver constraints. The returned binary matrix is independently audited and passed unchanged to the official engine. Missing solver solutions stop the run; no fallback layout or repair is allowed.

The workload prior at cold start is the public nominal service arrival distribution. Later calls use only observed history. These are physical modeling assumptions, not learned skills. A positive concave copy utility can mitigate concentration on cheap stages; it is not a stability theorem. See PHYSICAL_REVIEW.md.

The four-period diagnostic preserves every pending request between calls and uses the original 168-period environment. Its final A/N is observed residence per arrival, not naturally settled end-to-end latency. All failed episodes and unfinished requests remain in the statistics. No test seeds are used for algorithm decisions. The exact execution commit is recorded by each run's status.json.

## Research boundary

This phase must establish whether the action interface can produce usable deployments before committing to long training. A successful solver-only baseline would establish only the usefulness of the physical objective, not autonomous reinforcement learning. Any neural benefit must be measured against this baseline, with the same stochastic train/inference policy and independent unseen scenes. Final reliability, latency quantiles and two-week acceptance remain unproven.
