# Experimental fast two-timescale D/S/T short training

This branch defines a NEW 74-dimensional slow-T contract (every input
coordinate named in fast_credit.NAMES). It does NOT pad/invent original
P9 T74 features. T uses currently revealed request intensities and already
closed previous macro demand/queue estimates; it never sees this period's
realized future external arrivals before choosing KEEP/REDEPLOY.

- D: existing DirectMatrixPolicy, one shot 28x32 legal placement decoder,
  updates each 8 GS using realized sampled macro rewards when installed.
- S: existing masked Dueling Double DQN; actions and DDQN experiences from
  REAL 28-stage CPU/link event simulation in 6x40 short windows. Updates each GS.
- T: distinct two-action Double DQN over the declared 74 observed/estimated
  slow-state coordinates, warmed up for four GS; updates after delayed
  next-state observation (no noncausal future data at decision).
- UserPlan: actual 2500-4500 registered-user lifecycle with known integer
  forecasts; period advances every 7200s WITHOUT simulating every request
  event, samples are taken with complete generated per-GS exogenous tapes.
- Provisional raw Reward uses unchanged delay/holding/switching formula, but
  approximate sampled delay, and is explicitly NOT P4 original physical Reward.
- Exogenous preflight checks all 180×40s bins for missing bursts.
- Any true exogenous preflight risk or sampled tail/timeout aborts training
  with an unmodified FAILED log (full P4 reference remains separate).
- Current learned S is outside frozen-heuristic calibration support. The
  experimental short training is NOT a validated official training result.
  Never use this branch to claim convergence or replace P9 exact evaluation.

Reproduce:
    python -m pytest -q tests/test_fast_joint_contract.py
    python -m edge_joint.physical_rebuild.fast_joint.short_train \
       --output runs/results/FAST_DST_SHORT --seeds 13 17 --gs 8

CAUTION: This is an opt-in experimental trainer, NOT authorized 5040GS
training. It may fail closed before gradients if untrained D/S produce
timeouts. Such failure is a useful factual result, not a reason to drop them.

## Diagnostic-only supervised bootstrapping under observed high-risk demand

Untrained D/S can cause real timeouts in the first sampled GS, which is a
valuable failure, not a reason to delete or smooth it. Standard invocation
continues to fail closed and refuses its uncertain D/T macro reward.
The CI invokes an explicit `--diagnostic-unvalidated-credit` engineering
smoke so that D/S/T gradients and provenance can be tested despite
high-risk estimates. Every sampled failure remains in the raw negative
Reward, with `sampled_high_risk`, `sampled_risk_reasons`,
`unsafe_statistical_credit_periods` and `diagnostic_unvalidated_credit`
recorded. These credits are NOT fit to evaluate policy improvement and are
NEVER allowed into the native exact-P4 P8 ledger. Long training and scientific
claims remain blocked until independent full-P4 validation of the learned S
and the fast state is complete.

## Causal macro demand, not fabricated cross-GS physical queue

The first learned-S joint smoke failed because 24/48-second empty-start
terminal queue replays disagreed. The fast learner now passes only the
actually observed closed-period node/service demand distribution plus
the registered lifecycle state between 7200s boundaries. Queue is
`NOT_OBSERVED`, with no saved CPU, wired, wireless or live-request
work, not a zero-work assertion. Four T feature slots carry neutral
placeholders with a separate observation-validity mask of 0; this is
a **new** T74 contract and is not the native P9 T74. D's 28x32x39
actor receives previous observed macro demand, real UserPlan forecasts
and executed matrix. Original P9/P8 code remains untouched.
