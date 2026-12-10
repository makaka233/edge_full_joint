# Risk-screened fast GS and bounded D/T macro state

The P9 exact physical engine remains unmodified. This branch tests a 6x40-second
statistical performance estimator alongside a low-cost macro state constructed
from exogenous demand and 24/48-second end-state replays.

### High-risk logic
- Run six predeclared 40-second exact dispatch windows with 24 seconds warmup.
- Screen observed timeouts, P99 near the 1% timeout discontinuity, near-deadline
  jobs and very high within-window mean delay.
- On risk, run SIX independently selected extra windows (12 total) and correctly
  reweight each of six 1200-second bands to 1200/(2*40) for each window.
- If risk remains, mark `FULL_REQUIRED`, never silently reuse the biased reward.
- The Wilson screen is a heuristic, not an iid bound for coupled queues.
- This is deliberately conservative: a false alarm is an extra simulation,
  not an invalid D/T action; a false-negative risk remains possible and must
  be tested with independent held-out seeds.

### D/T state
- Complete exogenous user arrivals are cheap to generate; count node/service and
  region/service demand over the full 7200s WITHOUT processing every event.
- Two 24/48-second physical suffix replays estimate the boundary foreground
  jobs and remaining CPU, wired and wireless work.
- When both shadow states agree, label `EMPIRICAL_MATCH` (not a proof).
- Existing P4 certified regenerative method is invoked only if an arrival-free
  gap >= service maximum deadline occurs sufficiently near the boundary;
  successful proof yields `EXACT_CERTIFIED`. Else fail closed or remain empirical.
- Store compact macro-level state (clock, complete external demand rates, drift,
  matrix hash, last active job work), with no millions of retained requests.
- This does **not** create a restorable P4 checkpoint nor silently authorize D/T
  training. It defines an approximate macro-level interface that needs held-out
  verification before its use as training state/reward.

### Validation
Run GitHub workflow `guarded-six40-dt-state.yml`: the same fixed 20rps stable
20min? NO: full two *7200s* physical P4 per arm; 3rps gradual two-GS; and
historic 5rps severe-tail fixed-first case. Per-arm source arrival tapes, all
full raw P4 request archives and rewards, fast estimates, and next-state
provenance are saved. No S/D/T neural network gradient changes. Failure cases
stay in the original artifacts.

`python -m pytest -q tests/test_fast_guarded_macro.py`

`python -u -m research.FAST_6X40_VALIDATE.guarded_eval --output runs/results/guarded/stable20 --case stable20 --arms A B`

`python -u -m research.FAST_6X40_VALIDATE.guarded_eval --output runs/results/guarded/gradual3 --case gradual3 --arms A B PLUS A_TO_B`

`python -u -m research.FAST_6X40_VALIDATE.guarded_eval --output runs/results/guarded/adverse5 --case adverse_legacy5 --arms FIRST`
