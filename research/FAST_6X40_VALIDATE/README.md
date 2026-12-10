# Validation only: six 40-second windows versus complete 7200s P4 truth

**Research status: NOT permitted for training.** Zero algorithms changed.

This is an isolated, preregistered physical comparison branched from the V1
exact-physical model at commit 16b6e944fc6ce8b528b56a1249d41adc95ff5d0c.

Method: each 7200s macro has six 1200s strata, with one seed-fixed 40s score window
in each stratum, plus 24s initial empty-state warmup and 1.5s request settlement.
All actual event processing inside samples is original P9 KKT and S scheduling.
Original full P4 replays each of the same COMPLETE arrival tapes through 7200s.
Same frozen S rule, same sampled times, same candidate layout, same cost functions.
Raw per-period reward never smoothed. No new inferences about unmeasured users.

Experiments:
- stable20: 2 consecutive 7200s GS, 20 requests/s, layouts A and B, equal 280 replicas.
- gradual3: 2 consecutive GS, smooth regional/service drift and 3 requests/s,
  A, B, PLUS and A_TO_B with one real P4 redeploy at the boundary.
- adverse_legacy5: original P5 dangerous fixed-FIRST state with 5 requests/s and
  140 replicas, deliberately kept distinct from V1, to detect extreme P99/timeouts.

Comparison metrics per GS: exact and sampled penalized E2E, P99 interval,
timed-out fraction, raw Reward with exact known holding/switch fees, and real
end-of-GS resource/request state versus independent 24s terminal reconstruction.
At period boundaries fast approximation has no trustworthy full checkpoint.
Terminal reconstruction matches only if finite timeouts and no persistent
background/migration jobs permit it; it is not a general state-propagation method.

Preregistered diagnostic thresholds: absolute mean E2E error <=5ms, P99
outside physical histogram reference <=30ms, timeout fraction <=0.1 percentage
point; matched policy gain sign must agree. The thresholds are decision diagnostics,
not distribution-free error bounds. Failure does NOT abort or omit the run.

Preload business model is V1 P9 (does not yet model final result downlink, migration
prepare, 2500-4500 varying user lifecycle) and frozen S is a heuristic. No case
proves official D/S/T training. Slow full P4 remains the sole physical truth.

Reproduce:

    python -m pytest -q tests/test_fast_6x40_validate.py
    python -u -m research.FAST_6X40_VALIDATE.compare --output runs/results/fast6x40/stable --case stable20 --arms A B
    python -u -m research.FAST_6X40_VALIDATE.compare --output runs/results/fast6x40/gradual --case gradual3 --arms A B PLUS A_TO_B
    python -u -m research.FAST_6X40_VALIDATE.compare --output runs/results/fast6x40/adverse --case adverse_legacy5 --arms FIRST
