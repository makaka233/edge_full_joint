# Multi-timescale simulator: isolated engineering prototype

**Base:** `46676aa13c1702d09ba8d23ab5a6f89f88ebd87c` (historical evidence only; do not rewrite original checkpoints).

**Research goal:** 7200-second deployment and KEEP/REDEPLOY decisions, native per-request/per-stage dispatch, CPU/wired KKT physical competition, continuous queues over 168 real macro-periods, credible D/S/T return attribution, and bounded-memory simulation. This prototype is **NOT** a complete implementation of that goal, nor proof of convergence.

## What is implemented and tested

- `edge_joint/multiscale/fluid.py`: fixed-dimensional, bounded-memory fluid-queue proof of concept with CPU/link shared-resource capacities, stage-operation routing, conserved request-equivalent mass, contiguous time and a fixed-size snapshot. Returns explicitly labeled **approximate** sojourn-time area; no synthetic E2E/P99 claims.
- `edge_joint/multiscale/native_probe.py`: wrapper around original `PeriodSimulator` to execute a **fresh, exact** short window with original stage scheduling and physics. Returns raw native output, S transitions, completed-request mean/P99 and conservation errors. No attempt to reconstruct lost old requests from a fluid state.
- `edge_joint/multiscale/protocol.py`: macro-horizon protocol with explicit source and queue-history flags. Rejects micro samples not matched to nonempty macro states. Rejects uncalibrated horizons. Prevents falsely labeling fluid estimates as measured E2E.
- `tests/`: simple work-conservation, overload-persistence, 168-period, snapshot, invalid routing, uncertainty and probe-interface tests.

## Explicit blockers before legitimate D/S/T training

1. **Native graph construction:** map 10 service chains/28 stages, all potential CPU and directed-link operation classes, and fixed shortest paths into an operation graph whose in-flight operations remain valid after redeployment. Must preserve link transfer and stage-to-stage routing without changing already-dispatched jobs.
2. **Matched micro-state:** construct true exact short-window inputs for a nonempty macro queue, or compare aggregate metrics with a separately generated high-fidelity continuous reference. Simply launching a fresh native simulator is NOT state matching. A request-residual/age distribution is needed to control deadline and tail-bias.
3. **Error control:** certify workload, queue, E2E and deadline metrics separately. An error bound on total work is NOT an error bound on E2E/P99. Add confidence intervals, calibration gates, and safe fallback when outside validation support.
4. **Native D/S/T adapters and settled credit:** wire the exact `research/D_LEARNED/policy.py` matrix actor, real S experience collection and existing T agent. Macro reward must reflect holding/switch cost consistently over 7200 seconds. Do not train from `unvalidated_surrogate` nor assign KEEP outcome to a rejected D proposal.
5. **Real end-to-end acceptance:** execute same-state exact-vs-hybrid traces, 168GS then 336/672GS two-seed from-zero trials, and five-seed 5040GS once approved. Save raw per-trajectory reward, full negative spikes and unfinished jobs; no stitched eight-GS traces.

## Run tests

```bash
python -m pytest tests/test_multiscale.py tests/test_native_probe_contract.py tests/test_joint_bridge.py -q
```

Run command from the repository root; tests require NumPy and pytest. The native adapter's unit test uses an injected fake simulator to validate API shape; it is **not** evidence that an imported original `PeriodSimulator` successfully ran in this isolated prototype. Native end-to-end testing still requires full historical repository dependencies and prepared inputs.

## Research basis

- Farhadi et al., *Service Placement and Request Scheduling for Data-intensive Applications in Edge Clouds*, IEEE/ACM ToN 2021, DOI `10.1109/TNET.2020.3048613` — long-timescale placement, short-timescale request routing/scheduling.
- *Joint Service Deployment and Task Scheduling for Satellite Edge Computing: A Two-Timescale Hierarchical Approach*, IEEE JSAC 2024 — hierarchical optimization across decision rates.
- Du et al., *Online two-timescale service placement for time-sensitive applications in MEC-assisted network*, Computer Networks 2024, DOI `10.1016/j.comnet.2024.110339` — proactive replication and reactive migration as multi-timescale decisions.
- *On the performance of a hybrid network traffic model*, Simulation Modelling Practice and Theory 2008, DOI `10.1016/j.simpat.2008.04.007` — hybrid packet/fluid simulation and adaptive time stepping; cannot assume job-level E2E accuracy.

**Do not promote this prototype as completed P1–P3 or claim a deployable joint RL trainer.**

## Stage-3 interface (proof of orchestration, not learning validation)

`edge_joint/multiscale/joint.py` exposes `JointTrainingBridge` and `JointHooks` so a native implementation can produce a D proposal, execute T's decision, collect S transitions, then update S each GS and D/T every 8 GS. The interface blocks an explicitly *unvalidated* system reward and excludes rejected D proposals from D policy updates. The accompanying test uses dummy callbacks and a synthetic certified-return fixture; this validates update ordering and record attribution **only**, not native neural-network learning. A mere provenance string is **not sufficient evidence of physical accuracy**; a real calibrated/independent evaluator must verify the reward source and associated measurement hash.

## Stage 3: age, continuous references and fail-closed error gates

See [`PROGRESS_STEP3.md`](PROGRESS_STEP3.md). New modules:

- `age_moments.py`: low-memory age-moment diagnostics (NOT a deadline or E2E estimator).
- `age_ledger.py`: optional age-band diagnostics with a fixed memory cap.
- `state_projection.py`: CPU, in-flight wired and wireless request-equivalent progress.
- `native_checkpoint.py` and `native_continuous.py`: exact original engine projections and nonterminal continuous windows, without resetting the native heap.
- `native_pair.py` and `validation_gate.py`: common cold genesis, identical external arrivals, independently advanced models, per-resource workload errors and fail-closed workload gate. No macro Reward authorization.
- `joint.py`: requires a trusted external physical reward verifier; a string provenance tag is insufficient.

From the full repository root:

```bash
python -m pytest -q tests/test_age_moments.py tests/test_age_ledger.py \
  tests/test_native_continuous.py tests/test_native_pair.py tests/test_validation_gate.py \
  tests/test_state_projection.py tests/test_real_native_optional.py
python -m research.MULTISCALE.benchmark_synthetic --periods 168 --age moments
```

The standalone ZIP lacks the old `edge_d` engine; real-native integration tests are explicitly **skipped**, not treated as passes. The original `PeriodSimulator` checkout is required to run them.
