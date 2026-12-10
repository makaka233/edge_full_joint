# V1 candidate physical validation (no algorithm optimization)

Base: P9 commit 733dbbc77d8e392e33808456efd1ed0297ab64df.
Everything in this folder is **opt-in**: existing P9 engine, Reward,
D/S/T checkpoints, and training input files are not modified.

## Preregistered configurations

* CPU: multiply both original CPU rates and EXP114 historical 1.2x CPU work
  by the same factor so node rates sum to 7200 CU/s. Explicitly use sqrt-KKT.
* Stage RAM/SSD: EXP114 frozen resource table, unchanged.
* 10 entrance input messages and 10 final outputs: prior V1 proposed values.
* Intermediate message volume: EXP114 compact-payload profile, unchanged.
* Wired links: retain exact 32-node/52-link topology, setting ring/shortcut/
  cross links to 500/300/200 Mbps. Wireless is 300 Mbps at **each access node**;
  it is not a global 300-Mbps bottleneck.
* All conditions use the same unchanged instantaneous deployment mechanism,
  original holding/switch weights and real 7200s P4 event kernel.

## Preregistered matched physical layouts

* A: all rank-6 and rank-7 devices, plus rank-5 devices in regions 0 and 1,
  all 28 stages each; 280 replicas.
* B: same but rank-5 devices in regions 2 and 3; 280 replicas. A vs B tests
  equal replica counts with different physical host locations and different
  *actual* CPU capacities. It does not isolate pure geometry.
* PLUS: all rank-5, 6, 7 devices, each with 28 stages; 336 replicas. It is
  a strict superset of A and B; cost may outweigh additional flexibility.
* A_TO_B: first 7200s uses A, second 7200s performs exactly one true
  replacement to B and incurs normal switch charges.

Same deterministic LoadAwareHeuristic, no gradient updates, no score-based
matrix selection. A single full external traffic tape is generated and reused
for every arm; raw arrival hashes and physical interval scores are preserved.

## Scope and limitations

* 20 req/s nominal, fixed 3500 active users: two real 7200s periods, A vs B.
  This validates equal-count position and CPU effects at nominal load.
* 3 req/s nominal, gradually shifting region and service mix: two real 7200s
  periods, A, B, PLUS, A_TO_B. Demand weights change continuously over absolute
  time; no artificial 2h boundary step. This is a **lower-load diagnostic**,
  not a valid substitute for a 20-req/s dynamic-deployment benchmark.
* Actual generated arrivals are Poisson with declared source seed, not the
  final 2500-4500 user lifecycle. All bad Reward, timeouts and negative
  counterfactuals are reported, not hidden or repaired.
* At the second 7200s end, P4 advances only the unfinished jobs for at most
  1.50001 further seconds to settle their original arrival-period Reward.
  No fake third full macro-period, no reinitialized queues, no interpolated GS.
* V1 output message **sizes** are contract-checked, but P9 event physics does
  NOT transmit the final answer back to the client. The full terminal return
  transfer and migration image preparation remain unimplemented.
* No claim of 168 periods at 20 req/s, stable five-seed D/S/T training,
  positive net dynamic value, or finalized physical calibration is made.

## Run

    python -m pytest -q tests/test_sim_v1_physics.py
    python -m research.SIM_V1_VALIDATION.run --output runs/results/V1_structure --structural-only
    python -m research.SIM_V1_VALIDATION.run --output runs/results/V1_real20 --rate 20 --periods 2 --scenario stable --arms A B
    python -m research.SIM_V1_VALIDATION.run --output runs/results/V1_gradual3 --rate 3 --periods 2 --scenario gradual --arms A B PLUS A_TO_B

Unit/parameter validity and real physical performance are separate gates.
A difference in raw reward is not evidence of learned deployment, and a
successful CI job does not by itself validate demand realism.
## Failed first real-load run (retained)

The first full-load CI attempt at commit `f4be3e637ca07eefec894af29347f421090b2618`
failed strict P9 physical conservation after the direct 19.62x CPU unit rescaling:
absolute error `1.260018226645343e-06` versus `1e-06` threshold; capacity
error `1.1368683772161603e-13`. See GitHub Actions run 48554085000.
This revision keeps CPU work/capacity in their original numerical units inside
P9's event accumulator, applying equal x19.6228856 conversion for externally
reported CU. Service times and KKT allocation are mathematically identical.
No P9 tolerance, Reward, or failure record is adjusted.
