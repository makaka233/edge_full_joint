"""Tighten the cached REBUILD185 relaxation with measured upload residence.

Use only after lower.py --run and two or more *distinct* settled main panels:

    python -B research/REBUILD185/access_bound.py --source main_G1_STEP main_T1_STEP

This command never builds an engine, invokes a simulator or loads an actor.
It rejects incompatible native revisions, missing evidence, distinct AP
ledgers or identical action trajectories masquerading as independent checks.

Independence in the pinned engine
--------------------------------
Each open-loop arrival first joins the dedicated pool R+access. Its work
is the first input at birth, the capacity 300 Mbit/s and the weight 1.
The only updates to this pool are uploads, their own departures and
deterministic frame boundaries. Dispatch starts AFTER upload. There is no
return traffic, admission control, backpressure or shared capacity with
other pools. Removing downstream events therefore leaves every AP trajectory
unchanged by induction on its own arrivals, completions and boundaries.
Checking the entire measured AP ledger across policies is a falsification
test for this argument. Equality alone does not prove independence.

Universal bound
---------------
For one request let D=A+H, A its actual upload residence, a its lower.py
exclusive radio lower bound, and K the cached CPU+wire relaxation for the
birth frame and origin. A>=a. The original proof only asserts H>=K if
D<T=60 s. For longer requests it uses D>=T>K+a, which does not justify
adding A to K without a correction.

Independently, H >= b*K-delta at ANY delay. At each fixed host the CPU
speed always lies between b=0.55 and 1 times its own nominal value. Both
the frame and peak-of-two rates used by the original DP are in this range.
All bytes, work and the factor at a selected host are locked at birth or
fixed for the stream. Therefore the exclusive CPU time on the actual path
is >=b times the DP time on the SAME path. Link rates stay fixed. The
actual path is individually feasible, and minimizing over feasible paths
cannot raise the bound. delta allows for clock/residual tolerance at each
of at most 3*(31+1) visits and up to 168 boundary splits.

For D>=T we have D>=max(T,A+b*K-delta). For 0<=rho<=1 this dominates
A+K-rho*(A-a) whenever rho>=((1-b)*K+delta)/(T-a-b*K+delta): check at
A=T-b*K+delta where the two lines meet. For D<T the claim follows directly
from H>=K. One stream-wide rho suffices by bounding K and a from above.
Consequently we may keep the full measured A, deducting rho*(sum A-sum a)
from the cached downstream term. Neither backlog nor a policy's measured
delay distribution enters this proof.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lower as lb

# Native hashes in the production REBUILD185 manifest. They cover the
# open-arrival adapter, aggregate GPS, rate envelope and CPU modulation.
PINNED = {
    "edge185/engine.cpp": "5974c41ec6d4f309bd9451793bd45762b35c9f4f997440700e757c0e66eb2281",
    "edge185/workload.hpp": "b264bb7a0c329a9c64c4e03dc83197332419b7d58525207a1901728dccc7d30a",
    "edge184/frame.hpp": "ea1a2bd4f0ef2cb30a4b5d14ff449764ebeb667b29c2b4831812c97b675b68d2",
    "native/demand181.hpp": "5687b796b91c6605d787d68c1d9d2e41f18808e4b7a34d620de8536666b15c6c",
    "native/virtual_queue.hpp": "e117d5d6b48f7028e40c92d47f87060431b89dd77ffb0428b55c407d6ce018e3",
}
# The pinned occupancy function is square(triangle), in [0,1].
# CPU = workers*nominal*(1 - .32*area_occupancy - .13*site_occupancy).
B = .55
T = 60.
DELTA = (lb.PERIODS + 3*32)*lb.MARGIN
# Max over the eight raw sensor payloads (848 x 480 x 5 bytes).
RAW_MBIT = 848*480*5*8/1.e6
MIN_LINK = 2500*.75


def envelope(bound):
    """Upper-bound each K using only the original replay's grouped counts.

    At fixed service and birth frame, let m be the number of early births.
    Some early origin has K <= the whole frame's downstream total / m.
    Any other origin can reuse those hosts, paying at most a new first
    transfer of 31 hops. Late births have no smaller candidate CPU rates
    and so may also reuse this chain. If all births are late, apply the
    same argument to the late group. No assumption on learned dispatch.
    """
    largest = 0.
    count = 0
    for row in bound["rows"]:
        first, late = row["counts"]
        if len(first) != 32 or len(late) != 32:
            raise ValueError("bad origin census")
        if any(len(v) != 8 or any(type(x) is not int or x < 0 for x in v) for v in first+late):
            raise ValueError("bad service census")
        count += sum(map(sum, first+late))
        if count != row["arrived"] or not 0 <= row["downstream_s"] < math.inf:
            raise ValueError("replay census or downstream cost drift")
        for s in range(8):
            m = sum(v[s] for v in first) or sum(v[s] for v in late)
            if m:
                upper = row["downstream_s"]/m + 31*RAW_MBIT/MIN_LINK
                largest = max(largest, upper + 1.e-8)  # round conservatively
    if not count or count != bound["arrived"] or not largest:
        raise ValueError("empty or incomplete stream")
    k = math.fsum(row["downstream_s"] for row in bound["rows"])
    a = math.fsum(row["min_radio_s"] for row in bound["rows"])
    if (k != bound["downstream_s"] or a != bound["min_radio_s"] or a+k != bound["lower_s"]
            or not 0 <= a <= RAW_MBIT/lb.RADIO*count):
        raise ValueError("inconsistent lower-bound replay")
    # rho=1 is always valid by the original proof, including when the
    # count-based upper bound is too loose to certify a smaller rho.
    rho = 1.
    if largest + RAW_MBIT/lb.RADIO < T:
        rho = min(1., ((1.-B)*largest+DELTA)/(T-RAW_MBIT/lb.RADIO-B*largest+DELTA)+1.e-12)
    return largest, rho


def witness(pair):
    path = lb.folder(pair["run"])/pair["log"]
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != pair["log_sha256"]:
        raise ValueError(f"ledger changed: {path}")
    access, actions = [], []
    for line in raw.splitlines():
        row = json.loads(line)
        value = float(row["parts"][2])
        if not 0 <= value < math.inf:
            raise ValueError("invalid uplink residence")
        access.append(value)
        action = bytes.fromhex(row["x_hex"])
        if len(action) != 88:
            raise ValueError("invalid matrix")
        actions.append(action)
    if len(access) != lb.PERIODS or math.fsum(access) != pair["access_s"]:
        raise ValueError("incomplete access witness")
    return tuple(access), actions


def tighten(bound, pairs):
    traces = [witness(p) for p in pairs]
    reference, placements = traces[0]
    changed = set()
    for access, xs in traces[1:]:
        if access != reference:
            raise ValueError(f"policy-dependent uplink ledger for seed {bound['seed']}")
        changed.update(i for i, (a, b) in enumerate(zip(xs, placements)) if a != b)
    if not changed:
        raise ValueError(f"no distinct placements for seed {bound['seed']}")
    cap, rho = envelope(bound)
    n, k = bound["arrived"], bound["downstream_s"]
    actual = math.fsum(reference)
    extra = actual-bound["min_radio_s"]
    if extra < 0.:
        raise ArithmeticError("measured upload below exclusive lower bound")
    # Take the strongest of three proven bounds, keeping measured access
    # explicit even when the all-frame or original bound wins.
    robust = max(0., B*k-n*DELTA)
    floor = max(bound["lower_s"], actual+robust, actual+(k-rho*extra))
    if any(p["request_s"] < floor for p in pairs):
        raise ArithmeticError("settled policy cost below certified floor")
    return dict(seed=bound["seed"], inputs=bound["inputs"], arrived=n, periods=len(reference),
                different_placement_periods=len(changed), access_ledger_exact=True,
                access_ledger_sha256=hashlib.sha256(json.dumps(reference).encode()).hexdigest(),
                observed_access_s=actual, exclusive_access_lb_s=bound["min_radio_s"],
                cached_downstream_s=k, k_upper_s=cap, rho=rho, envelope_correction_s=rho*extra,
                all_frame_downstream_lb_s=robust, independent_lower_s=bound["lower_s"],
                lower_s=floor, lower_mean_s=floor/n, improvement_mean_s=(floor-bound["lower_s"])/n)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("Independence in")[0])
    parser.add_argument("--source", nargs="+", required=True, help="at least two completed main panels")
    args = parser.parse_args()
    if (len(set(args.source)) != len(args.source) or len(args.source) < 2
            or not all(name.startswith("main_") for name in args.source)):
        parser.error("provide two or more distinct main evaluation folders")
    if not lb.CACHE.is_file() or lb.OUT.resolve().parent != lb.ROOT.resolve():
        raise FileNotFoundError("the existing REBUILD185 LB_main/replay.json is required")
    # None selects the load-only path. It cannot start a generator.
    cache = lb.prepare(None)
    if (lb.RADIO != 300. or lb.MARGIN != 5.e-7 or lb.PERIODS != 168
            or any(cache["sources"].get(k) != v for k,v in PINNED.items())):
        raise ValueError("review physical constants and proof for the new workload revision")
    panels, groups = [], {s:[] for s in lb.SEEDS}
    for name in args.source:
        panel, pairs = lb.match(cache, name)
        panels.append(panel)
        for pair in pairs:
            groups[pair["seed"]].append(pair)
    flows = [tighten(b, groups[b["seed"]]) for b in cache["bounds"]]
    n = sum(f["arrived"] for f in flows)
    mean = math.fsum(f["lower_s"] for f in flows)/n
    for panel in panels:
        panel["independent_lower_mean_s"] = panel["lower_mean_s"]
        panel["lower_mean_s"] = mean
        panel["savings_ceiling_mean_s"] = panel["mean_s"]-mean
    report = dict(complete=True, dll_sha256=cache["dll_sha256"], replay_sha256=lb.sha(lb.CACHE),
                  script_sha256=lb.sha(Path(__file__)), inputs=[p for g in groups.values() for p in g],
                  arrived=n, observed_access_mean_s=math.fsum(f["observed_access_s"] for f in flows)/n,
                  independent_lower_mean_s=cache["aggregate"]["lower_mean_s"], lower_mean_s=mean,
                  flows=flows, panels=panels, cpu_min_fraction=B, delta_s=DELTA,
                  interpretation="Full measured common radio residence plus conservative downstream "
                                 "relaxation. Saving ceilings are upper bounds, not predictions.")
    tag = "_".join(args.source)
    if len(tag)>90:
        tag = hashlib.sha256(tag.encode()).hexdigest()[:20]
    out = lb.OUT/f"access_{tag}.json"
    lb.publish(out, report)
    print(out, report["independent_lower_mean_s"], "->", mean, flush=True)


if __name__ == "__main__":
    main()
