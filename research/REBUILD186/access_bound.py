"""Tighten the cached REBUILD186 relaxation with measured upload residence.

Use only after lower.py --run and two or more *distinct* settled main panels:

    python -B research/REBUILD186/access_bound.py --source main_G1_EARLY main_G1_FINAL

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

Also H>=U at any delay, where U uses the birth payloads and work and
each host's fastest rate over the remaining frames. U<=K. If D>=T then
D>=max(T,A+U). Choose rho >= (K-U)/(T-a-U) for every (birth group,
origin, service) with positive count. The denominator is positive since
K+a<T. Also 0<=rho<=1. Therefore D>=A+K-rho*(A-a). For A<=T-U,
the right-hand side is nondecreasing up to T-U and bounded by T there.
For A>=T-U it is bounded by A+U. For D<T the result follows directly
from D>=A+K. The same stream-wide rho works after summing over requests.
Both U and the maximum ratio are cached by lower.py. No observed backlog,
chosen placements, training seed or policy quantile enters this proof.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

if __package__:
    from . import lower as lb
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import lower as lb

# Same pinned physical library as REBUILD185. Mode 8 in the workload
# adapter directly emits the original asynchronous arrival sequence.
PINNED = {
    "edge185/engine.cpp": "5974c41ec6d4f309bd9451793bd45762b35c9f4f997440700e757c0e66eb2281",
    "edge185/workload.hpp": "b264bb7a0c329a9c64c4e03dc83197332419b7d58525207a1901728dccc7d30a",
    "edge184/frame.hpp": "ea1a2bd4f0ef2cb30a4b5d14ff449764ebeb667b29c2b4831812c97b675b68d2",
    "native/demand181.hpp": "5687b796b91c6605d787d68c1d9d2e41f18808e4b7a34d620de8536666b15c6c",
    "native/virtual_queue.hpp": "e117d5d6b48f7028e40c92d47f87060431b89dd77ffb0428b55c407d6ce018e3",
}


def envelope(bound):
    rows = bound["rows"]
    if len(rows) != lb.PERIODS:
        raise ValueError("incomplete replay")
    count = 0
    for row in rows:
        count += sum(map(sum, row["counts"][0]+row["counts"][1]))
        if (row["arrived"] != count or not 0 <= row["access_guard"] <= 1
                or not 0 <= row["universal_downstream_s"] <= row["downstream_s"] < math.inf):
            raise ValueError("invalid replay census or cost envelope")
    for key in ("universal_downstream_s", "downstream_s", "min_radio_s"):
        if math.fsum(row[key] for row in rows) != bound[key]:
            raise ValueError("inconsistent replay aggregate")
    if (count != bound["arrived"] or not count
            or bound["access_guard"] != max(r["access_guard"] for r in rows)
            or bound["downstream_s"]+bound["min_radio_s"] != bound["lower_s"]):
        raise ValueError("invalid stream envelope")
    return bound["universal_downstream_s"], bound["access_guard"]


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
    robust, rho = envelope(bound)
    n, k = bound["arrived"], bound["downstream_s"]
    actual = math.fsum(reference)
    extra = actual-bound["min_radio_s"]
    if extra < 0.:
        raise ArithmeticError("measured upload below exclusive lower bound")
    # Take the strongest of three proven bounds, keeping measured access
    # explicit even when the all-frame or original bound wins.
    floor = max(bound["lower_s"], actual+robust, actual+(k-rho*extra))
    if any(p["request_s"] < floor for p in pairs):
        raise ArithmeticError("settled policy cost below certified floor")
    return dict(seed=bound["seed"], inputs=bound["inputs"], arrived=n, periods=len(reference),
                different_placement_periods=len(changed), access_ledger_exact=True,
                access_ledger_sha256=hashlib.sha256(json.dumps(reference).encode()).hexdigest(),
                observed_access_s=actual, exclusive_access_lb_s=bound["min_radio_s"],
                cached_downstream_s=k, rho=rho, envelope_correction_s=rho*extra,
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
        raise FileNotFoundError("the existing REBUILD186 LB_main/replay.json is required")
    # None selects the load-only path. It cannot start a generator.
    cache = lb.prepare(None)
    if (lb.MODE != 8 or lb.RADIO != 300. or lb.MARGIN != 5.e-7 or lb.PERIODS != 168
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
                  flows=flows, panels=panels, mode=lb.MODE,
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
