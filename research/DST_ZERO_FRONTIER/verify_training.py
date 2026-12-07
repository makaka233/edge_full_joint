"""Audit paired cold starts, physical exposures, position updates, and complete training clocks."""
import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean

from .timeline import timeline


def read_json(path):
    return json.loads(path.read_bytes())


def records(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def worker(arm_root, seed):
    return arm_root / "training" / "workers" / "paired" / str(seed)


def snapshot(roots, arm, seed, gs):
    for root in reversed(roots):
        path = root / arm / "snapshots" / str(seed) / f"{gs}.json"
        if path.exists():
            return read_json(path)
    raise FileNotFoundError(f"No {arm}/{seed} snapshot at {gs} GS")


def verify_openings(roots, seed, last):
    fit_rows = []
    for root in roots:
        path = worker(root / "location", seed) / "position_updates.jsonl"
        fit_rows.extend(row for row in records(path) if row["gs"] <= last)
    initial = snapshot(roots, "location", seed, 0)["position_hash"]
    previous = initial
    fits = []
    cases = set()
    for expected, row in enumerate(fit_rows, 1):
        if row["fit"] != expected or row["head_before"] != previous:
            raise ValueError("Location history is discontinuous")
        previous = row["head_after"]
        windows = 0
        for opening in row["openings"]:
            case = opening["case"]
            if case["id"] in cases or case["split"] != "train" or case["part"] != "DS":
                raise ValueError("Expected fresh training-only position data")
            cases.add(case["id"])
            prefix = opening["period"] - 1
            windows += prefix + len(opening["measurements"]) * (prefix + 2)
        if row["auxiliary_physical_windows"] != windows or len(row["openings"]) != 4:
            raise ValueError("Inconsistent physical counterfactual budget")
        fits.append(dict(gs=row["gs"], windows=windows, comparisons=row["report"]["informative_pairs"],
                         gradient_updates=row["report"]["updates"], policy_changed=row["head_after"] != row["head_before"]))
    return fits, previous


def summarize_training(rows):
    blocks = []
    for start in range(0, len(rows), 32):
        part = rows[start:start + 32]
        completed = sum(r["completed_by_deadline"] for r in part)
        requests = sum(r["requests"] for r in part)
        blocks.append(dict(first=part[0]["gs"], last=part[-1]["gs"], requests=requests,
                           raw_reward=mean(r["raw_reward"] for r in part),
                           request_weighted_penalized_ms=sum(r["requests"] * r["penalized_e2e_ms"] for r in part) / requests,
                           completed_by_deadline=completed,
                           censored=sum(r["censored"] for r in part), dropped=sum(r["dropped"] for r in part)))
    return blocks


def audit_seed(roots, seed, last, formal):
    record = dict(seed=seed, arms={})
    traces = {}
    cold = {}
    for arm in ("native", "location"):
        paths = [root / arm for root in roots]
        cold[arm] = snapshot(roots, arm, seed, 0)
        initial = read_json(worker(paths[0], seed) / "initial.json")
        if initial["hashes"] != cold[arm]["hashes"] or any(cold[arm]["counts"].values()):
            raise ValueError(f"Nonempty or mismatched initial learner at {arm}/{seed}")
        for parent, continuation in zip(paths, paths[1:]):
            boundary = read_json(worker(parent, seed) / "finished.json")["checkpoint_gs"]
            earlier = snapshot(roots, arm, seed, boundary)
            restored = read_json(worker(continuation, seed) / "started.json")
            if restored["hashes"] != earlier["hashes"] or restored["counts"] != earlier["counts"]:
                raise ValueError("Continuation changed the saved policy or update counters")
        endpoint = snapshot(roots, arm, seed, last)
        finished = read_json(worker(paths[-1], seed) / "finished.json")
        if finished["stopped"] or finished["checkpoint_gs"] != last or finished["counts"] != endpoint["counts"]:
            raise ValueError(f"Missing full registered endpoint at {arm}/{seed}")
        if not all(endpoint["hashes"][k] != initial["hashes"][k] for k in ("D", "S_online", "T")):
            raise ValueError("An initial network did not change")
        traces[arm] = timeline(paths[0], seed, *paths[1:])
        rows = traces[arm]
        if [r["gs"] for r in rows] != list(range(1, last + 1)):
            raise ValueError("Missing factual GS")
        record["arms"][arm] = dict(counts=endpoint["counts"], hashes=endpoint["hashes"],
                                   factual_windows=dict(Counter(r["phase"] for r in rows)),
                                   blocks=summarize_training(rows))
    if cold["native"]["hashes"] != cold["location"]["hashes"]:
        raise ValueError("Paired networks must start identically")
    if formal:
        previous = read_json(worker(formal, seed) / "initial.json")
        if previous["hashes"] != cold["native"]["hashes"]:
            raise ValueError("Initial networks differ from the formal from-zero run")
    if traces["native"][:64] != traces["location"][:64]:
        raise ValueError("Pre-intervention training prefix changed")
    for n, h in zip(traces["native"], traces["location"], strict=True):
        if (n["phase"], n["period"], n["requests"]) != (h["phase"], h["period"], h["requests"]):
            raise ValueError("Unpaired factual window or demand")
    exposure = Counter()
    for root in roots:
        native = worker(root / "native", seed)
        location = worker(root / "location", seed)
        for name in ["native.jsonl", *(p.name for p in sorted(native.glob("timing.*.jsonl")))]:
            for n, h in zip(records(native / name), records(location / name), strict=True):
                if n["trace_sha256"] != h["trace_sha256"] or n["requests"] != h["requests"]:
                    raise ValueError("Matched physical arms saw different arrivals")
                exposure["factual_arrival_hashes_checked"] += 1
                exposure["different_active_layouts"] += n["active_matrix"] != h["active_matrix"]
    if exposure["factual_arrival_hashes_checked"] != last - 32:
        raise ValueError("Missing per-window arrivals after the 32 warmup windows")
    fits, head = verify_openings(roots, seed, last)
    endpoint = snapshot(roots, "location", seed, last)
    if not fits or endpoint["position_hash"] != head or endpoint["position_updates"] != len(fits):
        raise ValueError("Endpoint does not match executed deployment updates")
    record.update(identical_initial_networks=True, identical_preintervention_windows=64,
                  formal_initial_hashes_matched=bool(formal), exposure=dict(exposure), position_fits=fits,
                  extra_location_physical_windows=sum(f["windows"] for f in fits),
                  position_gradient_updates=sum(f["gradient_updates"] for f in fits))
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--continuation", type=Path, action="append", default=[])
    parser.add_argument("--formal-from-zero", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(20261113, 20261118)))
    parser.add_argument("--last", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    roots = [args.train, *args.continuation]
    trials = [audit_seed(roots, seed, args.last, args.formal_from_zero) for seed in args.seeds]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(last=args.last, seeds=trials), indent=2) + "\n", encoding="utf-8")
