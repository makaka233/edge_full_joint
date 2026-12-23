"""Read-only recheck of completed runs. No policy calls or simulator interaction."""
import argparse
import gzip
import hashlib
import json
import math
import statistics
from pathlib import Path

import numpy as np


def read(path):
    if not path.exists():
        with gzip.open(str(path)+".gz", "rt") as stream:
            return json.load(stream)
    return json.loads(path.read_bytes())


def weighted(rows):
    settled = [r for r in rows if r["status"] in ("settled", "window")]
    if not settled:
        return None
    return 1000 * math.fsum(r["area"] for r in settled) / sum(r["arrivals"] for r in settled)


def check_row(row):
    t, n, a = 0., 0, 0.
    for step in row["steps"]:
        report, risk = step["report"], step["risk"]
        if not (t < report["time"] and n <= report["arrived"] and a <= risk["area"]
                and report["completed"] + report["pending"] == report["arrived"]
                and math.isclose(report["delay"] + report["age"], risk["area"],
                                 rel_tol=1e-8, abs_tol=1e-6)):
            raise ValueError("invalid time or conservation")
        t, n, a = report["time"], report["arrived"], risk["area"]
        if "packed" in step:
            counts = np.unpackbits(np.frombuffer(bytes.fromhex(step["packed"]), np.uint8)).reshape(22, 32).sum(1)
            if not counts.all() or counts.tolist() != step["copies"]:
                raise ValueError("deployment mismatch")
    if (a, n) != (row["area"], row["arrivals"]):
        raise ValueError("totals mismatch")
    if row["status"] == "settled" and not (report["done"] and report["pending"] == 0
                                          and not risk["reason"] and t >= 168*7200):
        raise ValueError("incomplete final settlement")
    if (row["status"] == "risk") != bool(risk["reason"]):
        raise ValueError("risk mismatch")


def first_deployments(rows):
    return np.stack([np.unpackbits(np.frombuffer(bytes.fromhex(r["steps"][0]["packed"]),
                                                np.uint8)).reshape(22, 32) for r in rows])


def check_run(folder, split):
    folder = Path(folder)
    meta = read(folder/"status.json")
    if meta["state"] != "done":
        raise ValueError("audit expects a completed run")
    c = meta["config"]
    if split == "holdout" and not c.get("holdout_seeds"):
        raise ValueError("no independent scenarios in this run")
    total = 0
    models = {}
    for seed in c["seeds"]:
        dev, evaluation = [], {}
        updates = hist = 0
        points = []
        files = []
        for k in range(c["batches"]+1):
            if k:
                tag = "stream" if k > c["single_period_batches"] else "train"
                files.append((tag, k))
            if k in c["checkpoints"]:
                files.append(("dev", k))
        files.extend([("eval", 0), ("eval", c["batches"])])
        if c.get("holdout_seeds"):
            files.extend([("holdout", 0), ("holdout", c["batches"])])
        for kind, k in files:
            info = read(folder/f"{seed}-{kind}-{k:03}.json")
            rows, m = info["rows"], info["metrics"]
            if kind in ("eval", "holdout"):
                expected = c["test_seeds" if kind == "eval" else "holdout_seeds"]
            elif kind == "dev":
                expected = [c["development_start"] + i for i in range(8)]
            else:
                expected = [c["train_start"] + c["scenes"]*(k-1) + i
                            for i in range(c["scenes"]) for _ in range(c["repeats"])]
            if expected != [r["seed"] for r in rows]:
                raise ValueError("scenario mismatch")
            for r in rows:
                check_row(r)
                total += len(r["steps"])
            if kind in ("eval", "holdout"):
                if kind == split:
                    evaluation[k] = rows
            elif kind == "dev":
                dev.append(dict(updates=updates, ms=weighted(rows), risk=sum(r["status"]=="risk" for r in rows),
                                severe=sum(r["status"]=="risk" or r["area"] >= 10*r["arrivals"] for r in rows),
                                under_one=sum(r["status"]=="window" and r["area"]<r["arrivals"] for r in rows)))
                dev[-1]["first_copies"] = float(first_deployments(rows).sum((1, 2)).mean())
                points.append(rows)
            else:
                updates += int(m.get("updated", 0)) + sum(int(b["updated"]) for b in info.get("blocks", []))
                hist += m["complete_history"]
        pairs = []
        for a, b in zip(evaluation[0], evaluation[c["batches"]], strict=True):
            for x, y in zip(a["steps"], b["steps"]):
                if x["stamp"] != y["stamp"]:
                    raise ValueError("exogenous frame mismatch")
                if x["report"]["time"] == y["report"]["time"] and x["fingerprint"] != y["fingerprint"]:
                    raise ValueError("arrival mismatch")
            complete = a["status"] == b["status"] == "settled"
            if complete and a["arrivals"] != b["arrivals"]:
                raise ValueError("paired arrivals differ")
            pairs.append(dict(seed=a["seed"], initial=a["status"], final=b["status"],
                              ms=weighted([b]), arrivals=b["arrivals"], initial_hours=a["seconds"]/3600,
                              observed_area=a["area"], final_area=b["area"],
                              lower_bound=1-b["area"]/a["area"] if b["status"]=="settled" else None,
                              pending=b["peak_pending"],
                              gain=1-b["area"]/a["area"] if complete else None,
                              final_below_observed_initial=b["status"]=="settled" and b["area"]<a["area"]))
        final = evaluation[c["batches"]]
        ok = all(r["status"] == "settled" for r in final)
        combined = weighted(final) if ok else None
        stored = meta["assessment"].get(split, meta["assessment"])[str(seed)]
        if (stored["final"]["delay"] is None) == ok or (ok and not math.isclose(
                stored["final"]["delay"] * 1000, combined)):
            raise ValueError("acceptance aggregation mismatch")
        comparisons = []
        for previous, current, u, v in zip(points, points[1:], dev, dev[1:]):
            matched = [(a["sum_s"]-b["sum_s"])*1000 for a,b in zip(previous, current)
                       if a["status"] == b["status"] == "window" and a["sum_s"]<1 and b["sum_s"]<1]
            x, y = first_deployments(previous), first_deployments(current)
            # Row-wise lower bound on moves after matching identical placements.
            flips = np.count_nonzero(x != y, axis=2)
            counts = np.abs(x.astype(int).sum(2)-y.astype(int).sum(2))
            moves = float(((flips-counts)/2).sum(1).mean())
            comparisons.append(dict(start=u["updates"], end=v["updates"], paired=len(matched),
                                    min_moves=moves, count_change=float(counts.sum(1).mean()),
                                    wins=sum(x>0 for x in matched),
                                    median_ms=statistics.median(matched) if matched else None))
        base = math.fsum(r["area"] for r in evaluation[0])
        bound = 1-math.fsum(r["area"] for r in final)/base if ok else None
        model = folder/f"{seed}.pt"
        models[seed] = dict(bound=bound, updates=updates, full_history=hist, dev=dev, comparisons=comparisons,
                            pairs=pairs, pooled_ms=combined, verdict=stored["verdict"],
                            model_sha256=hashlib.sha256(model.read_bytes()).hexdigest() if model.exists() else None)
    if total != meta["calls"]:
        raise ValueError("engine call count mismatch")
    return dict(split=split, commit=meta["version"]["commit"], calls=total, models=models)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--split", choices=["eval", "holdout"], default="holdout")
    args = parser.parse_args()
    print(json.dumps(check_run(args.folder, args.split), allow_nan=False, indent=2))
