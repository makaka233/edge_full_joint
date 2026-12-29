"""Offline paired REBUILD192 ledgers, from project root, no model loading.

python -B -m research.REBUILD192.paired_runs --out h1_snapshot_01
Add --dev NAME once per completed validate run for same-system checkpoint tests.
Only --out (a new direct child of runs/results/REBUILD192) is created.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import time

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name] = "1"
import numpy as np

if __package__:
    from .learning_curves import ROOT, plan, require, series, validate, verify_updates
else:
    from learning_curves import ROOT, plan, require, series, validate, verify_updates


def folder(name):
    require(re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_-]*", name),
            f"expected a single run identifier: {name}")
    path = ROOT / name
    require(path.resolve().parent == ROOT.resolve() and not path.is_symlink(), name)
    return path


def read(path):
    return json.loads(path.read_bytes())


def digest(data):
    return hashlib.sha256(data).hexdigest()


def physical(meta):
    hashes = meta["hashes"]
    keys = {"catalog192.py", "world192.py", "management192.py", "engine.cpp",
            "flow.hpp", "processor.hpp", "activation.hpp", "feasible.hpp", "legal.cpp"}
    require(keys <= hashes.keys() and meta["dll"], "missing physical code fingerprints")
    return {k: hashes[k] for k in sorted(keys)} | {"dll": meta["dll"]}


def snapshot(path):
    meta = read(path / "run.json")
    args = meta["argv"]
    require(args[1:3] == ["study192", "learn"], str(path))
    budget = {"steps": 12, "pairs": 2, **plan(args)}
    lr = float(args[args.index("--lr")+1]) if "--lr" in args else .04
    require(math.isfinite(lr) and lr >= 0, "invalid actor learning rate")
    # The writer commits episodes, then the checkpoint, then one update line.
    # A single pending update is retained in audit but cannot enter a contrast.
    for attempt in range(5):
        end = path / "summary.json"
        finished = read(end) if end.exists() else None
        log = (path / "updates.jsonl").read_bytes()
        raw = (path / "episodes.jsonl").read_bytes()
        if (log.endswith(b"\n") and raw.endswith(b"\n")
                and log == (path / "updates.jsonl").read_bytes()):
            break
        time.sleep(.1)
    else:
        raise ValueError(f"ledger changing or truncated, retry: {path}")
    lines = log.splitlines()
    n = len(lines)
    count = 2 * budget["pairs"] * n
    events = raw.splitlines()
    pending = [json.loads(x) for x in events[count:]]
    require(not pending or (finished is None and n < budget["updates"]
            and len(pending) <= 2 * budget["pairs"]
            and all(x["update"] == n+1 for x in pending)), "invalid uncommitted tail")
    batches = validate(events[:count], budget, finished)
    verify_updates(lines, series(batches, 1))
    records = [json.loads(x) for x in lines]
    for u, row in enumerate(records, 1):
        require((path / f"w{u:05d}.pt").is_file(), f"missing checkpoint {path} {u}")
        require(len(row["pair"]) == budget["pairs"] and row["direction_norm"] >= 0
                and math.isfinite(row["delta"]) and row["delta"] >= 0
                and math.isclose(row["delta"], lr * row["direction_norm"],
                                 rel_tol=1e-8, abs_tol=1e-12)
                and (lr != 0 or row["delta"] == 0), f"actor step mismatch {path} {u}")
    require(all(r["split"] == "fit" and type(r["hash"]) is int and r["seed"] == budget["seed"]
                for batch in batches for r in batch), f"invalid training records in {path}")
    audit = dict(name=path.name, revision=meta["revision"], argv=args, plan=budget,
                 completed_updates=n, summary=finished, episode_sha256=digest(raw),
                 update_sha256=digest(log), pending_episodes=pending, actor_lr=lr,
                 replay_max_error=max(x["max_error"] for r in records for x in r["pair"]),
                 exp_underflow=sum(r.get("exp_underflow", 0) for b in batches for r in b),
                 actor_changed_updates=sum(x["delta"] > 0 for x in records))
    return meta, batches, records, audit


def percentile(hist, p):
    # simulation/world192.py returns the upper edge, 512 bins per octave.
    i = np.searchsorted(hist.cumsum(), math.ceil(hist.sum() * p))
    return 2.0 ** ((int(i) + 1) / 512 - 24)


TAIL = {"p95": .95, "p99": .99, "p999": .999}


def inspect(row, path):
    """Audit inventory, natural settlement, area, tails and the exogenous history."""
    with np.load(path, allow_pickle=False) as tape:
        h = tape["hist"].astype(np.int64)
        f, past = tape["frames"], tape["history"]
    n = row["requests"]
    require(h.shape == (32768,) and (h >= 0).all() and f.shape == (8 * row["steps"], 24)
            and np.isfinite(f).all() and f[:, 0].sum() == f[:, 1].sum()
            == past.sum() == h.sum() == n > 0, f"request inventory {path}")
    total = row["total"]
    require(total > 0 and total == f[-1, 20] and row["elapsed_physical"] == f[-1, 19]
            and np.array_equal(past.sum(axis=(1, 2)), f[:, 0])
            and row["backlog"] == f[:, 4].max() and row["maximum"] == f[:, 17].max()
            and math.isclose(total / n, row["delay"], rel_tol=1e-9)
            and all(math.isclose(total, f[:, k].sum(), rel_tol=1e-8) for k in (2, 3))
            and all(row[k] == percentile(h, p) for k, p in TAIL.items()), f"bad ledger {path}")
    require(row["elapsed_physical"] >= 7200 * row["steps"], f"truncated {path}")
    return h, digest(past.tobytes())


def system(rows, files):
    hist = np.zeros(32768, np.int64)
    keys = set()
    entries = []
    for a, (row, path) in enumerate(zip(rows, files, strict=True)):
        h, history = inspect(row, path)
        hist += h
        require(row["arm"] == a and type(row["hash"]) is int, str(path))
        keys.add(tuple(row[k] for k in ("split", "index", "seed", "hash", "steps",
                                        "requests", "nodes", "update")) + (history,))
        entries.append({k: row[k] for k in ("arm", "total", "delay", "backlog", "maximum",
                                            "elapsed_physical", *TAIL)})
    require(len(keys) == 1, "within-system pairing failure")
    total = math.fsum(r["total"] for r in rows)
    severe = sum(r["backlog"] > 10000 for r in rows)
    drain = max(r["elapsed_physical"] - r["steps"] * 7200 for r in rows)
    metrics = dict(total=total, delay=total / int(hist.sum()), severe=int(severe > 0),
                   severe_episodes=severe, backlog=max(r["backlog"] for r in rows),
                   drain_s=drain, stable=not severe and drain <= 900,
                   maximum=max(r["maximum"] for r in rows), episodes=entries)
    # Diagnostic thresholds at exact histogram edges, not acceptance cutoffs.
    metrics.update(requests_ge_1s=int(hist[24*512:].sum()),
                   requests_ge_16s=int(hist[28*512:].sum()))
    metrics.update({k: percentile(hist, p) for k, p in TAIL.items()})
    # Store only occupied bins, to avoid keeping a dense histogram per system.
    bins = np.flatnonzero(hist)
    return keys.pop(), metrics, (bins, hist[bins])


def paired(left, right):
    key, a, ah = left
    require(key == right[0] and len(a["episodes"]) == len(right[1]["episodes"]),
            f"unmatched seed/system/flow/requests: {key} vs {right[0]}")
    split, index, seed, flow, steps, n, nodes, u, history = key
    b = right[1]
    return dict(index=index, split=split, seed=seed, hash=flow, steps=steps, nodes=nodes,
                update=u, history_sha256=history, requests=n * len(a["episodes"]),
                full=a, reference=b, improvement=1 - a["delay"] / b["delay"],
                both_stable=a["stable"] and b["stable"], hist=(ah, right[2]))


def fit_systems(path, batches):
    out = {}
    for batch in batches:
        for i in range(0, len(batch), 2):
            rows = batch[i:i+2]
            r = rows[0]
            key = (r["update"], r["index"])
            require(r["split"] == "fit" and key not in out, str(key))
            files = [path / f"e{key[0]:05d}_{key[1]}_{arm}.npz" for arm in (0, 1)]
            out[key] = system(rows, files)
    return out


def summarize(rows, draws, seed):
    n = len(rows)
    if not n:
        return dict(systems=0, status="undetermined: empty stratum")
    # First row is the observed estimate. Resample whole paired systems, never
    # requests or arms. Recompute ratios from sums on each draw.
    rng = np.random.default_rng(seed)
    sample = np.vstack((np.arange(n), rng.integers(n, size=(draws, n))))
    counts = np.array([r["requests"] for r in rows])[sample].sum(1)
    episodes = sum(len(r["full"]["episodes"]) for r in rows)
    result = dict(systems=n, requests=int(counts[0]), episodes=episodes, metrics={})

    def estimate(v):
        ci = np.quantile(v[1:], [.025, .975]).tolist() if n > 1 else None
        return dict(value=float(v[0]), paired_percentile_95=ci)

    stats = {}
    for side, label in enumerate(("full", "reference")):
        group = [r[label] for r in rows]

        def column(k):
            return np.array([x[k] for x in group])[sample]

        def worst(k):
            r = max(rows, key=lambda y: y[label][k])
            return dict(index=r["index"], update=r["update"], value=r[label][k])

        hist = np.zeros(32768, np.int64)
        for row in rows:
            ix, mass = row["hist"][side]
            hist[ix] += mass
        require(hist.sum() == counts[0], "pooled counts differ")
        severe = column("severe").sum(1)
        stats[label] = dict(weighted_s=column("total").sum(1) / counts,
                            median_system_s=np.median(column("delay"), axis=1),
                            severe_system_risk=severe / n,
                            severe_episode_risk=column("severe_episodes").sum(1) / episodes,
                            unstable_risk=1 - column("stable").mean(1),
                            request_ge_1s=column("requests_ge_1s").sum(1) / counts,
                            request_ge_16s=column("requests_ge_16s").sum(1) / counts,
                            mean_system_p999_s=column("p999").mean(1))
        result[label] = dict(total_s=math.fsum(x["total"] for x in group),
                             severe_systems=int(severe[0]),
                             severe_episodes=sum(x["severe_episodes"] for x in group),
                             pooled_request_s={k: percentile(hist, p) for k, p in TAIL.items()},
                             worst={k: worst(k) for k in ("delay", "backlog", "maximum", "p999")})
    a, b = stats.values()
    for k in a:
        result["metrics"][k] = dict(full=float(a[k][0]), reference=float(b[k][0]),
                                    full_minus_reference=estimate(a[k] - b[k]))
    gain = np.array([r["improvement"] for r in rows])[sample]
    for name, values in (("weighted_gain", 1 - a["weighted_s"] / b["weighted_s"]),
                         ("median_paired_gain", np.median(gain, axis=1)),
                         ("win_fraction", (gain > 0).mean(1))):
        result[name] = estimate(values)
    result.update(wins=int((gain[0] > 0).sum()), ties=int((gain[0] == 0).sum()),
                  gain_at_least_10pct=int((gain[0] >= .1).sum()))
    for key, func in (("largest_loss", max), ("largest_saving", min)):
        def gap(r):
            return r["full"]["total"] - r["reference"]["total"]
        r = func(rows, key=gap)
        present = gap(r) > 0 if key == "largest_loss" else gap(r) < 0
        result[key] = (dict(index=r["index"], update=r["update"],
                            signed_contribution_s=gap(r) / int(counts[0])) if present else None)
    result["unresolved"] = [
        name for name, field, threshold in (
            ("weighted direction", result["weighted_gain"], 0),
            ("majority", result["win_fraction"], .5),
            ("median 10%", result["median_paired_gain"], .1),
            ("severe risk direction", result["metrics"]["severe_system_risk"]["full_minus_reference"], 0))
        if n == 1 or field["paired_percentile_95"][0] <= threshold <= field["paired_percentile_95"][1]]
    return result


def compare(rows, args):
    require(rows and len(rows) == len({r["index"] for r in rows}), "empty or reused systems")
    partitions = {"all": rows,
                  "jointly_stable": [r for r in rows if r["both_stable"]],
                  "either_unstable": [r for r in rows if not r["both_stable"]]}
    result = {k: summarize(v, args.draws, args.bootstrap_seed) for k, v in partitions.items()}
    result["stability_pairs"] = {
        f"full_{int(a)}_reference_{int(b)}": sum(
            (r["full"]["stable"], r["reference"]["stable"]) == (a, b) for r in rows)
        for a in (False, True) for b in (False, True)}
    ordinary = result["jointly_stable"]
    result["descriptive_checks_only"] = dict(
        all_request_delay_lower=result["all"]["weighted_gain"]["value"] > 0,
        strict_majority=result["all"]["wins"] > len(rows)/2,
        severe_systems_not_increased=result["all"]["full"]["severe_systems"]
                                     <= result["all"]["reference"]["severe_systems"],
        stable_median_gain_at_least_10pct=(
            ordinary["median_paired_gain"]["value"] >= .1 if ordinary["systems"] else None))
    return result


def training(args):
    paths = [folder(x) for x in (args.full, args.reference)]
    require(paths[0] != paths[1], "expected two runs")
    left, right = [snapshot(p) for p in paths]
    meta, _, _, a = left
    other, _, _, b = right
    require(a["plan"] == b["plan"], "seed or training budgets differ")
    require(physical(meta) == physical(other), "physical implementations differ")
    n = min(a["completed_updates"], b["completed_updates"])
    finished = all(x["summary"] is not None for x in (a, b))
    systems = []
    for path, (_, batches, records, audit) in zip(paths, (left, right)):
        systems.append(fit_systems(path, batches[:n]))
        audit["unpaired_complete_updates"] = [r["update"] for r in records[n:]]
        audit["unpaired_episodes"] = [row for batch in batches[n:] for row in batch]
        audit["common_actor_changed_updates"] = sum(x["delta"] > 0 for x in records[:n])
        audit["common_actor_path_length"] = math.fsum(x["delta"] for x in records[:n])
    x, y = systems
    require(x.keys() == y.keys(), "different common fit systems or updates")
    rows = [paired(x[k], y[k]) for k in sorted(x)]
    if (args.full, args.reference) == ("h1_full", "h1_frozen"):
        require(a["plan"] == dict(seed=192921, steps=12, pairs=2, updates=256)
                and meta["hashes"] == other["hashes"]
                and a["actor_lr"] == .04 and b["actor_lr"] == 0
                and a["common_actor_changed_updates"] > 0
                and b["common_actor_changed_updates"] == 0, "mismatched H1 experiment")
        require(all(r["full"] == r["reference"] for r in rows if r["update"] == 1),
                "H1 rollouts differ before first actor step")
    report = dict(status="complete" if finished else "partial_common_prefix",
                  common_updates=n, full=a, reference=b, physical=physical(meta),
                  identical_source_hashes=meta["hashes"] == other["hashes"],
                  all_updates=compare(rows, args))
    # Update u's rollout uses weights u-1. These are new fit systems, never
    # evidence that checkpoint 256 improved over 48 on the SAME systems.
    if n > 48:
        report["after_update_48"] = compare([r for r in rows if r["update"] > 48], args)
    return report, rows


def development(name, args, training_report):
    path = folder(name)
    meta, sources, summary = [read(path / f"{k}.json") for k in ("run", "sources", "summary")]
    argv = meta["argv"]
    require(argv[1:3] == ["study192", "validate"] and
            physical(meta) == training_report["physical"], "different validation physics")
    first, count, steps = [int(argv[argv.index("--"+k)+1]) for k in ("first", "systems", "steps")]
    rolls = int(argv[argv.index("--rolls")+1]) if "--rolls" in argv else 1
    indices = list(range(first, first+count))
    require({p.stem for p in path.glob("*.json") if p.stem.isdecimal()} ==
            {str(i) for i in indices}, "incomplete or extra dev systems")
    require(summary["results"].keys() == sources.keys(), "dev ledger/source mismatch")
    groups = {}
    for label in sources:
        src, u, mode = label.rsplit("-", 2)
        if src in (args.full, args.reference) and mode == "base":
            checkpoint = folder(src) / f"w{int(u):05d}.pt"
            require(sources[label] == digest(checkpoint.read_bytes()), f"checkpoint mismatch {label}")
            groups[label] = []
    require(groups, "no matching base groups")
    for i in indices:
        ledger = read(path / f"{i}.json")
        require(ledger.keys() == sources.keys(), f"incomplete dev ledger {i}")
        for label in groups:
            rr = sorted(ledger[label], key=lambda r: r["arm"])
            require(len(rr) == rolls and all(r["index"] == i and r["split"] == "dev"
                    and r["steps"] == steps and r["update"] is None for r in rr),
                    f"bad dev system {label} {i}")
            files = [path / f"{i}_{label}_{a}.npz" for a in range(rolls)]
            groups[label].append(system(rr, files))
    for label, batch in groups.items():
        s = summary["results"][label]
        n = sum(x[0][5] * rolls for x in batch)
        require(s["cases"] == count * rolls and s["requests"] == n and
                s["severe"] == sum(x[1]["severe_episodes"] for x in batch) and
                math.isclose(s["delay"], math.fsum(x[1]["total"] for x in batch)/n),
                f"dev summary mismatch {label}")
    comparisons = {}
    evidence = {}
    targets = set()
    for label, data in groups.items():
        src, u, _ = label.rsplit("-", 2)
        targets.add((src, int(u)))
        require([s[0] for s in data] == [s[0] for s in next(iter(groups.values()))],
                f"dev system or flow mismatch at {label}")
    for src, u in sorted(targets):
        # Only between-run comparisons at the same checkpoint and the
        # pre-registered later-vs-48 contrast within each run.
        x = f"{src}-{u}-base"
        refs = []
        if src == args.full and (args.reference, u) in targets:
            refs.append(f"{args.reference}-{u}-base")
        if u == 256 and (src, 48) in targets:
            refs.append(f"{src}-48-base")
        for y in refs:
            key = x + "_vs_" + y
            pairs = [paired(a, b) for a, b in zip(groups[x], groups[y], strict=True)]
            comparisons[key] = compare(pairs, args)
            evidence[key] = pairs
    require(comparisons, "no matched checkpoint contrasts")
    used = {label for k in comparisons for label in k.split("_vs_")}
    return dict(revision=meta["revision"], argv=argv, steps=steps, sources=sources,
                groups_used=sorted(used), groups_without_contrast=sorted(sources.keys() - used),
                comparisons=comparisons), evidence


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--full", default="h1_full")
    cli.add_argument("--reference", default="h1_frozen")
    cli.add_argument("--dev", action="append", default=[], help="completed validation run, repeatable")
    cli.add_argument("--draws", type=int, default=4000)
    cli.add_argument("--bootstrap-seed", type=int, default=192001)
    cli.add_argument("--out", required=True, help="new statistics directory name, not a path")
    args = cli.parse_args()
    require(args.draws >= 100 and args.bootstrap_seed >= 0, "invalid bootstrap settings")
    require(len(set(args.dev)) == len(args.dev), "duplicate --dev")
    out = folder(args.out)
    require(not out.exists(), "statistics directory already exists")
    report, rows = training(args)
    evidence = {"fit": rows}
    result = dict(options=vars(args), script_sha256=digest(Path(__file__).read_bytes()),
                  training=report, development={}, notes=[
        "Observational summaries only. Full is the first named policy, reference the second.",
        "Gain = 1 - full/reference. Negative delay and risk differences favor full.",
        "One draw resamples whole systems with all arms on both sides, weighted ratios recomputed.",
        "Percentile intervals are descriptive. One training path is adaptive, not independent seeds.",
        "No observed severe cases cannot establish zero risk. Small strata may give degenerate intervals.",
        "Severe uses any frame-end backlog >10000. Stable additionally requires drain <=900s in every arm.",
        "Post-outcome strata do not replace all requests. Stability_pairs uses 1 for stable.",
        "Request quantiles pool raw histograms, reporting upper edges. 1s/16s tails are diagnostics.",
        "Actor step audit checks logged delta against lr times direction norm, without loading model weights.",
        "Fit update u samples policy u-1. Fit windows use distinct systems, not checkpoint comparisons.",
        "Missing same-system 256 vs 48 or 336-step dev contrasts remain undetermined.",
        "Single seed development comparisons cannot establish sustained convergence or generalization."])
    for name in args.dev:
        summary, cases = development(name, args, report)
        result["development"][name] = summary
        evidence.update({name + "/" + k: v for k, v in cases.items()})
    out.mkdir()
    with (out / "systems.jsonl").open("x", encoding="utf8") as stream:
        for label, records in evidence.items():
            for row in records:
                public = {k: v for k, v in row.items() if k != "hist"}
                print(json.dumps(dict(contrast=label, **public), allow_nan=False), file=stream)
    with (out / "report.json").open("x", encoding="utf8") as stream:
        print(json.dumps(result, indent=2, allow_nan=False), file=stream)
    print(out, report["status"], report["common_updates"], "common updates")


if __name__ == "__main__":
    main()
