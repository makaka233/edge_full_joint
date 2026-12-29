"""Read the retained paired ledgers, without importing the intervention code.

From the repository root: python -B -m research.REBUILD192.analyze_pairs
Only the aggregate JSON is written. No simulations, selections or retraining.
"""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from simulation.catalog192 import M, draw

ROOT = Path(__file__).resolve().parents[2]
FOLDER = ROOT / "runs/results/REBUILD192/paired_a"
IDS = range(100, 148)
CLASSES = ("position", "identity", "count", "joint")
THRESHOLDS = {"5ms": (5, False), "20ms": (20, False),
              "2pct": (2, True), "10pct": (10, True)}
FILTERS = {
    "all": lambda a: True,
    "boundary": lambda a: a["backlog"] <= 10000,
    "boundary_and_drain": lambda a: a["backlog"] <= 10000 and a["extra_s"] <= 900,
    "strict": lambda a: a["backlog"] <= 100 and a["ms"] <= 2000,
}


def require(condition, why):
    if not condition:
        raise ValueError(why)


def check_case(raw, idx, run):
    require(raw["complete"] and raw["index"] == idx and raw["split"] == "physics"
            and raw["revision"] == run["revision"] and raw["windows"] == 8
            and raw["initial"] == "empty" and raw["deployment"] == "fixed"
            and raw["dispatch"] == 0, "incomplete or mixed execution")
    s = draw("physics", idx)
    need = np.column_stack((s.ram, s.disk)).astype(np.int64)
    actions, arms = {}, {}
    reference = None
    for name, rec in raw["arms"].items():
        x = np.asarray(rec["x"])
        require(x.shape == (M, s.n) and np.isin(x, [0, 1]).all()
                and (x.sum(1) > 0).all() and (x.T @ need[:M] <= need[M:]).all(),
                f"illegal {name}")
        actions[name] = x
        a = rec["summary"]
        w = np.array(rec["windows"])
        n = a["requests"]
        arrival = n, a["hash"], rec["history_sha256"], tuple(w[:, 0])
        if reference is None:
            reference = arrival
        require(reference == arrival and w.shape == (8, 24) and np.isfinite(w).all()
                and n > 0 and n == w[:, 0].sum() == w[:, 1].sum() == sum(rec["histogram"][1])
                and w[-1, 23] == 0 and a["backlog"] == w[:, 4].max()
                and a["elapsed_physical"] == w[-1, 19] >= w[-1, 18] == 7200,
                f"unpaired or unsettled {name}")
        total = w[-1, 20]
        np.testing.assert_allclose(
            [w[:, 2].sum(), w[:, 3].sum(), w[:, 8:11].sum(), w[-1, 21], w[-1, 22],
             np.asarray(rec["resources"])[:, 2].sum(), a["total"], n * a["delay"]],
            total, rtol=1.e-8, atol=1.e-9)
        arms[name] = dict(ms=1000 * total / n, backlog=a["backlog"], peak=a["peak"],
                          extra_s=w[-1, 19] - w[-1, 18], before_drain=int(w[-1, 4]),
                          p99_ms=1000 * a["p99"], cpu_wire_radio_ms=(1000*w[:, 8:11].sum(0)/n).tolist())
    base = actions["base"]
    expected = {"base"}
    for label in CLASSES:
        choice = raw["plan"][label]["selected"]
        if choice is None:
            continue
        if label == "joint":
            expected.update(("A", "B", "AB"))
            a, b = actions["A"] - base, actions["B"] - base
            require(not ((a != 0).any(0) & (b != 0).any(0)).any()
                    and not ((a != 0).any(1) & (b != 0).any(1)).any()
                    and np.array_equal(actions["AB"], base + a + b), "noncommuting pair")
            for k in ("A", "B", "AB"):
                np.testing.assert_array_equal(actions[k].sum(1), base.sum(1))
            continue
        expected.add(label)
        x = actions[label]
        if label == "count":
            require(np.abs(x - base).sum() == 1 and (x - base).sum() == choice["change"],
                    "copy change")
        else:
            np.testing.assert_array_equal(x.sum(1), base.sum(1))
            if label == "identity":
                np.testing.assert_array_equal(x.T @ need[:M], base.T @ need[:M])
            if choice["same_node_counts"]:
                np.testing.assert_array_equal(x.sum(0), base.sum(0))
    require(set(arms) == expected, "unaccounted comparison")
    return dict(index=idx, requests=n, plan=raw["plan"], arms=arms)


def distribution(values):
    names = ("min", "p10", "p25", "median", "p75", "p90", "max")
    return dict(zip(names, np.quantile(values, [0, .1, .25, .5, .75, .9, 1]).tolist()))


def effect(rows, weights):
    """Positive means higher cost. Percentages always use that system's base."""
    if not rows:
        return {"n": 0, "estimates": None}
    n = np.array([r["requests"] for r in rows])
    base = np.array([r["arms"]["base"]["ms"] for r in rows])
    delta = sum(c * np.array([r["arms"][k]["ms"] for r in rows])
                for k, c in weights.items())
    pct = 100 * delta / base
    avg = lambda v: float(np.average(v, weights=n))
    def example(i):
        return dict(index=rows[i]["index"], delta_ms=delta[i], delta_pct=pct[i])
    def tally(v, t):
        return dict(improved=int((v < -t).sum()), worsened=int((v > t).sum()),
                    absolute=int((np.abs(v) > t).sum()))
    return dict(n=len(rows), requests=int(n.sum()), weights=weights,
                pooled_base_ms=avg(base), pooled_delta_ms=avg(delta),
                pooled_pct=100*avg(delta)/avg(base), pooled_absolute_ms=avg(np.abs(delta)),
                signed_ms=distribution(delta), absolute_ms=distribution(np.abs(delta)),
                signed_pct=distribution(pct), absolute_pct=distribution(np.abs(pct)),
                sign=tally(delta, 0), minimum=example(np.argmin(delta)),
                maximum=example(np.argmax(delta)),
                exceeds={k: tally(pct if relative else delta, t)
                         for k, (t, relative) in THRESHOLDS.items()})


def four_grid(rows):
    # A|B and B|A are contrasted with their own unconditioned effects.
    if not rows:
        return dict(n=0, reversals=None, interaction=None)
    result = {"n": len(rows)}
    for label, weights in {
            "A": {"A": 1, "base": -1}, "B": {"B": 1, "base": -1},
            "AB": {"AB": 1, "base": -1}, "A_given_B": {"AB": 1, "B": -1},
            "B_given_A": {"AB": 1, "A": -1},
            "interaction": {"AB": 1, "A": -1, "B": -1, "base": 1}}.items():
        result[label] = effect(rows, weights)
    flips = {"any": [], **{k: [] for k in THRESHOLDS}}
    for r in rows:
        y = {k: arm["ms"] for k, arm in r["arms"].items()}
        for i, j in (("A", "B"), ("B", "A")):
            u, v = y[i] - y["base"], y["AB"] - y[j]
            if u * v >= 0:
                continue
            item = dict(index=r["index"], move=i, alone_ms=u, conditional_ms=v)
            flips["any"].append(item)
            for k, (t, rel) in THRESHOLDS.items():
                if min(abs(u), abs(v)) > (t * y["base"] / 100 if rel else t):
                    flips[k].append(item)
    result["reversals"] = {k: dict(systems=len({e["index"] for e in v}), moves=v)
                           for k, v in flips.items()}
    return result


def summarize(rows, label):
    required = ["base", "A", "B", "AB"] if label == "joint" else ["base", label]
    available = [r for r in rows if all(k in r["arms"] for k in required)]
    report = dict(available=len(available),
                  not_selected=[r["index"] for r in rows if r["plan"][label]["selected"] is None])
    if label in ("identity", "count"):
        key = "same_node_counts" if label == "identity" else "change"
        report[key] = dict(Counter(str(r["plan"][label]["selected"][key]) for r in available))
    for subset, accept in FILTERS.items():
        subset_rows = [r for r in available if all(accept(r["arms"][k]) for k in required)]
        result = four_grid(subset_rows) if label == "joint" else effect(
            subset_rows, {label: 1, "base": -1})
        result["excluded"] = [r["index"] for r in available
                              if not all(accept(r["arms"][k]) for k in required)]
        report[subset] = result
    return report


def main():
    run = json.loads((FOLDER / "run.json").read_text(encoding="utf8"))
    rows, failures, sources = [], {}, Counter()
    catalog = ROOT / "simulation/catalog192.py"
    require(sha256(catalog.read_bytes()).hexdigest() == run["hashes"][catalog.name],
            "catalog changed since experiment")
    for idx in IDS:
        path = FOLDER / f"interventions_{idx}.json"
        try:
            data = path.read_bytes()
            raw = json.loads(data)
            row = check_case(raw, idx, run)
            sources[raw["source_sha256"]] += 1
            row["sha256"] = sha256(data).hexdigest()
            rows.append(row)
        except (OSError, ValueError, KeyError, IndexError, TypeError, AssertionError) as exc:
            failures[idx] = str(exc)
    out = dict(revision=run["revision"], analysis_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
               intervention_sources=sources, expected=len(IDS), validated=len(rows),
               failures=failures, systems=rows, distinct_requests=sum(r["requests"] for r in rows),
               simulated_requests=sum(r["requests"]*len(r["arms"]) for r in rows),
               simulations=sum(len(r["arms"]) for r in rows),
               methods=dict(all="All settled requests per available contrast. Systems equally weighted for quantiles.",
                            boundary="All compared arms have <=10000 open requests at each 900s boundary.",
                            boundary_and_drain="Boundary filter plus <=900 s extra natural drain in each arm.",
                            strict="Each arm has <=100 at every boundary and mean latency <=2 s.",
                            limitations="Post-hoc subsets of 2 h runs. No claim of long-run stability or policy gains.",
                            sign="Positive effects raise delay. All percentages use each system's base. Strict > cutoffs.",
                            joint="AB-A-B+base. Reversal requires opposite signs and both magnitudes over cutoff.",
                            missing="Absent planned comparisons are not zero effects. Invalid records remain in failures."))
    out["comparisons"] = {k: summarize(rows, k) for k in CLASSES}
    out["worst_by_arm"] = {}
    for label in sorted({k for r in rows for k in r["arms"]}):
        available = [r for r in rows if label in r["arms"]]
        out["worst_by_arm"][label] = {
            field: max((dict(index=r["index"], value=r["arms"][label][field]) for r in available),
                       key=lambda q: q["value"]) for field in ("ms", "backlog", "extra_s")}
    target = FOLDER / "paired_analysis.json"
    target.write_text(json.dumps(out, allow_nan=False, indent=2), encoding="utf8")
    print(target, out["validated"], "validated", failures)
    for name, report in out["comparisons"].items():
        print(name, report["available"], "missing", report["not_selected"])
        for subset in FILTERS:
            stats = report[subset]
            if not stats["n"]:
                continue
            if name == "joint":
                stats = stats["interaction"]
            print(subset, {k: stats[k] for k in ("n", "pooled_delta_ms", "absolute_ms",
                                                 "exceeds", "minimum", "maximum")})
    if failures or len(sources) != 1:
        raise ArithmeticError("Incomplete or mixed evidence. See paired_analysis.json")


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ['--swaps']:
        FOLDER=ROOT/"runs/results/REBUILD192/paired_b"
        IDS=range(300,348)
    elif sys.argv[1:]:
        raise ValueError('expected --swaps or no arguments')
    main()
