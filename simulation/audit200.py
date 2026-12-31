"""Read-only REBUILD200 panel audit. Run from the project root.

python -B -m simulation.audit200 --label LABEL --seeds N1 N2 --arms A B

Print JSON to stdout. A nonzero exit means incomplete or invalid evidence.
Drained unstable systems are legitimate observations and remain in the panel.
"""
from __future__ import annotations

import argparse
from itertools import combinations
import json
from pathlib import Path
import re
from zipfile import BadZipFile

import numpy as np


ROOT = Path("runs/results/REBUILD200")
STAGES = np.array([2, 3, 3, 3, 3, 2, 3, 3])
VERSION = ("sha", "dll", "seconds", "cold", "profile")
COMPONENTS = {"delay": 2, "upload": 3, "cpu": 4, "wire": 5, "wait": 6,
              "solo_cpu": 7, "solo_wire": 11, "ingress": 19, "middle": 20,
              "result": 21, "floor": 23}
TIMERS = ("wall_s", "elapsed_D_s", "elapsed_events_s")
TOL = 1e-7


def require(ok, message):
    if not ok:
        raise ValueError(message)


def _read(path):
    return json.loads(path.read_text(encoding="utf8"))


def read_cell(directory, seed, arm, *, stages=STAGES):
    """Recompute one cell from cumulative snapshots, using the final totals once."""
    name = directory / f"{seed}_{arm}"
    if name.with_suffix(".failure").exists():
        failed = _read(name.with_suffix(".failure"))
        raise ValueError(f"failure at {failed.get('stopped_at', failed.get('progress'))} s: "
                         f"{failed.get('error', 'see .failure')}")
    j = _read(name.with_suffix(".json"))
    require(j["seed"] == seed and j["arm"] == arm, "cell identity")
    n, seconds = j["n"], j["seconds"]
    require(seconds == j["progress"] and seconds > 0 and n > 0, "horizon")
    with np.load(name.with_suffix(".npz"), allow_pickle=False) as archive:
        d = {key: archive[key] for key in (
            "x", "target", "stats", "meta", "hist", "seen", "backlog",
            "offered", "served", "traffic", "sent", "visits")}
    require(all(np.isfinite(x).all() for x in d.values()), "non-finite evidence")
    m = (seconds + 14399) // 14400
    a, meta, seen, x = d["stats"], d["meta"], d["seen"], d["x"]
    links = d["traffic"].shape[-1]
    require(a.shape == (m, len(stages), 24) and meta.ndim == 2 and
            meta.shape[0] == m and meta.shape[1] >= 19 and
            seen.shape == (m, n, len(stages)) and links > 2*n and
            d["hist"].shape == (4096,) and
            x.shape == d["visits"].shape == (m, int(stages.sum()), n) and
            all(d[k].shape == (m, n) for k in ("backlog", "offered", "served")) and
            all(d[k].shape == (m, links) for k in ("traffic", "sent")), "array shapes")
    require(np.array_equal(x, d["target"]) and ((x == 0) | (x == 1)).all() and
            x.any(axis=2).all(), "target/coverage")
    require((seen >= 0).all() and (np.diff(seen, axis=0) >= 0).all() and
            (seen == np.floor(seen)).all() and (a >= 0).all(), "invalid cumulative counts")
    require(np.array_equal(seen.sum(axis=1), a[:, :, 0]) and
            np.array_equal((a[:, :, 0] - a[:, :, 1]).sum(axis=1), meta[:, 1]),
            "source counts or open requests")
    last, z = meta[-1], a[-1]
    sums = z.sum(axis=0)
    count = int(sums[0])
    require(count > 0 and count == j["arrivals"] == j["done"] == j["all_requests"] ==
            sums[1] == d["hist"].sum(), "request count")
    require(last[1] == last[5] == last[17] == j["open"] == 0 and
            last[15] == last[16] == x[-1].sum() and not d["backlog"][-1].any() and
            last[4] >= seconds and last[4] >= last[18], "incomplete drainage")
    require(np.array_equal(z[:, 0], z[:, 1]) and
            np.array_equal(z[:, 14], z[:, 0]*stages) and
            np.array_equal(d["visits"][-1].sum(axis=1), np.repeat(z[:, 0], stages)),
            "per-business request or stage conservation")
    require(0 <= sums[12] <= sums[10]*(1+TOL) and sums[10] > 0 and sums[2] > 0,
            "intermediate bytes or delay")
    errors = {}

    def check(key, actual, reference):
        value = np.abs(np.asarray(actual)-reference).sum() / max(1., np.abs(reference).sum())
        require(value <= TOL, f"{key} relative error {value}")
        errors[key] = float(value)

    check("cost", z[:, 2], z[:, 3:7].sum(axis=1))
    check("wire_components", z[:, 5], z[:, 19:22].sum(axis=1))
    check("area", sums[2], last[0])
    check("core_s", d["served"][-1], d["offered"][-1])
    check("link_mib", d["sent"][-1], d["traffic"][-1])
    # A download enters through the separate warehouse and a receiving NIC.
    # It does not traverse any application host's outbound NIC.
    sent = d["sent"][-1]
    check("outbound_mib", sent[:n].sum(), sums[9])
    check("install_mib", sent[-1], 1024*last[12])
    check("inbound_mib", sent[n:2*n].sum(), sums[9]+sent[-1])
    check("reported_delay", j["delay_ms"], 1000*sums[2]/count)
    check("reported_gap", j["gap"], last[9])
    require(all(0 <= e <= TOL for e in j["checks"].values()), "engine checks")
    require(all(np.isfinite(j[t]) and j[t] >= 0 for t in TIMERS), "timing")
    drain = max(0., float(last[18])-seconds)
    stable = bool(drain <= 900 and last[3] <= 10000)
    require(stable == j["stable"], "stability flag")
    gap = float(meta[:, 9].max())
    passes = bool(0 <= gap <= TOL and (meta[:, 10] == 0).all())
    require(passes == j["meta"]["numeric_pass"], "solver flag")
    cell = dict(seed=seed, arm=arm, requests=count, completed=int(sums[1]),
                seconds={k: float(sums[i]) for k, i in COMPONENTS.items()},
                intermediate_mib=float(sums[10]), remote_mib=float(sums[12]),
                stable=stable, drained=True, peak_open=int(last[2]),
                max_boundary=int(last[3]), request_drain_s=drain,
                total_drain_s=float(last[4])-seconds, initial_install_s=float(last[14]),
                longest_s=float(z[:, 15].max()), ge128=int(sums[18]),
                kkt_pass=passes, max_gap=gap, gap_exceeds=int(last[10]),
                max_balance_error=max(errors.values()), **{t: j[t] for t in TIMERS})
    # Only arrival-time quantities and the roll-forward hash are compared
    # exactly at every snapshot. Completions are ordered by the serving policy.
    trace = (meta[:, 6:8], seen, a[:, :, [0, 3, 22, 23]])
    return cell, trace, {k: j[k] for k in VERSION}


def pool(rows):
    """All ratios use pooled numerators and denominators, including failures."""
    total = lambda key: sum(r[key] for r in rows)
    peak = lambda key: max(r[key] for r in rows)
    n = total("requests")
    ms = {k+"_ms": 1000*sum(r["seconds"][k] for r in rows)/n for k in COMPONENTS}
    return dict(systems=len(rows), requests=n, completed=total("completed"), **ms,
                wire_share=ms["wire_ms"]/ms["delay_ms"],
                intermediate_mib=total("intermediate_mib"), remote_mib=total("remote_mib"),
                remote_mib_share=total("remote_mib")/total("intermediate_mib"),
                unstable_seeds=[r["seed"] for r in rows if not r["stable"]],
                stable=all(r["stable"] for r in rows), drained=all(r["drained"] for r in rows),
                kkt_pass=all(r["kkt_pass"] for r in rows), max_gap=peak("max_gap"),
                gap_exceeds=total("gap_exceeds"), max_balance_error=peak("max_balance_error"),
                peak_open=peak("peak_open"), max_boundary=peak("max_boundary"),
                max_request_drain_s=peak("request_drain_s"), max_total_drain_s=peak("total_drain_s"),
                max_initial_install_s=peak("initial_install_s"), longest_s=peak("longest_s"),
                ge128=total("ge128"), **{k: total(k) for k in TIMERS})


def paired(base, test, draws):
    """Paired system bootstrap. Within each draw re-pool requests, not means."""
    require([r["seed"] for r in base] == [r["seed"] for r in test], "pair order")
    counts = np.array([r["requests"] for r in base])
    require(np.array_equal(counts, [r["requests"] for r in test]), "pair denominators")
    a, b = (np.array([[r["seconds"][k] for k in COMPONENTS] +
                     [r["remote_mib"], r["intermediate_mib"]] for r in rows])
            for rows in (base, test))

    def contrasts(weights):
        u, v = weights @ a, weights @ b
        n = weights @ counts
        keys = tuple(COMPONENTS)
        c, w = keys.index("delay"), keys.index("wire")
        result = {k+"_ms": 1000*(v[:, i]-u[:, i])/n for i, k in enumerate(keys)}
        result["wire_share"] = v[:, w]/v[:, c] - u[:, w]/u[:, c]
        result["remote_mib_share"] = v[:, -2]/v[:, -1] - u[:, -2]/u[:, -1]
        result["delay_saved_fraction"] = 1 - v[:, c]/u[:, c]
        return result

    per = contrasts(np.eye(len(base)))
    pooled = contrasts(np.ones((1, len(base))))
    ci = None
    if len(base) >= 2:
        ci = {k: np.quantile(values, [.025, .975]).tolist()
              for k, values in contrasts(draws).items()}
    return dict(reference=base[0]["arm"], candidate=test[0]["arm"],
                pooled={k: float(v[0]) for k, v in pooled.items()},
                ci95=ci, faster=int((per["delay_ms"] < 0).sum()),
                by_seed={str(r["seed"]): {k: float(v[i]) for k, v in per.items()}
                         for i, r in enumerate(base)})


def audit(label, seeds, arms, repeats=20000, rng_seed=200):
    """Audit an explicit rectangular panel. Missing cells never get imputed."""
    require(all(re.fullmatch(r"[A-Za-z0-9_-]+", s) for s in [label, *arms]), "unsafe name")
    require(seeds and arms and len(set(seeds)) == len(seeds) and
            len(set(arms)) == len(arms) and repeats > 0, "empty/duplicate panel or repeats")
    directory = ROOT / label
    rows = {arm: [] for arm in arms}
    systems, issues, versions = {}, {}, []
    for seed in seeds:
        cells, ref = {}, None
        same = True
        for arm in arms:
            try:
                cell, trace, version = read_cell(directory, seed, arm)
                if version not in versions:
                    versions.append(version)
                if ref is None:
                    ref = trace
                elif not all(np.array_equal(u, v) for u, v in zip(ref, trace)):
                    same = False
                    issues[f"{seed}_{arm}"] = "external stream differs"
                rows[arm].append(cell)
                cells[arm] = pool([cell])
            except (ValueError, KeyError, OSError, EOFError, IndexError, TypeError, BadZipFile) as exc:
                issues[f"{seed}_{arm}"] = str(exc)
        systems[str(seed)] = dict(cells=cells,
                                  same_external=same if len(cells) == len(arms) else None)
    if len(versions) > 1:
        issues["version"] = "mixed revisions, binaries, horizons, startup modes or profiles"
    complete = all(len(r) == len(seeds) for r in rows.values())
    groups = {k: pool(r) for k, r in rows.items()
              if len(r) == len(seeds) and len(versions) == 1}
    passed = complete and not issues and all(g["kkt_pass"] for g in groups.values())
    pairs = []
    if passed and len(arms) > 1:
        size = len(seeds)
        rng = np.random.Generator(np.random.PCG64(rng_seed))
        draws = rng.multinomial(size, np.full(size, 1./size), repeats)
        pairs = [paired(rows[i], rows[j], draws) for i, j in combinations(arms, 2)]
    return dict(label=label, seeds=seeds, arms=arms, versions=versions,
                complete=complete, evidence_valid=passed, issues=issues,
                same_external=all(s["same_external"] for s in systems.values()) if complete else None,
                groups=groups, pairs=pairs, systems=systems,
                bootstrap=dict(unit="paired system", repeats=repeats, pcg64_seed=rng_seed,
                               interval="percentile 95%, unavailable with one system"),
                notes=["Pair signs are candidate minus reference except delay_saved_fraction = 1 - candidate/reference.",
                       "Shares are fractions. The remote denominator is all logical intermediate MiB.",
                       "Time counters are summed per-run seconds, not elapsed panel duration.",
                       "Numerical gate uses the engine's wire dual gaps and successful CPU KKT checks.",
                       "Stable means at most 10000 open at each 15 min boundary and request drain <= 900 s."])


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--label", required=True)
    cli.add_argument("--seeds", nargs="+", type=int, required=True)
    cli.add_argument("--arms", nargs="+", required=True)
    args = cli.parse_args(argv)
    report = audit(args.label, args.seeds, args.arms)
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if report["evidence_valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
