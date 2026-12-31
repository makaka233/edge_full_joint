"""Audit a complete paired physical panel, without running policies or the engine.

python -B -m simulation.audit201 --label diversity --seeds 1 2 --arms packed shared
"""
from __future__ import annotations

import argparse
import hashlib
from itertools import combinations
import json
from pathlib import Path
import re
from zipfile import BadZipFile

import numpy as np

from simulation.account200 import _cost, _duration, _integral, _ratio
from simulation.audit200 import TOL, paired, pool, read_cell, require
from simulation.catalog201 import make


ROOT = Path("runs/results/REBUILD201")
CATALOGUE = ("names", "offset", "r", "s", "work", "p", "data", "inputs")
ERRORS = (ValueError, KeyError, OSError, EOFError, IndexError, TypeError, BadZipFile)


def _sum(rows):
    return {k: sum(r[k] for r in rows) for k in rows[0]}


def _native(value):
    if isinstance(value, dict):
        return {str(k): _native(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_native(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def _supply(w, seen):
    """Empty-host physical feasibility and request-weighted origin exposure."""
    first = w["offset"][:-1]
    r, s = (np.add.reduceat(w[k], first) for k in ("r", "s"))
    ram, ssd = w["ram"], w["ssd"]
    too_r, too_s = r[:, None] > ram + 1e-9, s[:, None] > ssd + 1e-9
    fits = ~(too_r | too_s)
    stage_ok = ((w["r"][:, None] <= ram + 1e-9) & (w["s"][:, None] <= ssd + 1e-9))
    separate = np.logical_and.reduceat(stage_ok, first, axis=0)
    split_only = separate & ~fits
    n = len(ram)
    require(seen.shape == (n, len(r)), "source/host shape")
    chains = {}
    for i, name in enumerate(w["names"]):
        chains[name] = dict(
            hosts=n, systems=1, chain_ram_gib=r[i], chain_ssd_gib=s[i],
            fits=fits[i].sum(), stages_fit_only=split_only[i].sum(),
            stage_too_large=(~separate[i]).sum(),
            ram_only=(too_r[i] & ~too_s[i]).sum(), ssd_only=(~too_r[i] & too_s[i]).sum(),
            both=(too_r[i] & too_s[i]).sum(), requests=int(seen[:, i].sum()),
            origin_chain_fit=int(seen[:, i] @ fits[i]),
            origin_stages_fit_only=int(seen[:, i] @ split_only[i]))
    # One independent relaxation per host. No coverage, routing or CPU constraint.
    masks = (np.arange(1 << len(r))[:, None] >> np.arange(len(r))) & 1
    feasible = (((masks @ r)[:, None] <= ram + 1e-9) &
                ((masks @ s)[:, None] <= ssd + 1e-9))
    ii, jj = np.triu_indices(len(r), 1)
    together = feasible[(1 << ii) | (1 << jj)]
    eligible = fits[ii] & fits[jj]
    counts = dict(hosts=n, chain_host_pairs=fits.size, chain_fits=fits.sum(),
                  stages_fit_only=split_only.sum(), catalogue_fits=feasible[-1].sum(),
                  all_chains_fit_separately=fits.all(0).sum(),
                  pairs_each_fit=eligible.sum(), pairs_exclude=(eligible & ~together).sum(),
                  ram_gib=ram.sum(), ssd_gib=ssd.sum())
    return dict(totals=counts, businesses=chains), (r, s, fits, masks, feasible)


def _placements(w, layout, x, visits, seconds):
    """Measure support lost by requiring one fixed whole-chain layout.

    V[b,j] counts stage dispatches, not distinct requests. The maximum number
    of dispatches that a host can retain is max_A sum(V[b,j] for b in A)
    over feasible chain subsets A. No delay penalty follows from this bound.
    """
    r, s, fits, masks, feasible = layout
    first = w["offset"][:-1]
    n = len(w["ram"])
    dt = _duration(seconds, 14400)
    v = np.add.reduceat(visits, first, axis=0)
    active = v > 0
    over_r = np.maximum(r @ active - w["ram"], 0.)
    over_s = np.maximum(s @ active - w["ssd"], 0.)
    overflow = (over_r > 1e-9) | (over_s > 1e-9)
    lost = v.sum(0) - np.where(feasible, masks @ v, 0).max(0)
    alone = (v * ~fits).sum(0)
    require((lost >= alone).all() and np.array_equal(overflow, lost > 0),
            "active whole-chain capacity accounting")
    fixed = bool((x == x[0]).all())
    require((visits[~x.any(0)] == 0).all(), "visits outside all targets")
    if fixed:
        full = np.minimum.reduceat(x[0], first, axis=0).astype(bool)
        require(lost.sum() <= v[~full].sum(), "whole-chain support bound")
    used = {}
    for k, size in (("ram", "r"), ("ssd", "s")):
        usage = w[size] @ x
        require((usage <= w[k] + 1e-9).all(), f"illegal {k} deployment")
        used[k+"_gib_s"] = dt @ usage.sum(1)
        used[k+"_supply_gib_s"] = seconds * w[k].sum()
    per_host = dict(active_chains=active.sum(0), ram_short_gib=over_r,
                    ssd_short_gib=over_s, visits=v.sum(0),
                    forced_visits=lost, chain_too_large_visits=alone,
                    coexistence_visits=lost-alone)
    totals = dict(**used, observation_s=seconds, hosts=n,
                  changing_systems=int(not fixed), visits=v.sum(),
                  replica_s=dt @ x.sum((1, 2)), active_chain_host_pairs=active.sum(),
                  overflow_hosts=overflow.sum(), overflow_host_visits=v[:, overflow].sum(),
                  forced_visits=lost.sum(), chain_too_large_visits=alone.sum(),
                  coexistence_visits=(lost-alone).sum())
    by_name = {}
    placed = np.add.reduceat(x, first, axis=1)
    for i, (name, k, end) in enumerate(zip(w["names"], first, w["offset"][1:])):
        by_name[name] = dict(
            systems=1, observation_s=seconds, visits=v[i].sum(),
            active_hosts=active[i].sum(), chain_too_large_visits=v[i, ~fits[i]].sum(),
            overflow_host_visits=v[i, overflow].sum(),
            replica_s=dt @ placed[:, i].sum(1),
            whole_host_s=dt @ (placed[:, i] == end-k).sum(1),
            stage_replica_s=dt @ x[:, k:end].sum(2),
            stage_visits=visits[k:end].sum(1),
            nominal_core_s=(visits[k:end]*w["work"][k:end]).sum())
    return totals, per_host, by_name


def _resources(w, x, core, sent, meta, seconds, cold):
    """Actual work divided by supply over the arrival horizon, including drained work."""
    cap, net = (_integral(w[key], seconds, 300) for key in ("cpu", "bw"))
    n = len(cap)
    pre = np.zeros(n) if cold else (w["s"] @ x[0])*1024
    live = sent - pre @ w["routes"][-1]
    require((live >= -TOL * np.maximum(sent, 1)).all(), "pre-opening transfers")
    live = np.maximum(live, 0.)
    installs = int(meta[11]) - (0 if cold else int(x[0].sum()))
    require(installs >= 0, "installation count")
    if installs == 0:
        require(live[-1] <= TOL*max(sent[-1], 1.), "warehouse volume")
        live[-1] = 0.
    totals = dict(preinstall_mib=pre.sum(), live_install_mib=live[-1], installs=installs)
    peaks = {}
    for key, amount, supply, unit, lo, hi in (
            ("cpu", core, cap, "core_s", 0, n),
            ("out", live, net, "mib", 0, n),
            ("in", live, net, "mib", n, 2*n),
            ("backbone", live, net, "mib", 2*n, len(net)-1)):
        ix = lo + int(np.argmax(amount[lo:hi]/supply[lo:hi]))
        totals[key+"_"+unit] = amount[lo:hi].sum()
        totals[key+"_supply_"+unit] = supply[lo:hi].sum()
        peaks[key] = dict(index=ix, load=amount[ix]/supply[ix])
    return totals, peaks, dict(core_s=core, available_core_s=cap, cpu_load=core/cap)

def _ledger(w, path, layout, version, arm):
    seconds = version["seconds"]
    with np.load(path, allow_pickle=False) as d:
        x, z, log = d["x"], d["stats"][-1], d["visits"]
        core, sent, meta = d["offered"][-1], d["sent"][-1], d["meta"][-1]
    require((log >= 0).all() and (log == np.floor(log)).all() and
            (np.diff(log, axis=0) >= 0).all(), "stage visit counters")
    require(np.isclose(core.sum(), z[:, 8].sum(), rtol=TOL, atol=0), "actual core work")
    require((z[:, 12] <= z[:, 10]*(1+TOL)).all(), "remote intermediate bytes")
    if arm == "packed":
        starts = w["offset"][:-1]
        require(np.array_equal(np.minimum.reduceat(x, starts, axis=1),
                               np.maximum.reduceat(x, starts, axis=1)),
                "packed arm contains partial chains")
    totals, hosts, visits = _placements(w, layout, x, log[-1].astype(np.int64), seconds)
    resources, peaks, cpu = _resources(w, x, core, sent, meta, seconds, version["cold"])
    return dict(totals={**totals, **resources}, peaks=peaks, hosts={**hosts, **cpu},
                visits=visits, stats=dict(zip(w["names"], z)))


def _aggregate(rows):
    t = _sum([r["totals"] for r in rows])
    names = sorted({name for r in rows for name in r["stats"]})
    stats = {name: sum(r["stats"][name] for r in rows if name in r["stats"]) for name in names}
    all_stats = sum(stats.values())
    require(t["visits"] == all_stats[14], "pooled visit count")
    by_name = {}
    for name, z in stats.items():
        b = _sum([r["visits"][name] for r in rows if name in r["visits"]])
        by_name[name] = dict(**b, **_cost(z, all_stats[0], all_stats[2]),
                             mean_replicas=b["replica_s"]/b["observation_s"],
                             visits_per_s=b["visits"]/b["observation_s"],
                             actual_work_share=z[8]/all_stats[8],
                             uplink_mib=z[22], stage_replica_mean=b["stage_replica_s"]/b["observation_s"])
    loads = {k+"_load": t[k+"_"+unit]/t[k+"_supply_"+unit] for k, unit in
             (("cpu", "core_s"), ("out", "mib"), ("in", "mib"), ("backbone", "mib"))}
    peak = {k+"_peak": max(r["peaks"][k]["load"] for r in rows) for k in rows[0]["peaks"]}
    for k in ("ram", "ssd"):
        loads[k+"_load"] = t[k+"_gib_s"]/t[k+"_supply_gib_s"]
    return dict(resources=dict(**t, **loads, **peak, mean_replicas=t["replica_s"]/t["observation_s"],
                               forced_visit_share=t["forced_visits"]/t["visits"],
                               overflow_host_visit_share=t["overflow_host_visits"]/t["visits"]),
                businesses=by_name)


def _leverage(reference, candidate):
    """Additive decomposition, positive when the candidate reduces cost."""
    by_name = {}
    for name, a in reference["businesses"].items():
        b = candidate["businesses"][name]
        require(a["requests"] == b["requests"], "business denominators differ")
        by_name[name] = dict(saved_core_s=a["core_s"]-b["core_s"],
                             saved_wire_mib=a["wire_mib"]-b["wire_mib"],
                             saved_remote_mib=a["remote_mib"]-b["remote_mib"],
                             saved_ms={k: v-b["contribution_ms"][k]
                                       for k, v in a["contribution_ms"].items()})
    savings = _sum([v["saved_ms"] for v in by_name.values()])
    require(np.isclose(savings["delay"], reference["delay_ms"]-candidate["delay_ms"],
                       rtol=TOL, atol=TOL), "business delay attribution")
    return dict(saved_ms=savings, businesses=by_name)


def _sensitivity(base, candidate):
    """Diagnostic subsets only. They never replace the paired full-panel contrast."""
    def contrast(ids):
        if not ids:
            return None
        area, test = (sum(arm[k]["seconds"]["delay"] for k in ids)
                      for arm in (base, candidate))
        n = sum(base[k]["requests"] for k in ids)
        return dict(systems=len(ids), requests=n, saved_ms=1000*(area-test)/n,
                    delay_saved_fraction=1-test/area)

    ix = range(len(base))
    stable = [k for k in ix if base[k]["stable"] and candidate[k]["stable"]]
    return dict(common_stable_seeds=[base[k]["seed"] for k in stable],
                common_stable_only=contrast(stable),
                omit_seed={str(base[k]["seed"]): contrast([i for i in ix if i != k]) for k in ix})


def _summary(rows):
    g = pool(rows)
    g["floor_headroom_ms"] = g["delay_ms"] - g["floor_ms"]
    g["delay_in_range"] = 200 <= g["delay_ms"] <= 400
    g["wire_in_range"] = .15 <= g["wire_share"] <= .4
    return g


def _world(directory, seed, arms, factory=make):
    for arm in arms:
        path = directory / f"{seed}_{arm}.json"
        if not path.is_file():
            continue
        j = json.loads(path.read_text(encoding="utf8"))
        w = factory(seed, days=(j["seconds"]+86399)//86400, profile=j["profile"])
        stages = np.diff(w["offset"])
        names = w["names"].tolist()
        require(8 <= len(names) <= 12 and len(set(names)) == len(names) == len(stages)
                and np.isin(stages, (2, 3)).all(), "catalogue identities or lengths")
        digest = hashlib.sha256(b"".join(w[k].tobytes() for k in CATALOGUE)).hexdigest()
        return w, dict(names=names, offset=w["offset"].tolist(), catalogue_sha=digest,
                       n=len(w["ram"]), profile=j["profile"], seconds=j["seconds"])
    raise ValueError("no completed cells")


def audit(label, seeds, arms, repeats=20000, rng_seed=201, *, root=ROOT, factory=make):
    """Keep every named system, including unstable outcomes. Never pool a partial grid."""
    seeds, arms = list(seeds), list(arms)
    require(all(re.fullmatch(r"[A-Za-z0-9_-]+", x) for x in [label, *arms]), "unsafe name")
    require(seeds and arms and len(set(seeds)) == len(seeds) and
            len(set(arms)) == len(arms) and repeats > 0, "duplicate or empty panel")
    directory = root / label
    systems, versions, issues = {}, [], {}
    cells, ledgers = ({a: [] for a in arms} for _ in range(2))
    for seed in seeds:
        record = systems[str(seed)] = dict(cells={}, same_external=None)
        try:
            w, spec = _world(directory, seed, arms, factory)
            record["catalogue"] = spec
        except ERRORS as exc:
            issues[str(seed)] = str(exc)
            continue
        ref, same = None, True
        for arm in arms:
            key = f"{seed}_{arm}"
            try:
                cell, trace, version = read_cell(directory, seed, arm, stages=np.diff(w["offset"]))
                if version not in versions:
                    versions.append(version)
                j = json.loads((directory/f"{key}.json").read_text(encoding="utf8"))
                require(all(j[k] == v for k, v in spec.items()), "catalogue, hardware or horizon")
                require([j["meta"]["hash_hi"], j["meta"]["hash_lo"]] == trace[0][-1].tolist(),
                        "reported stream hash")
                if ref is None:
                    ref = trace
                    record["stream_hash"] = trace[0][-1].tolist()
                    record["supply"], layout = _supply(w, trace[1][-1])
                elif not all(np.array_equal(a, b) for a, b in zip(ref, trace)):
                    same = False
                    issues[key] = "external stream mismatch"
                row = _ledger(w, directory/f"{key}.npz", layout, version, arm)
                g = _summary([cell])
                g.update(_aggregate([row]), peaks=row["peaks"], hosts=row["hosts"])
                record["cells"][arm] = g
                cells[arm].append(cell)
                ledgers[arm].append(row)
                if not cell["kkt_pass"]:
                    issues[key] = "continuous solver tolerance"
            except ERRORS as exc:
                issues[key] = str(exc)
        if len(record["cells"]) == len(arms):
            record["same_external"] = same
    if len(versions) > 1:
        issues["version"] = "mixed revisions, binaries, horizons, startup modes or profiles"
    complete = all(len(rows) == len(seeds) for rows in cells.values())
    passed = complete and not issues
    groups, pairs, supply = {}, [], {}
    if passed:
        reports = [s["supply"] for s in systems.values()]
        totals = _sum([r["totals"] for r in reports])
        names = sorted({name for r in reports for name in r["businesses"]})
        by_name = {}
        for name in names:
            b = _sum([r["businesses"][name] for r in reports if name in r["businesses"]])
            for key in ("ram", "ssd"):
                b["mean_chain_"+key+"_gib"] = b.pop("chain_"+key+"_gib")/b["systems"]
            by_name[name] = b
        supply = dict(**totals, businesses=by_name,
                      pair_conflict_share=_ratio(totals["pairs_exclude"], totals["pairs_each_fit"]))
        for arm in arms:
            g = groups[arm] = _summary(cells[arm])
            g.update(_aggregate(ledgers[arm]))
        size = len(seeds)
        rng = np.random.Generator(np.random.PCG64(rng_seed))
        draws = rng.multinomial(size, np.full(size, 1./size), repeats)
        for i, j in combinations(arms, 2):
            p = paired(cells[i], cells[j], draws)
            p["savings"] = _leverage(groups[i], groups[j])
            p["sensitivity"] = _sensitivity(cells[i], cells[j])
            pairs.append(p)
    report = dict(label=label, seeds=seeds, arms=arms, versions=versions, issues=issues,
                complete=complete, evidence_valid=passed,
                same_external=all(s["same_external"] for s in systems.values()) if complete else None,
                supply=supply, groups=groups, pairs=pairs, systems=systems,
                bootstrap=dict(unit="paired system", repeats=repeats, pcg64_seed=rng_seed,
                               interval="percentile 95%, unavailable with one system"),
                notes=[
                    "All arrivals, including unstable systems, count after natural drainage.",
                    "Paired differences are candidate minus reference. Savings reverse this sign.",
                    "Business contributions divide by panel requests. Within means divide by own arrivals.",
                    "Mean replicas and visit rates average only over systems containing that business.",
                    "Exposure and load use the arrival horizon, including subsequent drain work. Peaks are horizon ratios, not instantaneous utilisation.",
                    "Target occupancy excludes transient protections. In-run link loads exclude pre-opening transfers.",
                    "Hosts are indexed from zero. Network peak indices are global directed resource indices.",
                    "Overflow hosts cannot hold all chains visited there. Visits count stage dispatches.",
                    "Forced visits lower-bound reassignments under one static whole-chain layout, relaxing global coverage.",
                    "Coexistence adds to single-chain exclusion. Neither bound implies extra latency.",
                    "The floor grants minimum isolated CPU time plus upload and omits all wired cost.",
                    "Solo-time residuals include any capacity changes. Savings are descriptive, not causal."])
    return _native(report)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--label", required=True)
    cli.add_argument("--seeds", nargs="+", type=int, required=True)
    cli.add_argument("--arms", nargs="+", required=True)
    args = cli.parse_args(argv)
    report = audit(**vars(args))
    path = ROOT / f"{args.label}_audit.json"
    encoded = json.dumps(report, allow_nan=False, indent=2)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(encoded+"\n", encoding="utf8")
    tmp.replace(path)
    print(path, "valid" if report["evidence_valid"] else "INVALID", report["issues"])
    for arm, g in report["groups"].items():
        print(f"{arm} {g['requests']} requests {g['delay_ms']:.3f} ms "
              f"wire {g['wire_share']:.2%} stable {g['stable']} "
              f"forced visits >= {g['resources']['forced_visit_share']:.2%}")
    for p in report["pairs"]:
        print(f"{p['reference']} -> {p['candidate']} "
              f"saved {p['savings']['saved_ms']['delay']:.3f} ms "
              f"({p['pooled']['delay_saved_fraction']:.2%}), "
              f"faster {p['faster']}/{len(args.seeds)}")
    return 0 if report["evidence_valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
