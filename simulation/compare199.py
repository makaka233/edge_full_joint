"""Read-only verification of physical ledgers, with one JSON comparison output.

Run from project root using python -B -m simulation.compare199 --label LABEL.
Never generates actions, calls a simulator, selects a checkpoint, or imputes
missing arms. Comparisons include failures of capacity that drained naturally.
"""
import argparse
from collections import Counter
from pathlib import Path
import json
import re

import numpy as np

from simulation.world199 import make


ROOT = Path("runs/results/REBUILD199")
SIMPLE = ("speed", "demand", "topo", "prefix", "split")
ARMS = SIMPLE + ("joint", "dynamic")
MAIN = tuple(range(1994101, 1994109))
STAT = ("arrivals done time upload cpu wire wait solo_cpu work wire_mib "
        "logical_mib solo_wire remote_mib remote_count stages longest ge1 "
        "ge10 ge128 ingress middle result uplink_mib floor").split()
META = ("area open peak boundary time pending hash_hi hash_lo net_solves "
        "max_gap gap_exceeds installs gib deployments initial_s requested "
        "ready loading").split()
PARTS = ("upload", "cpu", "wire", "wait", "solo_cpu", "solo_wire",
         "ingress", "middle", "result", "floor")


def require(ok, what):
    if not ok:
        raise ValueError(what)


def close(x, y, what, tol=1e-7):
    """Relative L1 for accumulated physical quantities, not for counts."""
    error = np.abs(np.asarray(x) - y).sum() / max(1., np.abs(x).sum())
    require(error <= tol, f"{what} relative error {error}")
    return float(error)


def exact(x, y, what):
    require(np.array_equal(x, y), what)


def audit(base, w, seed, arm, source):
    j = json.loads(base.with_suffix(".json").read_text(encoding="utf8"))
    seconds = j["seconds"]
    k, n = (seconds+14399)//14400, len(w["ram"])
    require((j["seed"], j["arm"], j["n"]) == (seed, arm, n), "file identity")
    require(seconds > 0 and j["progress"] == seconds, "incomplete duration")
    with np.load(base.with_suffix(".npz"), allow_pickle=False) as data:
        a = {name: data[name] for name in data.files}
    require(all(np.isfinite(v).all() for v in a.values()), "nonfinite NPZ")
    m, s, x, hist = a["meta"], a["stats"], a["x"], a["hist"]
    require(x.shape == (k, 22, n) and s.shape == (k, 8, 24)
            and m.shape == (k, 32) and hist.shape == (4096,), "dimensions")
    require(a["seen"].shape == (k, n, 8), "seen dimensions")
    require(np.all((x == 0) | (x == 1)) and x.any(2).all(), "binary coverage")
    exact(x, a["target"], "deployment replay")
    use = {}
    for req, cap in (("r", "ram"), ("s", "ssd")):
        occ = w[req] @ x
        require((occ <= w[cap]+1e-9).all(), cap+" capacity")
        use[cap] = float(occ.sum()/(k*w[cap].sum()))
        use[cap+"_peak"] = float((occ/w[cap]).max())
    exact(m[:, 15], x.sum((1, 2)), "requested replicas")
    flips = np.count_nonzero(x[1:] != x[:-1], axis=(1, 2))
    exact(m[:, 13], np.cumsum(np.r_[1, flips > 0]), "deployment counter")
    require(arm == "dynamic" or not flips.any(), "static arm changed")
    exact(s[:, :, 0], a["seen"].sum(1), "per-service starts")
    exact(m[:, 1], (s[:, :, 0]-s[:, :, 1]).sum(1), "boundary stock")
    require((s[:, :, 0] >= s[:, :, 1]).all() and
            (np.diff(a["seen"], axis=0) >= 0).all(), "negative arrivals/stock")
    exact(m[:-1, 4], np.arange(1, k)*14400., "clock")
    ms = dict(zip(META, m[-1, :len(META)].tolist()))
    last = s[-1]
    A = last.sum(0)
    count = int(A[0])
    require(count and count == j["arrivals"] == j["done"] == j["all_requests"],
            "completed requests")
    require(ms["open"] == ms["pending"] == ms["loading"] == 0 and
            ms["ready"] == ms["requested"], "not drained")
    drain = max(0., m[-1,18]-seconds)
    require(ms["time"]>=seconds and drain == j["meta"]["drain_s"], "drain time")
    # Keep the completed physical measurements visible on a solver miss.
    # Eligibility is a separate hard gate; never silently replace this row.
    require((ms["gap_exceeds"]==0) == (ms["max_gap"]<=1e-7), "KKT counter")
    require(j['meta']['numeric_pass']==(ms['gap_exceeds']==0), "KKT pass flag")
    stock = np.abs(a["offered"] - a["served"] - a["backlog"])
    stock_rel = np.max(stock / np.maximum(1., a["offered"]))
    require(stock_rel <= 1e-7, "CPU conservation at a host and checkpoint")
    if "cpu_round_sum" in j["meta"]:
        require((m[:,21:25] >= 0).all() and (np.diff(m[:,21:25], axis=0)>=0).all(),
                "completion rounding unaccounted")
        require(m[-1,22] < 2e-7 and m[-1,24] < 2e-5, "large event residue")
        for column, i in enumerate(("cpu_round_sum", "cpu_round_max", "wire_round_sum", "wire_round_max")):
            require(j["meta"][i] == m[-1,21+column], "rounding trace")
    require(k == len(x), "deployment interval count")
    stable = bool(ms["boundary"] <= 10000 and drain <= 900)
    require(stable == j["stable"], "stability flag")
    require((hist >= 0).all() and (hist == np.floor(hist)).all(), "histogram bins")
    exact(hist.sum(), count, "histogram size")
    exact(last[:, 0], last[:, 1], "completed by business")
    exact(last[:, 1]*np.diff(w["offset"]), last[:, 14], "stage counts")
    exact(np.repeat(last[:, 1], np.diff(w["offset"])),
          a["visits"][-1].sum(1), "stage row coverage")
    exact([j["meta"][key] for key in META], m[-1, :len(META)], "JSON meta")
    exact([[b[key] for key in STAT] for b in j["businesses"]], last, "JSON stats")
    exact([j["ms"][key] for key in PARTS],
          [A[STAT.index(key)]*1000./count for key in PARTS], "JSON delay components")
    require((last[:, 23] <= last[:, 2]+1e-6).all(), "physical floor exceeds cost")
    checks = {
        "stock_max_relative_to_work":float(stock_rel),
        "stock_max_abs_core_s":float(stock.max()),
        "cpu_completion_residue_core_s":float(m[-1,21]),
        "wire_completion_residue_mib":float(m[-1,23]),
        "decomposition": close(last[:, 2], last[:, 3:7].sum(1), "time"),
        "wire": close(last[:, 5], last[:, 19:22].sum(1), "path"),
        "integral": close(A[2], ms["area"], "area"),
        "work": close(A[8], a["offered"][-1].sum(), "assigned work"),
        "cpu": close(a["offered"][-1], a["served"][-1], "CPU ledger"),
        "wire_capacity": close(a["traffic"][-1], a["sent"][-1], "transfer ledger"),
        "mib": close(A[9]+1024*ms["gib"], a["sent"][-1, n:2*n].sum(), "received"),
        "outbound":close(A[9],a['sent'][-1,:n].sum(),"outbound"),
        "initial": close((w["s"] @ x[0]).sum()*1024, a["traffic"][0, -1],
                         "initial installation"),
        "source_disk": close(1024*ms["gib"], a["sent"][-1, -1], "installed"),
        "delay": close(A[2]*1000/count, j["delay_ms"], "reported mean", 1e-12),
    }
    for key in ("arrivals", "done", "stages", "remote_count", "ge1", "ge10", "ge128"):
        q = last[:, STAT.index(key)]
        require((q == np.floor(q)).all() and (q >= 0).all(), "counts "+key)
    # Arrivals, wireless upload times, payloads and optimistic CPU floor are
    # known upon arrival. They must agree exactly at every 4-hour boundary.
    # The order in which logical bytes are generated may change with X.
    external = {"hash": m[:, 6:8], "seen": a["seen"],
                "starts": s[:, :, [0, 3, 22, 23]], "counts": last[:, [1, 14]]}
    for key, v in external.items():
        exact(source.setdefault(key, v), v, f"paired {key}")
    checks["logical"] = close(source.setdefault("logical", last[:, 10]),
                              last[:, 10], "paired logical sizes")
    if arm in ("joint", "dynamic"):
        exact(source.setdefault("first", x[0]), x[0], "initial joint vs dynamic")
    init = float((w["s"] @ x[0]).sum())
    return dict(seed=seed, arm=arm, sha=j["sha"], dll=j["dll"], seconds=seconds,
                profile=j.get('profile','base'),wire_fraction=A[5]/A[2],
                cold=j["cold"], count=count, delay_ms=j["delay_ms"], stable=stable,
                peak=int(ms["peak"]), boundary=int(ms["boundary"]), drain_s=drain,
                initial_s=ms["initial_s"], initial_gib=init,
                later_gib=ms["gib"]-init, changes=int(ms["deployments"])-1,
                flips=int(flips.sum()), installs=int(ms["installs"]), steps=k,
                replicas=int(x.sum()), per_stage=x.sum((0, 2)), use=use,
                gap=ms["max_gap"], exceeds=int(ms["gap_exceeds"]),
                solves=int(ms["net_solves"]), events_s=j["elapsed_events_s"],
                D_s=j["elapsed_D_s"], wall_s=j["wall_s"], area_s=ms["area"],
                digest=[int(ms["hash_hi"]), int(ms["hash_lo"])],
                stats=last.copy(), hist=hist, checks=checks)


def quantile_ms(hist, p):
    # Bins have 128 linear subintervals per octave. The ends are clamped.
    i = int(np.searchsorted(hist.cumsum(), p*hist.sum()))
    unit = 1000 * 2.**(i//128-12)
    return [unit*(1+i%128/128) if i else 0.,
            unit*(1+(i%128+1)/128) if i < len(hist)-1 else None]


def business(stats, total):
    v = dict(zip(STAT, stats.tolist()))
    n = v["arrivals"]
    fractions = {}
    for key in ("arrivals", "time", "work", "logical_mib", "remote_mib", "wire_mib"):
        d = total[STAT.index(key)]
        fractions[key] = v[key] / float(d) if d else None
    return dict(n=int(n), mean_ms=v["time"]*1000/n if n else None,
                contribution_ms=v["time"]*1000/float(total[0]),
                work_core_s=v["work"], logical_middle_mib=v["logical_mib"],
                remote_middle_mib=v["remote_mib"], all_wire_mib=v["wire_mib"],
                fractions=fractions, component_ms={k: 1000*v[k]/n for k in PARTS} if n else {})


def aggregate(rows):
    if not rows:
        return None
    st = np.sum([r["stats"] for r in rows], axis=0)
    hist = np.sum([r["hist"] for r in rows], axis=0)
    A = st.sum(0)
    n = int(A[0])
    def adds(k):
        return sum(r[k] for r in rows)
    comp = {k: float(A[STAT.index(k)])*1000/n for k in PARTS}
    comp["cpu_minus_peak"] = comp["cpu"]-comp["solo_cpu"]
    comp["wire_minus_at_start"] = comp["wire"]-comp["solo_wire"]
    return dict(
        systems=[r["seed"] for r in rows], requests=n,
        unstable=[r["seed"] for r in rows if not r["stable"]],
        area_s=adds("area_s"), delay_ms=float(A[2])*1000/n, components_ms=comp,
        wire_fraction=float(A[5]/A[2]), middle_fraction=float(A[20]/A[2]),
        satisfies_both=bool(.15 <= A[5]/A[2] <= .4 and .2 <= A[2]/n <= .4),
        max_possible_fraction=1-float(A[23]/A[2]),
        percentiles_ms={k: quantile_ms(hist, p) for k, p in
                        [("p95", .95), ("p99", .99), ("p99.9", .999)]},
        longest_s=float(st[:, 15].max()), ge1=int(A[16]), ge10=int(A[17]), ge128=int(A[18]),
        peak=max(r["peak"] for r in rows), boundary=max(r["boundary"] for r in rows),
        drain_max_s=max(r["drain_s"] for r in rows),
        work_core_s=float(A[8]), logical_middle_mib=float(A[10]),
        wire_mib=float(A[9]), remote_middle_mib=float(A[12]),
        remote_byte_fraction=float(A[12]/A[10]) if A[10] else None,
        remote_transfer_fraction=float(A[13]/(A[14]-n)),
        stages=int(A[14]), setup_s_mean=adds("initial_s")/len(rows),
        initial_gib=adds("initial_gib"), later_gib=adds("later_gib"),
        steps=adds("steps"), changes=adds("changes"), flips=adds("flips"),
        installs=adds("installs"), mean_replicas=adds("replicas")/adds("steps"),
        mean_per_stage=(adds("per_stage")/adds("steps")).tolist(),
        occupancy={k: (max(r["use"][k] for r in rows) if k.endswith("peak")
                       else sum(r["use"][k] for r in rows)/len(rows))
                   for k in rows[0]["use"]},
        arm_wall_s=adds("wall_s"), events_s=adds("events_s"), D_s=adds("D_s"),
        network_solves=adds("solves"), exceeds=adds("exceeds"),
        gap_max=max(r["gap"] for r in rows),
        businesses={chr(65+i): business(b, A) for i, b in enumerate(st)})


def pair(items):
    """Items are (benchmark, candidate) on one immutable external stream."""
    if not items:
        return None
    def numbers(pairs):
        n = sum(b["count"] for b, _ in pairs)
        bcost = sum(b["stats"][:, 2].sum() for b, _ in pairs)
        jcost = sum(j["stats"][:, 2].sum() for _, j in pairs)
        lower = sum(b["stats"][:, 23].sum() for b, _ in pairs)
        return dict(n=n, base_ms=bcost*1000/n, candidate_ms=jcost*1000/n,
                    saving_ms=(bcost-jcost)*1000/n, fraction=1-jcost/bcost,
                    lower_ms=lower*1000/n, max_possible_fraction=1-lower/bcost)
    each = {b["seed"]: dict(base=b["arm"], base_stable=b["stable"],
                            candidate_stable=j["stable"], **numbers([(b, j)]))
            for b, j in items}
    omit = {b["seed"]: numbers(items[:i]+items[i+1:])
            for i, (b, _) in enumerate(items) if len(items) > 1}
    summary = numbers(items)
    summary.update(by_system=each, wins=sum(int(d["saving_ms"] > 0) for d in each.values()),
                   leave_one_out=omit, leave_one_out_fraction_range=(
                       [min(d["fraction"] for d in omit.values()),
                        max(d["fraction"] for d in omit.values())] if omit else None))
    return summary


def compare(records):
    rows = list(records.values())
    common = [group for group in rows if all(r["stable"] for r in group.values())]
    def best(group, stable_only=False):
        pool = [group[a] for a in SIMPLE if not stable_only or group[a]["stable"]]
        return min(pool, key=lambda r: r["delay_ms"]) if pool else None
    def table(groups):
        return {arm: aggregate([g[arm] for g in groups]) for arm in ARMS}
    contrasts = {}
    for cand in ("joint", "dynamic"):
        stable = [(best(g, True), g[cand]) for g in rows if g[cand]["stable"] and best(g, True)]
        contrasts[cand] = dict(
            vs_oracle_all=pair([(best(g), g[cand]) for g in rows]),
            vs_oracle_stable_pair=pair(stable),
            vs_oracle_all_seven_stable=pair([(best(g), g[cand]) for g in common]),
            vs_fixed_all={name: pair([(g[name], g[cand]) for g in rows])
                          for name in SIMPLE})
    contrasts["dynamic_vs_joint"] = pair([(g["joint"], g["dynamic"]) for g in rows])
    return dict(all_arms=table(rows), stable_all_seven=table(common),
                stable_all_seven_seeds=[g["speed"]["seed"] for g in common],
                oracle_all=aggregate([best(g) for g in rows]),
                oracle_choice_counts=dict(Counter(best(g)["arm"] for g in rows)),
                contrasts=contrasts)


def report(path, seeds=None):
    require(path.is_dir(), "missing result directory")
    existing = {}
    for p in sorted(path.iterdir()):
        m = re.fullmatch(r"(\d+)_(\w+)\.(npz|json|progress|failure)", p.name)
        if m and m[2] in ARMS:
            existing.setdefault((int(m[1]), m[2]), set()).add(m[3])
    found = sorted({k[0] for k in existing})
    if seeds is None:
        seeds = list(MAIN) if set(MAIN) & set(found) else found
    require(seeds and len(set(seeds)) == len(seeds), "empty or duplicate seed selection")
    require(set(found).issubset(seeds), "some observed seeds omitted; supply all via --seeds")
    records, details, missing, errors = {}, {}, {}, {}
    versions = set()
    for seed in seeds:
        group, source = {}, {}
        w = None
        for arm in ARMS:
            files = existing.get((seed, arm), set())
            base = path/f"{seed}_{arm}"
            if "failure" in files:
                errors[base.name] = "failure record present"
            if not {"npz", "json"} <= files:
                missing[base.name] = sorted(files)
                continue
            try:
                if w is None:
                    tag = json.loads(base.with_suffix('.json').read_text()).get('profile','base')
                    if tag=='delivery':
                        from simulation.products199 import make as create
                    elif tag=='base':
                        create=make
                    else:
                        raise ValueError("unknown profile")
                    w = create(seed, 1)  # static resources only
                r = audit(base, w, seed, arm, source)
                require(r['profile']==tag,'mixed transaction definitions')
                group[arm] = r
                versions.add((r["sha"], r["dll"], r["seconds"], r["cold"]))
                details[base.name] = {k: v for k, v in r.items()
                                      if k not in ("stats", "hist", "per_stage")}
            except (ValueError, KeyError, OSError, TypeError, IndexError) as exc:
                errors[base.name] = repr(exc)
        if len(group) == len(ARMS):
            records[seed] = group
    if len(versions) > 1:
        errors["version"] = "mixed source SHA, DLL hash, duration or cold mode"
    if len(set(v["profile"] for v in details.values()))>1:
        errors["profile"] = "mixed transaction definitions"
    misses = {name:v["gap"] for name,v in details.items() if v["exceeds"] or v["gap"]>1e-7}
    result = dict(
        numeric_failures=misses, engineering_pass=not errors and not missing and not misses,
        seeds=seeds, versions=sorted(versions), complete_systems=list(records),
        complete=not errors and not missing, pending_files_present=missing, invalid=errors,
        scope="all requested systems" if not missing and not errors else "incomplete panel",
        ledger=details, notes=[
            "Only complete seven-arm systems enter paired and pooled tables. Unstable drained runs remain.",
            "Oracle is the ex-post fastest among speed, demand, topo, prefix, split for each system.",
            "Stable-pair contrasts use fastest stable simple arm and require stable candidate.",
            "15min endpoint maximum <=10000 and drain <=900s define stable for diagnosis.",
            "Only periods after opening enter request cost. Initial commissioning time is reported separately.",
            "Percentiles are pooled histogram intervals. Area, time, drain and longest are seconds.",
            "CPU minus peak includes processor caps; wire minus at-start includes capacity variation.",
            "1-L/B uses ideal CPU at peak speed plus exogenous upload. It is a ceiling, not an achievable gain.",
            "Network gap violations are separately counted. Nonzero exceeds require engineering review."])
    if not errors:
        result.update(compare(records))
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--label", required=True)
    cli.add_argument("--seeds", type=int, nargs="+")
    args = cli.parse_args()
    if Path(args.label).name != args.label or args.label in ("", ".", ".."):
        cli.error("expected a single result directory label")
    root = ROOT/args.label
    result = report(root, args.seeds)
    target = root/"comparison.json"
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, allow_nan=False, indent=2), encoding="utf-8")
    tmp.replace(target)
    print(target, result["scope"], result["complete_systems"])
    if result["invalid"]:
        raise SystemExit(result["invalid"])
    for k, v in result["all_arms"].items():
        if v:
            print(k, v["requests"], round(v["delay_ms"], 4), "ms; unstable", v["unstable"])
    if result["numeric_failures"]:
        raise SystemExit("DESCRIPTIVE ONLY. KKT threshold violation: "+str(result["numeric_failures"]))


if __name__ == "__main__":
    main()
