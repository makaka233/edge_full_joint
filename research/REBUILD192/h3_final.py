"""Offline H3 matched development audits. No policy load, environment or evaluation.

python -B -m research.REBUILD192.h3_final --out h3_final_a
"""
import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"
import numpy as np
from simulation.catalog192 import BUS, M, draw, key
from .long_loss import BASE, ROOT, encode, read, sha
from .learning_curves import require

CHECKS = (512, 1000, 1536)
PANELS = ((0, 12, 12), (24, 12, 12), (36, 8, 336))
F = 8


def identity(arr):
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def metadata(first, size, steps, u):
    d = BASE/f"h3_dev_{first}_{u}"
    tag = f"h3_duration-{u}-base"
    run = read(d/"run.json")
    argv = run["argv"]
    weight = sha(BASE/"h3_duration"/f"w{u:05d}.pt")
    require(argv[1:3] == ["study192", "validate"] and
            all(argv[argv.index(k)+1] == str(v) for k,v in
                [("--run", d.name), ("--first", first), ("--systems", size), ("--steps", steps)])
            and tag.replace("-", ":") in argv and weight == read(d/"sources.json")[tag], "evaluation source")
    for name in ("catalog192.py", "world192.py", "edge192/flow.hpp", "edge192/processor.hpp",
                 "edge192/decision.cpp", "edge192/engine.cpp"):
        p = ROOT/"simulation"/name
        require(sha(p) == run["hashes"][p.name], f"changed physics: {name}")
    return dict(sha256_json={p.name: sha(p) for p in sorted(d.glob("*.json"))}, checkpoint=weight,
                revision=run["revision"], hashes=run["hashes"], dll=run["dll"], argv=argv,
                summary=read(d/"summary.json")["results"][tag])


def carry_bounds(f):
    """Upper bounds on remaining residence of all jobs present at step boundaries.

    Age at frame end is cumulative occupancy minus completed lifetime. When
    the sum of ages is below time since boundary, no boundary job can still
    remain. Each job that did remain has lifetime no larger than the maximum
    recorded in its completion frame, hence future time <= that maximum.
    The final boundary is after natural drain. The allowance uses the
    simulator's 1e-8 balance scale, not exact real-arithmetic certification.
    """
    age = f[:, 21]-f[:, 20]
    guard = 1.e-8*(1.+np.abs(f[:, 21])+np.abs(f[:, 20]))
    require(np.min(age+guard) >= 0, "negative age")
    out = np.zeros(len(f)//F+1)
    for j in range(F, len(f), F):
        q = f[j-1, 23]
        if q == 0:
            continue
        elapsed = f[j:, 19]-f[j-1, 19]
        cleared = (age[j:]+guard[j:] < elapsed) | (f[j:, 23] == 0)
        require(cleared.any(), "unsettled")
        end = j+int(cleared.argmax())
        out[j//F] = q*(f[j:end+1, 17].max()+1.e-7)
    return out


def load(first, s, steps, u):
    d = BASE/f"h3_dev_{first}_{u}"
    label = f"h3_duration-{u}-base"
    records = read(d/f"{s.index}.json")[label]
    require(len(records) == 1, "extra rollout")
    r = records[0]
    path = d/f"{s.index}_{label}_0.npz"
    with np.load(path, allow_pickle=False) as z:
        a = {k: z[k] for k in z.files}
    f, x, e, h = a["frames"], a["x"], a["exposure"], a["history"]
    n, end = s.n, s.n+s.edges
    require((r["steps"], r["arm"], r["seed"], r["split"], r["index"], r["nodes"]) ==
            (steps, 0, key("dev", s.index, "eval"), "dev", s.index, n)
            and x.shape == (steps, M, n) and f.shape == (steps*F, 24) and h.shape == (steps*F, 32, 8)
            and np.all(x.sum(2) > 0) and np.all(x <= 1)
            and all(np.isfinite(v).all() for v in a.values()), path)
    require(f[:, 0].sum() == f[:, 1].sum() == r["requests"] == a["hist"].sum()
            and f[-1, 23] == 0 and f[-1, 4] == r["drain"] and f[:, 4].max() == r["backlog"]
            and f[-1, 19] == r["elapsed_physical"] >= steps*7200.
            and a["count"].sum() == len(a["paths"]) == len(a["logp"]), path)
    eq = np.testing.assert_array_equal
    eq(f[:, 0], h.sum((1, 2)))
    eq(np.cumsum(f[:, 0]-f[:, 1]), f[:, 23])
    eq(f[:-1, 23], f[:-1, 4])
    eq(f[:, 18], np.arange(1, len(f)+1)*900.)
    eq(f[:-1, 19], f[:-1, 18])
    eq(x.sum((1, 2))+1, a["count"])
    eq(a["pairs"][:, :, 0].sum(1), h.sum((0, 1))[BUS])
    for cap in (s.ram, s.disk):
        require(np.all(cap[:M].astype(np.int64) @ x <= cap[M:]), "capacity")
    for k, stop in enumerate(np.cumsum(a["count"])):
        seq = a["paths"][stop-a["count"][k]:stop]
        require(seq[-1] == x[k].size and np.array_equal(np.sort(seq[:-1]), np.flatnonzero(x[k])), "matrix")
    def close(lhs, rhs):
        np.testing.assert_allclose(lhs, rhs, rtol=2.e-8, atol=1.e-6)
    close([e.sum(), f[:, 2].sum(), f[:, 3].sum(), *f[-1, 20:23]], r["total"])
    close(e.sum(1), f[:, 3].reshape(steps, F).sum(1))
    close(e[:, :-1].sum(0), a["resources"][:, 2])
    close(a["pairs"][:, :, 1].sum(0), e[:, :n].sum(0))
    old, new, supply = a["offered"].transpose(1, 0, 2)
    require(np.min(supply) > 0 and np.min(old) >= 0 and np.min(new) >= 0 and not old[0].any(), path)
    close(new.sum(0), a["resources"][:, 1])
    close(((old+new)/supply)[:, :end], a["measured"])
    used = (old[:-1]+new[:-1]-old[1:])/supply[:-1]
    require(used.min() >= -1.e-8 and used.max() <= 1.+1.e-8, "supply")
    components = np.column_stack([e[:, :n].sum(1), e[:, n:end].sum(1), e[:, end:-1].sum(1), e[:, -1]])
    close(components.sum(0)/r["requests"], r["cpu_wire_radio"]+[r["startup"]])
    close(r["delay"], r["total"]/r["requests"])
    peak = f[:, 4].reshape(steps,F).max(1)
    start = np.r_[0., f[F-1:-1:F, 4]]
    guard = 1.e-8*(1.+f[:, 3].reshape(steps, F).sum(1))
    public = dict(index=s.index, checkpoint=u, npz_sha256=sha(path), actor_seed=r["seed"],
                  request_hash=r["hash"], history_sha256=identity(h), supply_sha256=identity(supply),
                  requests=r["requests"], delay=r["delay"], area=r["total"], median_copies=np.median(a["count"]-1),
                  copies=r["copies"], peak=r["backlog"], drain_s=r["elapsed_physical"]-steps*7200.,
                  severe_frames=(f[:, 4] > 10000).sum(), severe_steps=(peak > 10000).sum(),
                  strict_steps=(np.maximum(peak, start) <= 20).sum(), components=components.sum(0)/r["requests"])
    return dict(public=public, history=h, supply=supply, x=x, hist=a["hist"], forecast=a["rates"],
                count=f[:, 0].reshape(steps,F).sum(1), peak=peak, start=start, upper=carry_bounds(f),
                area=f[:, 3].reshape(steps,F).sum(1), components=components, guard=guard,
                inventory=old, strict=np.maximum(peak, start) <= 20, severe=peak > 10000)


def summarize(rows):
    if not rows:
        return dict(n=0)
    p = [r["public"] for r in rows]
    requests = sum(r["requests"] for r in p)
    hist = np.sum([r["hist"] for r in rows], axis=0).cumsum()
    require(hist[-1] == requests, "histogram")
    tail = 2.**((np.searchsorted(hist, np.ceil(requests*np.array([.95, .99, .999])))+1)/512-24)
    return dict(n=len(p), requests=requests, delay=sum(r["area"] for r in p)/requests,
                median=np.median([r["delay"] for r in p]), peak=max(r["peak"] for r in p),
                p95_p99_p999=tail, severe=sum(r["peak"] > 10000 for r in p),
                severe_steps=sum(r["severe_steps"] for r in p), severe_frames=sum(r["severe_frames"] for r in p),
                drain_gt900=sum(r["drain_s"] > 900 for r in p),
                copies=np.mean([r["copies"] for r in p]),
                components=sum(r["components"]*r["requests"] for r in p)/requests)


def whole(pairs):
    if not pairs:
        return dict(n=0)
    old, new = zip(*pairs)
    before, after = summarize(old), summarize(new)
    v = np.array([[a["public"]["requests"], a["public"]["area"], b["public"]["area"],
                   int(b["public"]["peak"] > 10000)-int(a["public"]["peak"] > 10000)] for a,b in pairs])
    draws = np.random.default_rng(192941).integers(len(v), size=(4000,len(v)))
    x = v[draws].sum(1)
    m = np.median(v[draws, 1:3]/v[draws, :1], axis=1)
    ci = np.quantile(np.c_[1.-x[:, 2]/x[:, 1], 1.-m[:, 1]/m[:, 0], x[:, 3]/len(v)], [.025,.975], axis=0)
    return dict(n=len(pairs), indices=[a["public"]["index"] for a in old], old=before, new=after,
                reduction=1.-after["delay"]/before["delay"], median_reduction=1.-after["median"]/before["median"],
                better=(v[:,2] < v[:,1]).sum(), better10=(v[:,2] <= .9*v[:,1]).sum(),
                worse10=(v[:,2] >= 1.1*v[:,1]).sum(), new_severe=(v[:,3] > 0).sum(),
                recovered=(v[:,3] < 0).sum(), paired95_delay_median_risk=ci.T if len(v) > 1 else None)


def bounds(a, keep):
    """Cohort residence = in-window area + residual at end - residual at start."""
    t = np.diff(np.r_[0, keep.astype(int), 0])
    area = a["area"][keep].sum()
    guard = a["guard"][keep].sum()
    return np.array([max(0., area-guard-a["upper"][t == 1].sum()), area,
                     area+guard+a["upper"][t == -1].sum()])


def singles(a):
    return np.maximum(0., a["area"]-a["guard"]-a["upper"][:-1]), a["area"]+a["guard"]+a["upper"][1:]


def interval(a, b):
    if a[0] <= 0:
        return [None, 1.-b[0]/a[2]]
    return [1.-b[2]/a[0], 1.-b[0]/a[2]]


def windows(pairs, masks):
    per = []
    for (a,b), sel in zip(pairs, masks, strict=True):
        x = a["public"]["index"]
        if not sel.any():
            per.append(dict(index=x, steps=0))
            continue
        lo, hi = singles(a)
        l2, h2 = singles(b)
        n = a["count"][sel].sum()
        p, q = bounds(a, sel), bounds(b, sel)
        require(n > 0 and p[2] > 0, "empty system")
        per.append(dict(index=x, steps=sel.sum(), requests=n,
                        old_s=p/n, new_s=q/n, reduction_bounds=interval(p, q),
                        better=((h2 < lo) & sel).sum(), better10=((h2 <= .9*lo) & sel).sum(),
                        worse=((l2 > hi) & sel).sum(), worse10=((l2 >= 1.1*hi) & sel).sum(),
                        area_better10=((b["area"] <= .9*a["area"]) & sel).sum(),
                        old_components=a["components"][sel].sum(0)/n, new_components=b["components"][sel].sum(0)/n,
                        severe_in_run=[r["public"]["peak"] > 10000 for r in (a,b)],
                        severe_steps_in_run=[int(r["severe"].sum()) for r in (a,b)]))
    valid = [r for r in per if r["steps"]]
    if not valid:
        return dict(n=0, steps=0, per_system=per)
    n = sum(r["requests"] for r in valid)
    def average(k):
        return sum(r[k]*r["requests"] for r in valid)/n
    p, q = average("old_s"), average("new_s")
    improved = [r for r in valid if r["new_s"][2] <= .9*r["old_s"][0]]
    return dict(n=len(valid), requests=n, old_s=p, new_s=q, reduction_bounds=interval(p, q),
                per_system=per, improved10=[r["index"] for r in improved],
                improved10_new_severe=[r["index"] for r in improved if r["severe_in_run"] == [False, True]],
                improved10_more_severe_steps=[r["index"] for r in improved
                                              if r["severe_steps_in_run"][1] > r["severe_steps_in_run"][0]],
                old_components=average("old_components"), new_components=average("new_components"),
                **{k: sum(r[k] for r in valid) for k in ("steps","better","better10","worse","worse10","area_better10")})


def compare(systems, u, v):
    pairs = [(s[u], s[v]) for s in systems]
    strict = [a["strict"] & b["strict"] for a,b in pairs]
    all_three = [np.logical_and.reduce([r["strict"] for r in s.values()]) for s in systems]
    never_bad = [mask & ~np.maximum.accumulate(a["severe"] | b["severe"])
                 for mask, (a,b) in zip(strict, pairs)]
    prefix = [np.logical_and.accumulate(mask) for mask in strict]
    stable_day = [mask.reshape(-1,12).all(1).repeat(12) for mask in strict]
    loose = [(a,b) for a,b in pairs if all(r["public"]["peak"] <= 10000 and r["public"]["drain_s"] <= 900
                                           for r in (a,b))]
    return dict(old=u, new=v, all=whole(pairs), no_severe_fast_drain=whole(loose),
                strict=whole([p for p,mask in zip(pairs,strict) if mask.all()]),
                strict_three=whole([p for p,mask in zip(pairs,all_three) if mask.all()]),
                local=windows(pairs, strict), local_three=windows(pairs, all_three),
                before_either_severe=windows(pairs, never_bad), uninterrupted_prefix=windows(pairs, prefix),
                strict_complete_days=windows(pairs, stable_day))


def audit(first, size, steps, sources, records):
    meta = {u: metadata(first, size, steps, u) for u in CHECKS}
    sources[first] = meta
    systems = []
    for i in range(first, first+size):
        s = draw("dev", i)  # Layout and static constraints only.
        values = {u: load(first, s, steps, u) for u in CHECKS}
        row = values[CHECKS[0]]
        for r in values.values():
            require(row["public"]["request_hash"] == r["public"]["request_hash"] and
                    np.array_equal(row["history"], r["history"]) and
                    np.array_equal(row["supply"], r["supply"]), f"exogenous mismatch at {i}")
        for k in range(steps):
            record = dict(index=i, step=k, requests=row["count"][k],
                          business=row["history"][k*F:(k+1)*F].sum((0,1)),
                          supply_sha256=identity(row["supply"][k]), checkpoints={})
            for u,r in values.items():
                lo, hi = singles(r)
                record["checkpoints"][u] = dict(start=r["start"][k], peak=r["peak"][k], area=r["area"][k],
                    strict=r["strict"][k], components=r["components"][k], cohort_lower=lo[k], cohort_upper=hi[k],
                    carry_upper=r["upper"][k:k+2], copies=r["x"][k].sum(), matrix_sha256=identity(r["x"][k]),
                    forecast_sha256=identity(r["forecast"][k]), initial_work_sha256=identity(r["inventory"][k]))
            records.append(record)
        for u,r in values.items():
            # Keep compact sufficient statistics only, after matching each tape.
            for name in ("history", "supply", "x", "forecast", "inventory"):
                del r[name]
        systems.append(values)
    for u in CHECKS:
        z = summarize([s[u] for s in systems])
        target = meta[u]["summary"]
        require(len(systems) == target["cases"], "case count")
        for k in ("severe", "peak", "requests", "median", "delay", "copies"):
            require(np.isclose(z[k], target[k], rtol=1.e-11, atol=1.e-10), f"{first}/{u}/{k}")
    return systems


def main(argv=None):
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--out", required=True)
    name = parser.parse_args(argv).out
    out = BASE/name
    require(name.isidentifier() and name.startswith("h3_final_") and not out.exists(), "new h3_final_* directory")
    train = read(BASE/"h3_duration"/"summary.json")
    require((train["updates"], train["episodes"], train["deployments"]) == (1536,6144,73728), "budget")
    sources, records, results = {}, [], {}
    for first,size,steps in PANELS:
        systems = audit(first, size, steps, sources, records)
        results[first] = dict(systems=[{u: r["public"] for u,r in s.items()} for s in systems],
                              pairs={f"{u}_{v}": compare(systems, u, v) for u,v in itertools.combinations(CHECKS, 2)})
    runs = [m for panel in sources.values() for m in panel.values()]
    require(len({m["dll"] for m in runs}) == 1, "kernel mismatch")
    for f in ("management192.py", "learn192.py", "agent192.py", "validate192.py", "forecast192.py", "noise192.py"):
        require(len({m["hashes"][f] for m in runs}) == 1, f"evaluation sources differ: {f}")
    require(len(records) == 12*24+336*8, "paired steps")
    notes = [
        "H3 single-seed development only. The three panels stay separate. Systems are paired across checkpoints.",
        "Rows and paired arrays are in old/new order. Improvement is relative delay reduction, risk is new minus old.",
        "Whole rows use settled all-request delay. Pooled histogram quantiles are upper bin edges.",
        "Uncertainty is descriptive: 4000 paired system bootstrap draws, seed 192941, no independent-step assumption.",
        "Whole-system strict means every 900-second pre-drain frame end <=20. Loose requires <=10000 and drain <=900s.",
        "Matched exogenous keys, full request hash, AP-business frame counts and integrated resource supplies checked.",
        "Raw within-frame events and frame supply arrays are not archived. The physical kernel, estate and keys agree.",
        "Warm inventory, caches, deployment, forecast and actual dispatch can diverge. No same-state causal identification.",
        "local requires step start and all eight pre-drain frame ends <=20 for both. local_three requires all checkpoints.",
        "before_either_severe adds no frame over 10000 so far. uninterrupted_prefix requires all prior frames <=20.",
        "strict_complete_days pools steps from complete aligned 12-step days meeting the local condition throughout.",
        "All these subsets use outcomes. A favorable diagnostic is not a reliable policy, independent test or causal effect.",
        "Window old_s/new_s = [cohort lower, in-window area per arrival, cohort upper] seconds. Last step includes drain.",
        "Cohort total = area + unfinished jobs' future time at end - that at start. Adjacent boundaries cancel.",
        "Bound future time by population times max lifetime until no old job can remain. See carry_bounds and engine.cpp.",
        "Uncertainty from ledger precision uses 1e-8 scale allowance. These are physical bounds, not confidence intervals.",
        "better10 requires new upper <=0.9 * old lower. worse10 reverses direction at 1.1. area_better10 ignores carry.",
        "More-severe-steps and new-severe describe counts, not an identified change in underlying failure probability.",
        "Components in CPU, wire, radio, activation order are actual residence integrals, not cohort attribution for windows.",
        "No parameter loading or simulator replay. Path, matrix, static capacity, settlement and resource accounts checked.",
        "Dynamic pins rely on the archived execution. No claim of convergence, generalized performance or mechanism."
    ]
    report = dict(sources=sources, results=results, notes=notes,
                  code={k:sha(Path(__file__).with_name(k)) for k in ("h3_final.py","long_loss.py","learning_curves.py")},
                  training_summary_sha256=sha(BASE/"h3_duration"/"summary.json"))
    out.mkdir()
    with (out/"steps.jsonl").open("x",encoding="utf8") as f:
        for row in records:
            f.write(encode(row)+"\n")
    report["step_sha256"] = sha(out/"steps.jsonl")
    with (out/"summary.json").open("x",encoding="utf8") as f:
        f.write(encode(report))
    print(len(records), sha(out/"summary.json"))


if __name__ == "__main__":
    main()
