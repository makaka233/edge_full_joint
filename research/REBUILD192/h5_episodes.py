"""Offline paired H5 / H3 training-ledger audit. No model, world or updates.

python -B -m research.REBUILD192.h5_episodes --through 160 --block 40 --out h5_failure_a
"""
import argparse
from collections import defaultdict
from hashlib import sha256
import io
import json
import os
from pathlib import Path

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"
import numpy as np
from simulation.catalog192 import BUS, FIRST, M, TABLE, draw, key
from .learning_curves import plan, require, series, validate, verify_updates
from .long_loss import BASE, ROOT, encode, sha

RUNS = ("h3_duration", "h5_exposure")
N, F, SEED = 12, 8, 192941
# Report catalog and load screens separately. No threshold fitted to outcomes.
HEAVY = {int(i + np.argmax(TABLE[i:j, 0])) for i, j in zip(FIRST, FIRST[1:])}
FLAGS = ("single", "heavy_single", "last_single", "last_heavy_single",
         "single_over", "last_over", "cpu_over", "wire_over", "cpu_admitted_over", "wire_admitted_over")


def ledger(run, through):
    d = BASE/run
    blobs = {"run.json": (d/"run.json").read_bytes()}
    for file, n in (("updates.jsonl", through), ("episodes.jsonl", 4*through)):
        with (d/file).open("rb") as f:
            lines = [f.readline() for _ in range(n)]
        require(all(line.endswith(b"\n") for line in lines), f"incomplete {d/file}")
        blobs[file] = b"".join(lines)
    meta = json.loads(blobs["run.json"])
    argv = meta["argv"]
    budget = plan(argv)
    require(argv[1:3] == ["study192", "field" if run == RUNS[1] else "learn"] and
            argv[argv.index("--run")+1] == run and (("--work" in argv) == (run == RUNS[1])) and
            {"--context", "--extend", "--metered"} <= set(argv) and
            budget == dict(seed=SEED, steps=N, pairs=2, updates=1536), "unexpected launch")
    for name in ("catalog192.py", "world192.py", "edge192/engine.cpp", "edge192/processor.hpp",
                 "edge192/decision.cpp", "edge192/flow.hpp"):
        path = ROOT/"simulation"/name
        require(meta["hashes"][path.name] == sha(path), f"physical source mismatch {name}")
    ul, el = [blobs[k+".jsonl"].splitlines() for k in ("updates", "episodes")]
    verify_updates(ul, series(validate(el, budget), 1))
    updates = [json.loads(line)["pair"] for line in ul]
    # Match original launch order. Sorted validation order is not pair order.
    rows = [json.loads(line) for line in el]
    for pos, r in enumerate(rows):
        u, j = pos//4+1, pos % 4
        require((r["update"], r["index"], r["arm"], r["split"]) ==
                (u, key("fit", SEED, ("estate", u, j//2)), j % 2, "fit") and
                type(r["hash"]) is int and r["elapsed_physical"] >= 86400 and
                len(updates[u-1]) == 2, f"wrong order/key at {pos}")
    info = dict(revision=meta["revision"], dll=meta["dll"], argv=argv, hashes=meta["hashes"],
                prefixes={k: dict(bytes=len(v), sha256=sha256(v).hexdigest()) for k, v in blobs.items()})
    return rows, updates, info


def load(run, row, s):
    name = "e{update:05d}_{index}_{arm}.npz".format(**row)
    raw = (BASE/run/name).read_bytes()
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        a = {k: z[k] for k in z.files}
    x, f, e = a["x"], a["frames"], a["exposure"]
    n, end = s.n, s.n+s.edges
    require(row["nodes"] == n and f.shape == (N*F, 24) and x.shape == (N, M, n)
            and e.shape == (N, end+33) and a["history"].shape == (N*F, 32, 8)
            and a["rates"].shape == (N, 32, 8) and a["load"].shape == (N, end)
            and all(np.isfinite(v).all() for v in a.values()) and (a["load"] >= 0).all()
            and np.all(x.sum(2) > 0) and np.all((x == 0) | (x == 1)), name)
    require(a["hist"].sum() == f[:, 0].sum() == f[:, 1].sum() == row["requests"] and
            f[:, 4].max() == row["backlog"] and f[-1, 23] == 0 and f[-1, 4] == row["drain"]
            and a["count"].sum() == len(a["paths"]) == len(a["logp"]), name)
    eq = np.testing.assert_array_equal
    eq(f[:, 0], a["history"].sum((1, 2)))
    eq(np.cumsum(f[:, 0]-f[:, 1]), f[:, 23])
    eq(f[:-1, 4], f[:-1, 23])
    eq(a["count"], x.sum((1, 2))+1)
    eq(a["pairs"][:, :, 0].sum(1), a["history"].sum((0, 1))[BUS])
    for cap in (s.ram, s.disk):
        require((cap[:M].astype(np.int64) @ x <= cap[M:]).all(), name)
    def close(left, right):
        np.testing.assert_allclose(left, right, rtol=2.e-8, atol=1.e-6, err_msg=name)
    close(e.sum(1), f[:, 3].reshape(N, F).sum(1))
    close(e[:, :-1].sum(0), a["resources"][:, 2])
    close(a["pairs"][:, :, 1].sum(0), e[:, :n].sum(0))
    close([e.sum(), f[:, 2].sum(), f[-1, 20]], row["total"])
    close(np.r_[e[:, :n].sum(), e[:, n:end].sum(), e[:, end:-1].sum(), e[:, -1].sum()],
          np.r_[row["cpu_wire_radio"], row["startup"]]*row["requests"])
    old, new, cap = a["offered"].transpose(1, 0, 2)
    require((old >= 0).all() and (new >= 0).all() and (cap > 0).all() and not old[0].any(), name)
    close(new.sum(0), a["resources"][:, 1])
    close(((old+new)/cap)[:, :end], a["measured"])
    used = (old[:-1]+new[:-1]-old[1:])/cap[:-1]
    require(used.min() >= -1.e-8 and used.max() <= 1.+1.e-8, name)
    a["sha"] = sha256(raw).hexdigest()
    return a


def inspect(run, r, s, a):
    n, end = s.n, s.n+s.edges
    x, e, f = a["x"], a["exposure"], a["frames"]
    old, new, cap = a["offered"].transpose(1, 0, 2)
    admitted, load = new/cap, a["load"]
    copies = x.sum(2)
    forecast = a["rates"].sum(1)
    actual = a["history"].reshape(N, F, 32, 8).sum((1, 2))/7200.
    unit = x*s.work[None, :, :]/copies[:, :, None]
    w = unit*forecast[:, BUS, None]
    denom = w.sum(1, keepdims=True)
    pred = np.divide(w, denom, out=np.zeros_like(w), where=denom > 0)*load[:, None, :n]
    np.testing.assert_allclose(pred.sum(1), load[:, :n], rtol=1.e-10, atol=1.e-10)
    retrospective = unit*actual[:, BUS, None]*7200./cap[:, None, :n]
    q = f[:, 4].reshape(N, F)
    bad = np.flatnonzero(f[:, 4] > 10000)
    frame = int(bad[0]) if bad.size else None
    k0 = frame//F if frame is not None else None
    steps = []
    start = 0
    for k, count in enumerate(a["count"]):
        path = a["paths"][start:start+count]
        require(path[-1] == M*n and np.array_equal(np.sort(path[:-1]), np.flatnonzero(x[k])),
                f"trace {r['index']} {k}")
        last, h = divmod(int(path[-2]), n)
        single = copies[k] == 1
        sl = pred[k]*single[:, None]
        step = dict(step=k, peak=q[k].max(), area=e[k].sum(), additions=count-1,
                    prior_peak=q[:k].max() if k else 0, prior_active=q[k-1, -1] if k else 0,
                    last_stage=last, last_host=h, last_load=pred[k, last, h],
                    single=single.any(), heavy_single=single[list(HEAVY)].any(),
                    last_single=single[last], last_heavy_single=single[last] and last in HEAVY,
                    single_over=sl.max() > 1, last_over=sl[last, h] > 1,
                    cpu_over=load[k, :n].max() > 1, wire_over=load[k, n:end].max() > 1,
                    cpu_admitted_over=admitted[k, :n].max() > 1,
                    wire_admitted_over=admitted[k, n:end].max() > 1)
        steps.append(step)
        if k == k0:
            z = int(e[k].argmax())
            kind = "cpu" if z < n else "wire" if z < end else "radio" if z < end+32 else "activation"
            on = dict(frame=frame, kind=kind, resource=z, area=e[k, z], share=e[k, z]/e[k].sum(),
                      step=k, prior_peak=step["prior_peak"], prior_active=step["prior_active"],
                      phase="cold" if not k else "warm", match="unresolved")
            if z < end+32:
                on.update(prior_work=old[k, z]/cap[k, z], admitted=admitted[k, z],
                          sustained_since_cold=bool(k and admitted[0, z] > 1 and
                                                    np.all(old[1:k+1, z] > 0)))
            if z < end:
                on.update(modeled=load[k, z])
            if kind == "wire":
                on.update(src=s.src[z-n], dst=s.dst[z-n])
            if kind == "cpu" and w[k, :, z].sum() > 0:
                j = int(pred[k, :, z].argmax())
                b = BUS[j]
                # Stage-specific residence exists at whole-episode resolution only.
                # Subtract all other stages' whole-episode CPU-z areas for a lower bound.
                pair_area = a["pairs"][:, z, 1]
                other = pair_area.sum()-pair_area[j]
                lower = max(0., e[k, z]-other-2.e-8*pair_area.sum()-1.e-6)
                pos = np.flatnonzero(path[:-1]//n == j)
                match = "multiple" if not single[j] else "last" if last == j else "other_single"
                on.update(stage=j, business=b, heavy=j in HEAVY, copies=copies[k, j], match=match,
                          first_addition=pos[0], final_addition=count-2, stop_logp=a["logp"][start+count-1],
                          stage_load=pred[k, j, z], share_pred=pred[k, j, z]/load[k, z],
                          predicted_rate=forecast[k, b], realized_rate=actual[k, b],
                          realized_rate_stage_load=retrospective[k, j, z],
                          realized_rate_host_load=retrospective[k, :, z].sum(),
                          largest_realized_rate_stage=int(retrospective[k, :, z].argmax()),
                          host_area_stage_lower_share=lower/e[k, z],
                          whole_episode_stage_area=pair_area[j])
        start += count
    return dict(run=run, sha256=a["sha"], index=s.index, update=r["update"], arm=r["arm"],
                requests=r["requests"], total=r["total"], delay=r["delay"], backlog=r["backlog"],
                flow_hash=r["hash"], components=r["cpu_wire_radio"]+[r["startup"]],
                first=on if frame is not None else None, steps=steps)


def stats(rows, requests, total):
    m = sum(r["requests"] for r in rows)
    area = sum(r["total"] for r in rows)
    onset = sum(r["steps"][r["first"]["step"]]["area"] for r in rows if r["first"])
    return dict(arms=len(rows), systems=len({r["index"] for r in rows}), requests=m,
                severe=sum(r["first"] is not None for r in rows), area=area, fraction=area/total,
                s_per_all_request=area/requests, within_delay=area/m if m else None,
                onset_step_s_per_all_request=onset/requests,
                cpu_wire_radio_activation_s_per_all_request=[
                    sum(r["requests"]*r["components"][j] for r in rows)/requests for j in range(4)])


def groups(rows, classify):
    parts = defaultdict(list)
    for row in rows:
        parts[classify(row)].append(row)
    requests = sum(r["requests"] for r in rows)
    area = sum(r["total"] for r in rows)
    return {name: stats(items, requests, area) for name, items in parts.items()}


def first_class(o):
    if o["kind"] != "cpu" or o["match"] == "unresolved":
        return o["kind"]+"_unresolved"
    return o["match"]+("_heavy" if o["heavy"] else "_other")


def screens(rows, phase):
    # A trajectory leaves the first-hit risk set after its first severe step.
    steps = [(t, r["first"] is not None and t["step"] == r["first"]["step"])
             for r in rows for t in r["steps"] if ("cold" if t["step"] == 0 else "warm") == phase]
    risk = [(t, b) for t, b in steps if t["prior_peak"] <= 10000]
    out = dict(steps=len(steps), risk_steps=len(risk), first=sum(int(b) for _, b in risk))
    for label in FLAGS:
        exposed = sum(int(t[label]) for t, b in steps)
        n = sum(int(t[label]) for t, b in risk)
        hit = sum(int(b and t[label]) for t, b in risk)
        quiet = sum(int(t[label] and t["peak"] <= 20) for t, b in steps)
        out[label] = dict(steps=exposed, peak_at_most_20=quiet, at_risk=n, first=hit,
                          at_risk_rate=n/len(risk) if risk else None,
                          first_if_exposed=hit/n if n else None,
                          first_if_unexposed=(out["first"]-hit)/(len(risk)-n) if n < len(risk) else None)
    return out


def describe(rows):
    def stratify(fn):
        return groups(rows, lambda r: fn(r["first"]) if r["first"] else "no_failure")
    cases = [r["first"] for r in rows if r["first"] and "stage" in r["first"]]
    def load_split(o):
        if "stage" not in o:
            return "unresolved"
        if o["admitted"] <= 1:
            return "admitted_le1"
        if o["modeled"] > 1:
            return "modeled_over"
        if o["realized_rate_host_load"] > 1:
            return "realized_rate_over"
        return "other"
    return dict(overall=groups(rows, lambda r: "all")["all"],
                median=np.median([r["delay"] for r in rows]),
                system_severe=len({r["index"] for r in rows if r["first"]}),
                onset=stratify(lambda o: o["phase"]+"_"+o["kind"]),
                origin=stratify(lambda o: o["phase"]+"_"+first_class(o)),
                warning=stratify(lambda o: o["phase"]+"_"+load_split(o)),
                carry=stratify(lambda o: "cold" if o["step"] == 0 else
                               "warm_prior_at_most_20" if o["prior_peak"] <= 20 else
                               "warm_cold_resource_busy" if o.get("sustained_since_cold") else "warm_other"),
                stage=stratify(lambda o: str(o.get("stage", "unresolved"))),
                cpu_checks=dict(resolved=len(cases),
                                stage_same_expost=sum(o["stage"] == o["largest_realized_rate_stage"] for o in cases),
                                stage_confirmed_majority=sum(o["host_area_stage_lower_share"] > .5 for o in cases),
                                stage_modeled_over=sum(o["stage_load"] > 1 for o in cases),
                                stage_expost_over=sum(o["realized_rate_stage_load"] > 1 for o in cases)),
                screens={phase: screens(rows, phase) for phase in ("cold", "warm")})


def paired(rows3, rows5):
    both = list(zip(rows3, rows5, strict=True))
    req = sum(r["requests"] for r in rows3)
    def stratify(fn):
        buckets = defaultdict(list)
        for a, b in both:
            buckets[fn(a, b)].append((a, b))
        out = {}
        for name, sub in buckets.items():
            x, y = zip(*sub)
            m = sum(r["requests"] for r in x)
            area = [sum(r["total"] for r in g) for g in (x, y)]
            out[name] = dict(arms=len(x), systems=len({r["index"] for r in x}),
                             severe=[sum(r["first"] is not None for r in g) for g in (x, y)],
                             requests=m, delay=[v/m for v in area], h5_lower=sum(a["total"] > b["total"] for a,b in sub),
                             contribution_h5_minus_h3=(area[1]-area[0])/req)
        return out
    def has(r, k):
        return any(t[k] for t in r["steps"])
    def binary(a, b):
        return ("yes" if a else "no")+"_"+("yes" if b else "no")
    def failure(r):
        return r["first"]["phase"] if r["first"] else "ok"
    # Both arms of an estate travel together in every bootstrap replicate.
    v = np.array([[a["requests"], b["total"]-a["total"], int(bool(b["first"]))-int(bool(a["first"]))]
                  for a,b in both]).reshape(-1, 2, 3).sum(1)
    rng = np.random.default_rng(SEED)
    draws = np.vstack([v[rng.integers(len(v), size=(100, len(v)))].sum(1) for _ in range(40)])
    ci = np.quantile(np.c_[draws[:, 1]/draws[:, 0], draws[:, 2]/len(both)], [.025, .975], axis=0)
    return dict(aggregate=stratify(lambda a,b: "all")["all"], paired95_delay_risk=ci.T,
                systems_h5_lower=(v[:, 1] < 0).sum(), systems_h5_higher=(v[:, 1] > 0).sum(),
                phase=stratify(lambda a,b: failure(a)+"_"+failure(b)),
                strict=stratify(lambda a,b: binary(a["backlog"] <= 20, b["backlog"] <= 20)),
                ever={k: stratify(lambda a,b: binary(has(a, k), has(b, k)))
                      for k in ("last_single", "last_heavy_single", "last_over", "single_over")},
                last_count=stratify(lambda a,b: str(np.sign(
                    sum(int(t["last_single"]) for t in b["steps"])-sum(int(t["last_single"]) for t in a["steps"])))))


def main(argv=None):
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--through", type=int, default=160)
    parser.add_argument("--block", type=int, default=40)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    folder = BASE/args.out
    require(args.out.isidentifier() and args.out.startswith("h5_failure_") and not folder.exists()
            and 1 <= args.through <= 1536 and args.block > 0, "invalid window or output")
    archives = {run: ledger(run, args.through) for run in RUNS}
    sources = {k: v[2] for k,v in archives.items()}
    require(len({s["dll"] for s in sources.values()}) == 1, "kernel")
    for name in ("management192.py", "forecast192.py", "noise192.py"):
        require(len({s["hashes"][name] for s in sources.values()}) == 1, name)
    all_rows = {run: [] for run in RUNS}
    for i in range(0, 4*args.through, 2):
        row = archives[RUNS[0]][0][i]
        s = draw("fit", row["index"])  # Static topology and work only. No arrivals, caps or simulator.
        common, originals = None, []
        for run in RUNS:
            rows, updates, _ = archives[run]
            for r in rows[i:i+2]:
                require(all(r[k] == row[k] for k in ("index", "update", "requests", "hash")), "external key")
                a = load(run, r, s)
                if common is None:
                    common = a
                for k in ("history", "rates"):
                    require(np.array_equal(common[k], a[k]), f"{s.index} {k}")
                require(np.array_equal(common["offered"][:, 2], a["offered"][:, 2]), "supply")
                if row["update"] == 1:
                    if run == RUNS[0]:
                        originals.append(a)
                    else:
                        require(all(np.array_equal(a[k], originals[r["arm"]][k]) for k in a if k != "sha"),
                                "initial behavior")
                all_rows[run].append(inspect(run, r, s, a))
            p = updates[i//4][(i//2) % 2]
            x, y = [t["steps"] for t in all_rows[run][-2:]]
            require(p["severe"] == [max(a["peak"], b["peak"]) > 10000 for a,b in zip(x,y)], "pair severe")
            np.testing.assert_allclose(p["source_area_gap"], [a["area"]-b["area"] for a,b in zip(x,y)],
                                       rtol=1.e-8, atol=1.e-5)
    def summarize(lo, hi):
        arms = {k: v[(lo-1)*4:hi*4] for k,v in all_rows.items()}
        return dict(first=lo, through=hi, paired=paired(*arms.values()),
                    runs={k: describe(v) for k,v in arms.items()})
    report = dict(args=vars(args), sources=sources, heavy_stages=sorted(HEAVY),
                  overall=summarize(1, args.through),
                  blocks=[summarize(lo, min(args.through, lo+args.block-1))
                          for lo in range(1, args.through+1, args.block)])
    report["notes"] = [
        "Training only, one seed. Both arms per estate, matched flows, supply and forecasts. Warm internal states diverge.",
        "All indices except updates start at zero. First pre-drain frame end above 10000 per arm. Cold means step zero.",
        "Onset resource maximizes residence area over the entire onset step. Final step includes drain, even in admissions.",
        "Whole-episode cost assigned once to its first onset group, including earlier costs and later incidents. No causal allocation.",
        "CPU stage is the largest expected share on that host given selected placements, forecast and uniform dispatch.",
        "Actual stage areas are episode totals only. A lower bound subtracts all other stages' full host areas from step area.",
        "Retrospective load uses observed business arrivals with mean job size and uniform routing over integrated supply.",
        "Admitted work includes previous cohorts. Forecast uses initial supply. Warning labels are diagnostic, not causes.",
        "Heavy means highest reference instructions within each business. Last means final replica addition before STOP.",
        "single_over and last_over require one forecast stage-host load above one, independent of catalog rank.",
        "Screens count all steps and those at risk before or during first onset. No exclusion of repeated failures in total cost.",
        "Paired labels/arrays are H3 then H5. Contributions are signed H5 minus H3 seconds per all requests.",
        "Ever/last_count and strict are post-treatment episode strata. last_count is sign of H5 minus H3 counts.",
        "Paired 95% intervals resample systems with both arms, seed 192941, 4000 draws. Adaptive inputs limit interpretation.",
        "Prior busy since cold means cold admissions above supply and positive boundary work since, not continuous saturation.",
        "Matrix, path and static capacity checked. Runtime pins rely on archived engine. No new simulation, fitting or model load."
    ]
    report["code_sha256"] = {name: sha(Path(__file__).with_name(name)) for name in
                             ("h5_episodes.py", "learning_curves.py", "long_loss.py")}
    folder.mkdir()
    with (folder/"episodes.jsonl").open("x", encoding="utf8") as f:
        for values in zip(*all_rows.values(), strict=True):
            for row in values:
                f.write(encode(row)+"\n")
    report["episodes_sha256"] = sha(folder/"episodes.jsonl")
    with (folder/"summary.json").open("x", encoding="utf8") as f:
        f.write(encode(report))
    print(encode(report["overall"]["paired"]["aggregate"]), sha(folder/"summary.json"))


if __name__ == "__main__":
    main()
