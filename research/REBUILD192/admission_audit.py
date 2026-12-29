"""Offline H7 versus H6, using committed prefixes and the full H3 grid.

python -B -m research.REBUILD192.admission_audit --through 48 --out admission_review_0048

Use a new output name for every prefix. Read-only with respect to both studies.
No World, rollouts, optimization, policy selection or validation jobs. Recover
the opening from the generator's first CDF only as an independent audit check.
"""
import argparse
import csv
from functools import lru_cache
import io
import json
import math
import os
from pathlib import Path
import time

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
import torch
from simulation.catalog192 import DUTY, FIRST, INTERVAL, draw, provision
from . import admission_panels, ensemble_panels, compact_audit as compact, ensemble_audit as ensemble
from . import duration, field_audit as field, h6_audit as history
from . import paired_runs as paired, shared_audit as shared, compatibility as compat
from .paired_runs import digest, folder, read, require


H6, H7 = history.H6, admission_panels.SOURCE
METHODS = H6, H7
SEED, BUDGET = 192941, 1536
LOCK = "55d9476fc89defaaac5ebcd321c409e53778928d"
EXTRA = ("admission", "session", "origin", "wire", "transfer", *compact.EXTRA)


def anchor(full):
    names = tuple(sorted(set(full["hashes"]) | {k+"192.py" for k in EXTRA}))
    entry, locked = duration.field_blobs(LOCK, names)
    require(all(locked.get(k) == sha for k, sha in full["hashes"].items()), "changed H6 dependency")
    for name in ("admission", "session", "ensemble", "agent", "forecast", "linear"):
        filename = name+"192.py"
        require(digest((compat.ROOT/"training"/filename).read_bytes()) == locked[filename],
                "local implementation differs from frozen source "+filename)
    return locked, digest(entry)


def version(meta, locked, m, launch):
    train = meta[m]
    proof = ensemble.verify_version(meta, H6, launch)
    files = launch["hashes"]
    require(all(files.get(k) == v for k, v in train["hashes"].items()), "changed training implementation")
    if m == H7 or "admission192.py" in files:
        require(all(files.get(k) == v for k, v in locked.items())
                and proof["added_commands"][-len(EXTRA):] == list(EXTRA),
                "H7 source or dispatcher changed")
    proof["source_revision"] = train["revision"]
    return proof


def sources():
    meta = {m: read(folder(m)/"run.json") for m in METHODS}
    base = history.source(meta[H6])
    locked, entry = anchor(meta[H6])
    proof = dict(anchor=LOCK, anchor_entry=entry, anchor_manifest=digest(compat.canonical(locked)),
                 original=base, runs={})
    for m, command in ((H6, compact.fit_command(H6)), (H7, admission_panels.TRAIN)):
        require(meta[m]["argv"][1:] == command, "unregistered training command "+m)
        proof["runs"][m] = dict(command=command, hashes=meta[m]["hashes"],
                                run_sha256=digest((folder(m)/"run.json").read_bytes()),
                                version=version(meta, locked, m, meta[m]))
    return meta, locked, proof


def jobs(n):
    grid = {(first, u) for first, (_, _, updates) in duration.PANELS.items() for u in updates}
    for m, stem, plan in ((H6, "h6", ensemble_panels.plan), (H7, "h7", admission_panels.plan)):
        items = list(plan())
        keys = [(j["first"], u) for j in items for u in j["at"]]
        require(len(keys) == len(grid) and set(keys) == grid, "registered grid changed "+m)
        for job in items:
            first, u = job["first"], job["update"]
            size, steps, _ = duration.PANELS[first]
            expected = {48: [0, 8, 24, 48], 1000: [992, 1000]}.get(u, [u]) if steps == 12 else [u]
            require((job["name"], job["src"], job["systems"], job["steps"], job["at"]) ==
                    (f"{stem}_dev_{first}_{u}", m, size, steps, expected), "wrong panel plan")
            if min(expected) <= n:
                yield job


def directory(job, meta, locked):
    name, m, first = job["name"], job["src"], job["first"]
    path = folder(name)
    info, hashes, summary = [read(path/f"{k}.json") for k in ("run", "sources", "summary")]
    require(info["argv"][1:] == job["cmd"][4:], "wrong dev command "+name)
    proof = version(meta, locked, m, info)
    labels = {f"{m}-{u}-base" for u in job["at"]}
    require(labels == hashes.keys() == summary["results"].keys(), "wrong checkpoint inventory "+name)
    for u in job["at"]:
        require(hashes[f"{m}-{u}-base"] == digest((folder(m)/f"w{u:05d}.pt").read_bytes()),
                f"checkpoint SHA mismatch {name} {u}")
    indices = range(first, first+job["systems"])
    require({p.name for p in path.glob("*.npz")} == {f"{i}_{g}_0.npz" for i in indices for g in labels}
            and {p.name for p in path.glob("*.json") if p.stem.isdecimal()} == {f"{i}.json" for i in indices},
            "missing system or extra arm "+name)
    docs = {i: read(path/f"{i}.json") for i in indices}
    require(all(doc.keys() == labels and all(type(v) is list and len(v) == 1 for v in doc.values())
                for doc in docs.values()), "unexpected variants or arms "+name)
    provenance = dict(version=proof, argv=info["argv"][1:], sources=hashes, wall_s=summary["wall"],
                      run_sha256=digest((path/"run.json").read_bytes()),
                      summary_sha256=digest((path/"summary.json").read_bytes()))
    return dict(source=m, first=first, path=path, steps=job["steps"], docs=docs, hashes=hashes,
                summary=summary["results"], provenance=provenance)


def inventory(meta, locked, n):
    groups, origins, pending = {}, {}, []
    for job in jobs(n):
        name = job["name"]
        if not (folder(name)/"summary.json").is_file():
            pending.append(name)
            continue
        doc = directory(job, meta, locked)
        origins[name] = doc["provenance"]
        for u in job["at"]:
            if u <= n:
                groups.setdefault((job["first"], u), {})[job["src"]] = doc
    complete = {k: v for k, v in groups.items() if set(v) == set(METHODS)}
    unpaired = [dict(first=k[0], checkpoint=k[1], missing=sorted(set(METHODS)-set(v)))
                for k, v in groups.items() if k not in complete]
    return complete, dict(origins=origins, pending=pending, unpaired=unpaired)


@lru_cache(maxsize=64)
def opening(split, index):
    """Independent sensor oracle, with no request sampling or control-plane helper."""
    s = provision(draw(split, index))
    require(s.sessions, "inactive session model")
    cdf, _ = s.exogenous(1)
    active = np.diff(np.r_[0., cdf[0]]).reshape(32, 8)*(DUTY*INTERVAL)
    logged = np.rint(active).astype(np.int64)
    np.testing.assert_allclose(active, logged, rtol=0., atol=1.e-9)
    require(((logged >= 0) & (logged <= s.sources)).all(), "inconsistent initial activity")
    snapshot = np.stack((s.sources-logged, logged), axis=-1).astype(np.int64)
    snapshot.flags.writeable = False
    return snapshot


def coefficients(pop, counts):
    """No intercept. One row per earlier system, never per arm or per AP."""
    n = len(counts)
    require(pop.shape == (n, 8, 2) and counts.shape == (n, 8) and n % 2 == 0
            and counts.dtype == pop.dtype == np.int64 and (pop >= 0).all() and (counts >= 0).all(),
            "bad frozen sample")
    if not n:
        return None
    x, y = pop.astype(float), counts.astype(float)
    beta = np.stack([np.linalg.lstsq(x[:, i], y[:, i], rcond=None)[0] for i in range(8)])
    require(np.isfinite(beta).all(), "nonfinite opening coefficient")
    return beta


def replay_opening(a, snapshot, beta, baseline):
    require(a["opening"].shape == (32, 8, 2) and a["opening"].dtype == np.int64,
            "wrong login snapshot")
    np.testing.assert_array_equal(a["opening"], snapshot)
    predicted = baseline[0] if beta is None else np.maximum(0., (snapshot*beta).sum(-1))/7200.
    np.testing.assert_array_equal(a["rates"][0], predicted, err_msg="wrong first-step forecast")
    np.testing.assert_array_equal(a["rates"][1:], baseline[1:], err_msg="warm forecast changed")


def check_sample(data, m, u, pop, counts):
    require(data.pop("variant") == ("H7" if m == H7 else "H6"), "wrong checkpoint variant")
    for key, target in (("counts", counts), ("population", pop)):
        if key == "population" and m == H6:
            require(key not in data, "H6 unexpectedly stores population")
            continue
        stored = data.pop(key)
        require(stored.dtype == torch.int64 and len(stored) == len(target) == 2*u, "history length")
        np.testing.assert_array_equal(stored.numpy(), target, err_msg="wrong historical "+key)


def state(run, u, prior, pop, counts, fresh, moments):
    m = run["path"].name
    raw = (run["path"]/f"w{u:05d}.pt").read_bytes()
    data = torch.load(io.BytesIO(raw), weights_only=True, map_location="cpu")
    check_sample(data, m, u, pop, counts)
    require((data["seed"], data["update"]) == (SEED, u), "wrong seed or step")
    fields, err = field.state_fields(data, field.H5)
    for k in ("actor", "forecast"):
        compact.geometry(data[k], fresh[k], k)
    require(torch.equal(data["torch_rng"], fresh["rng"]), "global RNG changed")
    compact.optimizer(data["optimizer"], fresh, u)
    actor = torch.cat([p.flatten() for p in data["actor"].values()])
    require(actor.numel() == 3387, "unexpected Actor dimensions")
    delta = 0.
    if u:
        delta = float((actor-prior).norm())
        require(math.isclose(delta, run["updates"][u-1]["delta"], abs_tol=1.e-12), "wrong step norm")
    else:
        require(all(fields[k] == shared.tensor_sha(fresh[k]) for k in ("actor", "forecast", "optimizer"))
                and all(not torch.count_nonzero(t) for t in data["response"].values()),
                "not a fresh random initialization")
    response = data["response"]
    for k, v in moments.items():
        np.testing.assert_allclose(response[k].numpy(), v, atol=1.e-10, rtol=2.e-12)
    lhs = (moments["gram"]+.002*np.eye(32)) @ response["coef"].numpy()[..., None]
    np.testing.assert_allclose(lhs[..., 0], moments["rhs"], atol=1.e-7, rtol=1.e-9)
    record = dict(sha256=digest(raw), fields=fields, actor_delta=delta, table_error=err,
                  optimizer_steps=4*u)
    return record, actor, data["forecast"]


def check_actions(a, row):
    t, nodes = row["steps"], row["nodes"]
    x, ids, lp, n = (a[k] for k in ("x", "paths", "logp", "count"))
    size = 22*nodes
    require(x.dtype == np.uint8 and x.shape == (t, 22, nodes) and x.sum(2).all() and (x <= 1).all()
            and x.sum()/t == row["copies"] and n.shape == (t,) and (n > 0).all()
            and ids.shape == lp.shape == (n.sum(),) and (lp <= 1.e-10).all()
            and ((ids >= 0) & (ids <= size)).all() and (ids[n.cumsum()-1] == size).all(),
            "bad sampled paths")
    packed = ids+np.repeat(np.arange(t)*(size+1), n)
    visits = np.bincount(packed, minlength=t*(size+1)).reshape(t, size+1)
    np.testing.assert_array_equal(visits[:, :-1], x.reshape(t, size))
    np.testing.assert_array_equal(visits[:, -1], 1)


def tape(path, m, row):
    """Check action inventory, physical area and balance, including final drain."""
    paired.inspect(row, path)
    with np.load(path, allow_pickle=False) as z:
        keys = compat.KEYS | history.KEYS | ({"opening"} if m == H7 else set())
        require(len(z.files) == len(keys) and set(z.files) == keys, "tape fields "+str(path))
        a = dict(z)
    require(all(v.dtype.kind in "iuf" and np.isfinite(v).all() for v in a.values()), "nonfinite tape")
    check_actions(a, row)
    t = row["steps"]
    h, f, res, exp = (a[k] for k in ("history", "frames", "resources", "exposure"))
    require(h.shape == (8*t, 32, 8) and h.dtype == np.int32 and (h >= 0).all()
            and a["rates"].shape == (t, 32, 8) and a["rates"].dtype == np.float64
            and (a["rates"] >= 0).all() and f[-1, 23] == 0 and f[-1, 4] == row["drain"]
            and np.diff(FIRST)@h.sum((0, 1)) == row["decisions"] == a["pairs"][:, :, 0].sum()
            and a["offered"].shape == (t, 3, len(res)) and exp.shape == (t, len(res)+1)
            and type(row["hash"]) is int and row["raw_return"] == -row["delay"]
            and math.isclose(exp[:, -1].sum(), row["startup"]*row["requests"], rel_tol=1.e-8, abs_tol=1.e-8),
            "bad history, exposure or drain")
    np.testing.assert_array_equal(np.cumsum(f[:, 0]-f[:, 1]), f[:, 23])
    np.testing.assert_array_equal(f[:-1, 4], f[:-1, 23])
    np.testing.assert_array_equal(f[:, 18], 900*np.arange(1, len(f)+1))
    np.testing.assert_array_equal(res[:, 0], res[:, 5])
    np.testing.assert_allclose(exp[:, :-1].sum(0), res[:, 2], rtol=2.e-8, atol=1.e-6)
    np.testing.assert_allclose(exp.sum(1), f[:, 3].reshape(t, 8).sum(1), rtol=2.e-8, atol=1.e-7)
    np.testing.assert_allclose([*f[-1, 20:23], exp.sum()], row["total"], rtol=2.e-8)
    old, work, cap = a["offered"].transpose(1, 0, 2)
    require((cap > 0).all() and (old[0] == 0).all(), "bad starting inventory or capacity")
    np.testing.assert_array_equal((old+work)[:, :-32]/cap[:, :-32], a["measured"])
    return a


class Pair:
    """One external system, checked across all arms and both policies."""
    def __init__(self, split, index, counts, beta, net):
        self.snapshot = opening(split, index)
        self.counts, self.beta, self.net = counts, beta, net
        self.base = None
        self.first = {}
        self.info = dict(opening_sha256=digest(self.snapshot.tobytes()), observations=len(counts),
                         population=self.snapshot.sum(0).tolist(), methods={})

    def check(self, m, path, row):
        a = tape(path, m, row)
        ev = history.identity(row, a)
        ev.update(seed=row["seed"], steps=row["steps"], nodes=row["nodes"], split=row["split"])
        require(self.info.setdefault("external", ev) == ev, "unpaired inputs")
        if self.base is None:
            require(m == H6, "H6 forecast required first")
            history.replay_rates(self.net, a)
            self.base = a["rates"]
            self.incoming = a["history"][:8].sum((0, 1), dtype=np.int64)
            self.info["arrivals"] = self.incoming.tolist()
        if m == H7:
            replay_opening(a, self.snapshot, self.beta, self.base)
        else:
            np.testing.assert_array_equal(a["rates"], self.base)
        market = history.market_check(a, row, self.counts)
        require(self.info.setdefault("indices", market["indices"]) == market["indices"],
                "unpaired quadrature")
        method = self.info["methods"].setdefault(m, {})
        demand = dict(integration=market, rates_sha256=digest(a["rates"].tobytes()),
                      cold_predicted=(7200*a["rates"][0].sum(0)).tolist())
        require(method.setdefault("demand", demand) == demand, "arm changed forecast or scenario draw")
        arrays = {k: digest(a[k].tobytes()) for k in ("paths", "x", "logp", "load", "frames")}
        record = dict(tape_sha256=digest(path.read_bytes()), row_sha256=digest(compat.row_bytes(row)),
                      arrays=arrays, arm=row["arm"], delay=row["delay"], backlog=row["backlog"])
        if self.beta is None:
            # Every common array, including market and indices, and all non-timing fields.
            common = {k: (a[k].dtype.str, a[k].shape, digest(a[k].tobytes()))
                      for k in sorted(compat.KEYS | history.KEYS)}
            signature = (record["row_sha256"], digest(compat.canonical(common)))
            require(self.first.setdefault(row["arm"], signature) == signature, "initial replay mismatch")
            record["initial_common_sha256"] = signature[1]
        method.setdefault("arms", []).append(record)
        return a


def training_pair(runs, u, pair, counts, beta, net, moments, rates):
    index = history.address("fit", SEED, ("estate", u, pair))
    sample = Pair("fit", index, counts, beta, net)
    offset = 4*(u-1)+pair*2
    for m in METHODS:
        run, costs, peaks = runs[m], [], []
        for arm, row in enumerate(run["episodes"][offset:offset+2]):
            require((row["index"], row["arm"], row["seed"], row["steps"]) == (index, arm, SEED, 12),
                    "wrong fit system, arm or horizon")
            path = run["path"]/f"e{u:05d}_{index}_{arm}.npz"
            a = sample.check(m, path, row)
            compact.accumulate(moments[m], a, row["nodes"])
            rates[m].append(a["rates"].sum((1, 2)))
            costs.append(a["exposure"].sum(1))
            peaks.append(a["frames"][:, 4].reshape(-1, 8).max(1))
        log = run["updates"][u-1]["pair"][pair]
        gap = (costs[0]-costs[1])[::-1].cumsum()[::-1]
        np.testing.assert_array_equal(-np.diff(np.r_[gap, 0]), log["source_area_gap"])
        np.testing.assert_array_equal(np.maximum(*peaks) > 10000, log["severe"])
    return sample.snapshot.sum(0), sample.incoming, dict(update=u, pair=pair, **sample.info)


def append_batch(runs, u, pop, counts, beta, net, moments, seen):
    """Both pairs see the same frozen prefix. Append once, only after all four arms."""
    start = 2*(u-1)
    rates = {m: [] for m in METHODS}
    completed = []
    for pair in (0, 1):
        index = history.address("fit", SEED, ("estate", u, pair))
        require(index not in seen, "duplicate training system")
        seen.add(index)
        completed.append(training_pair(runs, u, pair, counts[:start], beta, net, moments, rates))
    for m in METHODS:
        require(np.mean(rates[m]) == runs[m]["updates"][u-1]["rates"], "wrong logged forecast mean")
    require(runs[H6]["updates"][u-1]["demand_loss"] == runs[H7]["updates"][u-1]["demand_loss"],
            "different shared forecast loss")
    for i, (population, actual, _) in enumerate(completed, start):
        pop[i], counts[i] = population, actual
    return [record for _, _, record in completed]


def training(n, requested):
    runs = {m: field.prefix(folder(m), n) for m in METHODS}
    first = [{k: v for k, v in r["updates"][0].items() if k not in field.UPDATE_TIMES} for r in runs.values()]
    require(compat.canonical(first[0]) == compat.canonical(first[1]), "different first update")
    info, moments = {}, {}
    for m, run in runs.items():
        if run["info"]["summary"] is not None:
            for k, filename in (("update", "updates.jsonl"), ("episode", "episodes.jsonl")):
                require(digest((run["path"]/filename).read_bytes()) == run["info"][k+"_prefix_sha256"],
                        "extra rows")
        records = run["episodes"]
        requests = sum(r["requests"] for r in records)
        info[m] = dict(**run["info"], updates=n, systems=2*n, episodes=n*4, deployments=n*48,
                       seconds=run["updates"][-1]["cumulative"], requests=requests,
                       mean_s=math.fsum(r["total"] for r in records)/requests,
                       severe=sum(r["backlog"] > 10000 for r in records),
                       severe_updates=[r["update"] for r in run["updates"] if r["peak"] > 10000])
        moments[m] = dict(gram=np.zeros((2, 32, 32)), rhs=np.zeros((2, 32)))
    counts, pop = np.empty((2*n, 8), np.int64), np.empty((2*n, 8, 2), np.int64)
    net = history.Forecast().eval()
    fresh = compact.initial(H6, SEED)
    states, previous, forecasts, samples = [], {}, {}, []
    seen, beta = set(), None
    clocks = {m: [0] for m in METHODS}
    for u in range(n+1):
        if u:
            samples.extend(append_batch(runs, u, pop, counts, beta, net, moments, seen))
        observed, population = counts[:2*u], pop[:2*u]
        beta = coefficients(population, observed)
        row = dict(update=u, observations=2*u, counts_sha256=digest(observed.tobytes()),
                   population_sha256=digest(population.tobytes()), beta=None if beta is None else beta.tolist())
        for m in METHODS:
            record, actor, forecast = state(runs[m], u, previous.get(m), population, observed, fresh, moments[m])
            row[m], previous[m] = record, actor
            if u:
                clocks[m].append(clocks[m][-1]+int(record["actor_delta"] > 0))
            if m == H6:
                net.load_state_dict(forecast)
                if u in requested:
                    forecasts[u] = forecast, beta
        f, g = row[H6]["fields"], row[H7]["fields"]
        diff = sorted(k for k in f if f[k] != g[k])
        require(not set(diff).intersection(("forecast", "optimizer", "torch_rng", "seed", "update"))
                and (u > 1 or not diff), f"unexpected checkpoint differences {u}")
        row.update(different_fields=diff, actor_distance=float((previous[H6]-previous[H7]).norm()))
        states.append(row)
    return info, states, clocks, counts, forecasts, samples


def risks(before, after, draws):
    # Keep the H6 audit's resampling scheme. Map positional fields to the correct methods.
    risks = ensemble.risks(before, after, draws)
    for item in risks.values():
        item["h7"] = item.pop("h6")
        item["h6"] = item.pop("h5")
    return risks


def evaluation(groups, states, counts, forecasts, draws):
    panels = {m: {k: {} for k in duration.PANELS} for m in METHODS}
    identities, comparisons, evidence = {}, {}, []
    net = history.Forecast().eval()
    for (first, u), pair in sorted(groups.items()):
        size, steps, _ = duration.PANELS[first]
        rows = {m: [] for m in METHODS}
        identical = {k: 0 for k in ("paths", "x", "logp", "load", "frames")}
        hists = {m: np.zeros(32768, dtype=np.int64) for m in METHODS}
        params, beta = forecasts[u]
        net.load_state_dict(params)
        for i in range(first, first+size):
            sample = Pair("dev", i, counts[:2*u], beta, net)
            for m in METHODS:
                doc, label = pair[m], f"{m}-{u}-base"
                require(doc["hashes"][label] == states[u][m]["sha256"], "checkpoint changed")
                row, = doc["docs"][i][label]
                require((row["split"], row["index"], row["seed"], row["arm"], row["steps"], row["update"]) ==
                        ("dev", i, history.address("dev", i, "eval"), 0, steps, None), "wrong dev key")
                path = doc["path"]/f"{i}_{label}_0.npz"
                a = sample.check(m, path, row)
                f = a["frames"]
                ext = sample.info["external"]
                require(identities.setdefault(i, ext) == ext, f"different external inputs {i}")
                _, values, (bins, mass) = paired.system([row], [path])
                hists[m][bins] += mass
                item = dict(index=i, requests=row["requests"], copies=row["copies"],
                            cold_peak=int(f[:8, 4].max()), cold_severe=int(f[:8, 4].max() > 10000),
                            cold_requests=int(f[:8, 0].sum()), cold_area=float(f[:8, 3].sum()),
                            severe_frames=int((f[:, 4] > 10000).sum()), **values)
                rows[m].append(item)
                sample.info["methods"][m]["metrics"] = item
            arrays = [sample.info["methods"][m]["arms"][0]["arrays"] for m in METHODS]
            for k in identical:
                identical[k] += int(arrays[0][k] == arrays[1][k])
            evidence.append(dict(first=first, index=i, checkpoint=u, steps=steps, **sample.info))
        for m in METHODS:
            point = ensemble.panel_point(pair[m], u, rows[m], hists[m])
            point["stats"]["severe_frames"] = sum(x["severe_frames"] for x in rows[m])
            panels[m][first][u] = point
        diff = duration.contrast(rows[H6], rows[H7], draws)
        comparisons[f"{u}_{first}"] = dict(checkpoint=u, first=first, steps=steps,
            h6=panels[H6][first][u]["stats"], h7=panels[H7][first][u]["stats"],
            identical_systems=identical, risk=risks(rows[H6], rows[H7], draws), **diff)
    return panels, identities, comparisons, evidence


def endpoint(entry):
    x, y, all_rows = entry["h6"], entry["h7"], entry["all"]
    ci = all_rows["weighted"]["paired_95"]
    tests = dict(mean_10pct=y["weighted_s"] <= .9*x["weighted_s"],
                 median_10pct=y["median_s"] <= .9*x["median_s"],
                 majority=2*all_rows["improved"] > all_rows["systems"],
                 mean_supported_95=ci is not None and ci[1] < 0.,
                 severe_nonincrease=y["severe"] <= x["severe"],
                 long_drain_nonincrease=y["expiring_after_900"] <= x["expiring_after_900"])
    return dict(criteria=tests, benefit=all(tests.values()), stable=y["stable"])


def result(reports, comparisons, inventory):
    final = {first: endpoint(comparisons[f"{BUDGET}_{first}"]) for first in duration.PANELS
             if f"{BUDGET}_{first}" in comparisons}
    incomplete = bool(inventory["pending"] or inventory["unpaired"]
                      or any(r["status"] == "incomplete" for r in reports.values())
                      or len(final) != len(duration.PANELS))
    return dict(status="incomplete" if incomplete else reports[H7]["status"], final=final,
                development_benefit=None if incomplete else all(v["benefit"] for v in final.values()),
                final_panels_stable=None if incomplete else all(v["stable"] for v in final.values()))


def store(out, report, states, samples, evidence):
    text = json.dumps(report, allow_nan=False, indent=2)
    out.mkdir()
    for name, rows in (("states", states), ("training_pairs", samples), ("systems", evidence)):
        with (out/f"{name}.jsonl").open("x", encoding="utf8") as f:
            for row in rows:
                print(json.dumps(row, allow_nan=False), file=f)
    flat = []
    for entry in report["paired"].values():
        row = {k: entry[k] for k in ("first", "steps", "checkpoint")}
        for m in ("h6", "h7"):
            row.update({m+"_"+k: v for k, v in entry[m].items()})
        for group in ("all", "both_stable", "both_at_most_20"):
            data = entry[group]
            row[group+"_systems"] = data["systems"]
            row[group+"_improved"] = data.get("improved")
            for key in ("weighted", "median"):
                v = data.get(key, {})
                row[group+"_"+key+"_change"] = v.get("change")
                for label, bound in zip(("low", "high"), v.get("paired_95") or (None, None)):
                    row[group+"_"+key+"_"+label] = bound
        flat.append(row)
    if flat:
        with (out/"paired.csv").open("x", encoding="utf8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(flat[0]))
            writer.writeheader()
            writer.writerows(flat)
    (out/"report.json").write_text(text, encoding="utf8")


@torch.inference_mode()
def main():
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--through", type=int, required=True)
    cli.add_argument("--out", required=True)
    cli.add_argument("--draws", type=int, default=4000)
    args = cli.parse_args()
    out, n = folder(args.out), args.through
    require(not out.exists() and 1 <= n <= BUDGET and args.draws >= 1000, "new output and valid prefix required")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    started = time.perf_counter()
    meta, locked, proof = sources()
    groups, inventory_info = inventory(meta, locked, n)
    info, states, clocks, counts, forecasts, samples = training(n, {u for _, u in groups})
    panels, ext, comparisons, evidence = evaluation(groups, states, counts, forecasts, args.draws)
    reports = {}
    for m in METHODS:
        by_panel = {k: duration.analyze(k, p, clocks[m], args.draws) for k, p in panels[m].items()}
        reports[m] = dict(status=duration.decision(by_panel, info[m]), panels=by_panel)
    verdict = result(reports, comparisons, inventory_info)
    scripts = [Path(__file__), Path(__file__).with_name("learning_curves.py")]
    scripts.extend(Path(module.__file__) for module in (duration, history, field, shared, paired, compat,
                                                       compact, ensemble, admission_panels, ensemble_panels))
    report = dict(**verdict, options=vars(args), through=n, source=proof, training=info,
                  validation=inventory_info, external=ext, paired=comparisons, temporal=reports,
                  script_sha256={q.name: digest(q.read_bytes()) for q in scripts},
                  bootstrap_seed=duration.BOOTSTRAP_SEED, initial_dev_replays=sum(
                      r["checkpoint"] == 0 for r in evidence), paired_development_systems=len(evidence),
                  wall_before_export_s=time.perf_counter()-started, notes=[
        "Training u uses 2*(u-1) earlier independent systems. Dev u uses 2*u fit systems only.",
        "Opening recovered from the first exogenous CDF solely for independent verification.",
        "H6 rates replayed from observed prefixes. H7 reuses H6 except at t=0 with a nonempty fit sample.",
        "Common input and checkpoint hashes, ordered sampled cells and stored replay errors checked.",
        "No physical resimulation or independent regeneration of sampling uniforms or policy gradients.",
        "Paired change = H7/H6 minus one. Temporal change = later/earlier minus one.",
        "Pointwise 95% bootstrap resamples whole systems. Both-stable and both-at-most-20 are post hoc.",
        "All requests include settlement. Severe counts systems with a frame-end backlog over 10000.",
        "Long drain means over 900 s. Severe boundary counts are reported separately.",
        "Status uses H3 timing only. H7 endpoint benefit and final stability are separate.",
        "A single development seed cannot establish reliability, transfer or final project success."])
    store(out, report, states, samples, evidence)
    print(out, verdict["status"], len(groups), "paired panels", len(evidence), "system pairs")


if __name__ == "__main__":
    main()
