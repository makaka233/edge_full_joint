"""Offline COMPACT audit, always run from the project root.

python -B -m research.REBUILD192.compact_audit --through 48 --out compact_review_0048
--interface-check --through 2 checks only the isolated seed 192993 smoke run.
No training, forward simulation, checkpoint mutation or Git checkout.
"""
import argparse
import csv
import io
import json
import math
import os
from pathlib import Path
import subprocess
import time

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
import torch
from . import compact_panels, ensemble_panels, ensemble_audit as ensemble
from . import duration, field_audit as field, h6_audit as history
from . import paired_runs, shared_audit as shared, compatibility as compat
from .paired_runs import digest, folder, read, require
from training.agent192 import ContextActor, Forecast
from training.linear192 import LinearActor


FULL, LINEAR, CHECK = "h6_joint", "h6_linear", "compact_check"
SEED, CHECK_SEED, BUDGET, BOOT = 192941, 192993, 1536, 4000
LOCK = "d76613cdffb08c13d3076f808d105696aacda970"
MANIFEST = "877254698319d946f30492648ecb46b2462e9f0771c51f928ffc1f6d38bafe96"
ENTRY = "36ba9c9ffef0ff2543898cf73eff40d1f38c3c16bc7678c3f469ff6d85b850c9"
EXTRA = ("compact", "crosscheck", "dependence", "dispatch", "impact")
SHORT, LONG = (0, 48, 256, 512, 1000, 1280, 1536), (512, 1000, 1536)
GRID = {(first, u) for first in (0, 24, 36) for u in (LONG if first == 36 else SHORT)}


def fit_command(name):
    if name == FULL:
        return ["study192", "ensemble", "learn", "--run", FULL, "--seed", str(SEED),
                "--steps", "12", "--pairs", "2", "--updates", "1536", "--workers", "4"]
    require(name in (CHECK, LINEAR), "bad training source")
    seed, updates, workers = (CHECK_SEED, 2, 2) if name == CHECK else (SEED, BUDGET, 4)
    return ["study192", "compact", "learn", "--run", name, "--seed", str(seed),
            "--updates", str(updates), "--pairs", "2", "--steps", "12", "--workers", str(workers)]


def version(full, launch, locked, compact):
    """All sealed sources must match the corresponding Git blobs, including added CLI files."""
    proof = ensemble.verify_version({FULL: full}, FULL, launch)
    revision = launch["revision"]
    files = launch["hashes"]
    if compact or "compact192.py" in files:
        require(all(files.get(k) == h for k, h in locked.items())
                and proof["added_commands"][-len(EXTRA):] == list(EXTRA),
                "changed compact implementation or reordered original dispatch")
        subprocess.run(["git", "--no-replace-objects", "merge-base", "--is-ancestor", LOCK, revision],
                       cwd=compat.ROOT, check=True)
    return proof


def sources(names):
    full = read(folder(FULL)/"run.json")
    require(full["argv"][1:] == fit_command(FULL), "unexpected H6 training command")
    original = history.source(full)
    keys = tuple(sorted(set(full["hashes"]) | {k+"192.py" for k in EXTRA}))
    entry, locked = duration.field_blobs(LOCK, keys)
    require(digest(entry) == ENTRY and digest(compat.canonical(locked)) == MANIFEST
            and all(locked.get(k) == h for k, h in full["hashes"].items()),
            "unrecognized compact anchor")
    for f in ("linear192.py", "agent192.py", "forecast192.py", "compact192.py", "ensemble192.py"):
        require(digest((compat.ROOT/"training"/f).read_bytes()) == locked[f], "local source mismatch "+f)
    proof = dict(anchor=LOCK, anchor_manifest=MANIFEST, anchor_dispatcher=ENTRY, h6=original, runs={})
    for m in names:
        p = folder(m)/"run.json"
        info = read(p)
        require(info["argv"][1:] == fit_command(m), f"unregistered command {m}")
        proof["runs"][m] = dict(command=info["argv"][1:], run_sha256=digest(p.read_bytes()),
                                **version(full, info, locked, m != FULL))
    return full, locked, proof


def jobs(n, interface):
    if interface:
        require(n == 2, "check is a separate two-update interface test")
        argv = ["study192", "compact", "validate", "--run", "compact_check_eval", "--source",
                CHECK, "--first", "86", "--systems", "2", "--steps", "12", "--workers", "2",
                "--at", "0", "2"]
        return [dict(src=CHECK, name="compact_check_eval", first=86, systems=2, steps=12,
                     at=[0, 2], update=2, cmd=[None]*4+argv)]
    plans = list(compact_panels.plan())
    reference = {(j["first"], j["update"]): j for j in ensemble_panels.plan()}
    grid = [(j["first"], u) for j in plans for u in j["at"]]
    require(len(grid) == len(GRID) and set(grid) == GRID, "registered control grid changed")
    due = []
    for j in plans:
        first, u = j["first"], j["update"]
        ref = reference[first, u]
        size, steps, _ = duration.PANELS[first]
        for item, src, stem in ((j, LINEAR, "compact"), (ref, FULL, "h6")):
            expected = ([0, 48] if src == LINEAR else [0, 8, 24, 48]) if u == 48 else (
                [992, 1000] if src == FULL and u == 1000 and steps == 12 else [u])
            require((item["name"], item["src"], item["systems"], item["steps"], item["at"]) ==
                    (f"{stem}_dev_{first}_{u}", src, size, steps, expected), "wrong panel plan")
            if u <= n:
                due.append(item)
    return due


def directory(job, full, locked):
    name, m, first = job["name"], job["src"], job["first"]
    path = folder(name)
    meta, hashes, summary = [read(path/f"{k}.json") for k in ("run", "sources", "summary")]
    require(meta["argv"][1:] == job["cmd"][4:], "wrong evaluation flags "+name)
    train = read(folder(m)/"run.json")
    require(train["argv"][1:] == fit_command(m) and train["dll"] == meta["dll"]
            and all(meta["hashes"].get(k) == v for k, v in train["hashes"].items()),
            "evaluator changed an original training source "+name)
    proof = version(full, meta, locked, m != FULL)
    labels = {f"{m}-{u}-base" for u in job["at"]}
    require(labels == hashes.keys() == summary["results"].keys(), "checkpoint inventory "+name)
    for u in job["at"]:
        require(hashes[f"{m}-{u}-base"] == digest((folder(m)/f"w{u:05d}.pt").read_bytes()),
                f"checkpoint SHA mismatch {name} {u}")
    indices = range(first, first+job["systems"])
    require({p.name for p in path.glob("*.npz")} == {f"{i}_{l}_0.npz" for i in indices for l in labels}
            and {p.name for p in path.glob("*.json") if p.stem.isdecimal()} == {f"{i}.json" for i in indices},
            "missing system or extra arm "+name)
    docs = {i: read(path/f"{i}.json") for i in indices}
    require(all(doc.keys() == labels and all(type(v) is list and len(v) == 1 for v in doc.values())
                for doc in docs.values()), "unexpected variants or arms "+name)
    provenance = dict(version=proof, argv=meta["argv"][1:], sources=hashes,
                      wall_s=summary["wall"], run_sha256=digest((path/"run.json").read_bytes()),
                      summary_sha256=digest((path/"summary.json").read_bytes()))
    return dict(source=m, first=first, path=path, steps=job["steps"], docs=docs, hashes=hashes,
                summary=summary["results"], provenance=provenance)


def inventory(n, interface, full, locked):
    slots, pending, provenance = {}, [], {}
    for job in jobs(n, interface):
        root = folder(job["name"])
        if not (root/"summary.json").is_file():
            pending.append(job["name"])
            continue
        doc = directory(job, full, locked)
        provenance[job["name"]] = doc["provenance"]
        for u in job["at"]:
            point = job["first"], u
            if interface or point in GRID:
                pair = slots.setdefault(point, {})
                require(job["src"] not in pair, "repeated evaluator")
                pair[job["src"]] = doc
    return slots, dict(pending=pending, completed=provenance)


def initial(name, seed):
    """Reconstruct only fresh random variables. No parameter update is performed."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        actor = (ContextActor if name == FULL else LinearActor)().state_dict()
        torch.manual_seed(history.address("fit", seed, "forecast"))
        model = Forecast()
        opt = torch.optim.AdamW(model.parameters(), lr=.008, weight_decay=0.).state_dict()
        return dict(actor=actor, forecast=model.state_dict(), optimizer=opt, rng=torch.get_rng_state())


def geometry(actual, fresh, where):
    require(list(actual) == list(fresh) and all(actual[k].shape == v.shape and actual[k].dtype == v.dtype
            for k, v in fresh.items()), "tensor layout mismatch "+where)


def optimizer(opt, fresh, u):
    require(set(opt) == {"param_groups", "state"}
            and opt["param_groups"] == fresh["optimizer"]["param_groups"],
            "different forecast optimizer settings")
    params = list(fresh["forecast"].values())
    require(set(opt["state"]) == (set(range(len(params))) if u else set()), "bad optimizer slots")
    for i, value in opt["state"].items():
        require(set(value) == {"step", "exp_avg", "exp_avg_sq"}
                and value["step"].ndim == 0 and value["step"].item() == 4*u
                and all(value[k].shape == params[i].shape and value[k].dtype == params[i].dtype
                        for k in ("exp_avg", "exp_avg_sq"))
                and (value["exp_avg_sq"] >= 0).all().item(), "wrong AdamW history or update count")


def state(run, seed, u, prior, observed, fresh, moments):
    name = run["path"].name
    raw = (run["path"]/f"w{u:05d}.pt").read_bytes()
    data = torch.load(io.BytesIO(raw), weights_only=True, map_location="cpu")
    require(data.pop("variant") == ("H6" if name == FULL else "H6_linear")
            and (data["seed"], data["update"]) == (seed, u), "wrong checkpoint variant, seed or step")
    counts = data.pop("counts")
    require(counts.dtype == torch.int64 and counts.shape == (2*u, 8), "bad count history layout")
    np.testing.assert_array_equal(counts.numpy(), observed)
    fields, error = field.state_fields(data, field.H5)
    for k in ("actor", "forecast"):
        geometry(data[k], fresh[k], k)
    require(torch.equal(data["torch_rng"], fresh["rng"]), "global RNG changed")
    optimizer(data["optimizer"], fresh, u)
    actor = torch.cat([p.flatten() for p in data["actor"].values()])
    require(actor.numel() == (3387 if name == FULL else 30), "unexpected policy size")
    change = 0.
    if u:
        change = float((actor-prior).norm())
        require(change > 0 and math.isclose(change, run["updates"][u-1]["delta"], abs_tol=1.e-12),
                "wrong actor displacement")
    else:
        require(all(fields[k] == shared.tensor_sha(fresh[k]) for k in ("actor", "forecast", "optimizer"))
                and all(not torch.count_nonzero(t) for t in data["response"].values()),
                "checkpoint is not the expected random initialization")
    response = data["response"]
    for k, v in moments.items():
        np.testing.assert_allclose(response[k].numpy(), v, atol=1.e-10, rtol=2.e-12,
                                   err_msg=f"metered response mismatch {name} {u} {k}")
    lhs = (moments["gram"]+.002*np.eye(32)) @ response["coef"].numpy()[..., None]
    np.testing.assert_allclose(lhs[..., 0], moments["rhs"], atol=1.e-7, rtol=1.e-9)
    item = dict(sha256=digest(raw), fields=fields, actor_delta=change, table_error=error,
                params=actor.numel(), optimizer_steps=4*u)
    return item, actor, data["forecast"]


def accumulate(moments, a, nodes):
    """Audit the two sufficient statistics of the response table. Never fit a model."""
    for x, y in zip(a["measured"], a["exposure"], strict=True):
        for i, part in enumerate((slice(0, nodes), slice(nodes, None))):
            z = x[part]
            features = np.maximum(0., (z/(1+z))[:, None]-np.arange(32)/32.)
            moments["gram"][i] += features.T @ features
            moments["rhs"][i] += features.T @ np.log1p(y[:len(x)][part]/7200.)


def episode(path, row, counts):
    compat.canonical(row)
    a = history.tape(path, row, counts)
    require(all(v.dtype.kind in "iuf" and np.isfinite(v).all() for v in a.values()),
            "nonfinite evidence "+str(path))
    frames = a["frames"]
    np.testing.assert_array_equal(frames[:-1, 4], frames[:-1, 23])
    np.testing.assert_array_equal(frames[:, 18], 900*np.arange(1, len(frames)+1))
    require(a["x"].dtype == np.uint8 and a["x"].sum()/row["steps"] == row["copies"]
            and a["offered"].shape == (row["steps"], 3, len(a["resources"]))
            and a["exposure"].shape == (row["steps"], len(a["resources"])+1)
            and type(row["hash"]) is int and row["raw_return"] == -row["delay"]
            and math.isclose(a["exposure"][:, -1].sum(), row["startup"]*row["requests"],
                             rel_tol=1.e-8, abs_tol=1.e-8), "inconsistent action or clock")
    external = history.identity(row, a)
    external.update(seed=row["seed"], steps=row["steps"], nodes=row["nodes"], split=row["split"])
    evidence = dict(integration=history.market_check(a, row, counts), external=external,
                    rates_sha256=digest(a["rates"].tobytes()))
    return a, evidence


def training_pair(runs, u, pair, counts, net, moments):
    sources, original = {}, None
    offset = 4*(u-1)+pair*2
    for run in runs:
        m = run["path"].name
        cases, cost, peak = [], [], []
        for arm, row in enumerate(run["episodes"][offset:offset+2]):
            path = run["path"]/f"e{u:05d}_{row['index']}_{arm}.npz"
            a, ev = episode(path, row, counts)
            if original is None:
                original = ev
                history.replay_rates(net, a)
                incoming = a["history"][:8].sum((0, 1), dtype=np.int64)
            require(ev == original, f"unpaired inputs {u} {pair} {m} {arm}")
            accumulate(moments[m], a, row["nodes"])
            cost.append(a["exposure"].sum(1))
            peak.append(a["frames"][:, 4].reshape(-1, 8).max(1))
            cases.append(dict(tape_sha256=digest(path.read_bytes()), x_sha256=digest(a["x"].tobytes()),
                              path_sha256=digest(a["paths"].tobytes()), arm=arm,
                              delay=row["delay"], backlog=row["backlog"]))
        log = run["updates"][u-1]["pair"][pair]
        gap = (cost[0]-cost[1])[::-1].cumsum()[::-1]
        np.testing.assert_array_equal(-np.diff(np.r_[gap, 0]), log["source_area_gap"])
        np.testing.assert_array_equal(np.maximum(*peak) > 10000, log["severe"])
        sources[m] = cases
    return incoming, dict(update=u, pair=pair, sources=sources, **original)


def training(names, n, requested, seed, budget):
    runs = [history.prefix(folder(m), n, seed, budget) for m in names]
    info, initial_states, moments = {}, {}, {}
    for m, run in zip(names, runs, strict=True):
        require(all(r["seed"] == seed and r["steps"] == 12 for r in run["episodes"]),
                "wrong fit seed or horizon")
        done = n == budget and (run["path"]/"summary.json").is_file()
        if done:
            for k, filename in (("update_sha", "updates.jsonl"), ("episode_sha", "episodes.jsonl")):
                require(digest((run["path"]/filename).read_bytes()) == run["info"][k], "extra rows")
        records, updates = run["episodes"], run["updates"]
        info[m] = dict(**run["info"], complete=done, updates=n, episodes=n*4, deployments=n*48,
                       forecast_steps=n*4, systems=n*2, seconds=updates[-1]["cumulative"],
                       mean_s=math.fsum(r["total"] for r in records)/run["info"]["requests"],
                       severe=sum(r["backlog"] > 10000 for r in records),
                       actor_path_length=math.fsum(r["delta"] for r in updates))
        initial_states[m] = initial(m, seed)
        moments[m] = dict(gram=np.zeros((2, 32, 32)), rhs=np.zeros((2, 32)))
    counts = np.empty((2*n, 8), np.int64)
    states, samples, previous, forecasts = [], [], {}, {}
    net = Forecast().eval()
    for u in range(n+1):
        if u:
            start = 2*(u-1)
            # Both pairs must use only counts published *before* the batch.
            for pair in (0, 1):
                new, audit = training_pair(runs, u, pair, counts[:start], net, moments)
                counts[start+pair] = new
                samples.append(audit)
            require(len({(r["updates"][u-1]["rates"], r["updates"][u-1]["demand_loss"])
                         for r in runs}) == 1, "demand metrics differ")
        row = dict(update=u, counts_sha256=digest(counts[:2*u].tobytes()))
        for run in runs:
            m = run["path"].name
            row[m], previous[m], f = state(run, seed, u, previous.get(m), counts[:2*u],
                                            initial_states[m], moments[m])
        for k in ("forecast", "optimizer", "torch_rng", "seed", "update"):
            require(len({row[m]["fields"][k] for m in names}) == 1, f"different {k} at {u}")
        net.load_state_dict(f)
        if u in requested:
            forecasts[u] = f
        states.append(row)
    return info, states, samples, forecasts, counts


def development(doc, u, states, counts, net, externals, evidence):
    m, path, steps = doc["source"], doc["path"], doc["steps"]
    label = f"{m}-{u}-base"
    require(doc["hashes"][label] == states[u][m]["sha256"], "wrong evaluation checkpoint")
    entries = []
    hist = np.zeros(32768, np.int64)
    for i, ledger in doc["docs"].items():
        row, = ledger[label]
        require((row["index"], row["split"], row["seed"], row["steps"], row["arm"], row["update"])
                == (i, "dev", history.address("dev", i, "eval"), steps, 0, None),
                "wrong evaluation system, seed, or arm")
        file = path/f"{i}_{label}_0.npz"
        a, ev = episode(file, row, counts[:2*u])
        require(externals.setdefault(i, ev["external"]) == ev["external"],
                "external inputs changed across checkpoints")
        item = evidence.setdefault((u, i), dict(first=doc["first"], index=i, checkpoint=u, steps=steps))
        require(item.setdefault("inputs", ev) == ev, "different demand, history, or scenario samples")
        require(m not in item, "repeated assessment")
        history.replay_rates(net, a)
        _, metrics, (idx, mass) = paired_runs.system([row], [file])
        hist[idx] += mass
        f = a["frames"][:8]
        entry = dict(**metrics, index=i, copies=row["copies"], requests=row["requests"],
                     cold_peak=int(f[:, 4].max()), cold_severe=int(f[:, 4].max() > 10000),
                     cold_area=float(f[:, 3].sum()), cold_requests=int(f[:, 0].sum()))
        item[m] = dict(metrics=entry, tape_sha256=digest(file.read_bytes()),
                       ledger_sha256=digest(compat.row_bytes(row)),
                       arrays={k: digest(a[k].tobytes()) for k in ("x", "paths", "logp", "frames")})
        entries.append(entry)
    return ensemble.panel_point(doc, u, entries, hist)


def initial_gap(base, now):
    """Difference of two physical delay gaps in seconds on the same dev systems."""
    before, after = ([point[k]["rows"] for k in (LINEAR, FULL)] for point in (base, now))
    ids = [[(r["index"], r["requests"]) for r in rows] for rows in before+after]
    require(all(x == ids[0] for x in ids), "cross-time pairing failure")
    weights = np.array([r["requests"] for r in before[0]])
    def gap(pair):
        return np.array([b["total"]-a["total"] for a, b in zip(*pair, strict=True)])
    start, final = gap(before), gap(after)
    delta = final-start
    idx = np.random.default_rng(duration.BOOTSTRAP_SEED).integers(len(delta), size=(BOOT, len(delta)))
    dist = delta[idx].sum(1)/weights[idx].sum(1)
    return dict(start_s=float(start.sum()/weights.sum()), later_s=float(final.sum()/weights.sum()),
                change_s=float(delta.sum()/weights.sum()), paired_95_s=np.quantile(dist, [.025, .975]).tolist(),
                narrowed_or_extended_lead=int((delta < 0).sum()))


def sufficient(result):
    """A pointwise interval ending at zero is not a positive effect."""
    return result["systems"] > 1 and all(result[k]["paired_95"] is not None
            and result[k]["paired_95"][1] < 0 for k in ("weighted", "median"))


def compare(point):
    a, b = point[LINEAR]["rows"], point[FULL]["rows"]
    contrasts = duration.contrast(a, b, BOOT)
    risk = ensemble.risks(a, b, BOOT)
    for rec in risk.values():
        rec[LINEAR] = rec.pop("h5")
        rec[FULL] = rec.pop("h6")
    items = []
    for x, y in zip(a, b, strict=True):
        items.append(dict(index=x["index"], linear_s=x["delay"], full_s=y["delay"],
                          change_s=y["delay"]-x["delay"], area_gap=y["total"]-x["total"],
                          full_slower=y["delay"] > x["delay"], slower_or_tied=y["delay"] >= x["delay"],
                          severe_linear=x["severe"], severe_full=y["severe"],
                          drain_linear=x["drain_s"], drain_full=y["drain_s"],
                          new_severe=bool(y["severe"] and not x["severe"]),
                          new_long_drain=bool(y["drain_s"] > 900 >= x["drain_s"])))
    total = math.fsum(r["total"] for r in a)
    after = math.fsum(r["total"] for r in b)
    leave_out = {x["index"]: (after-y["total"])/(total-x["total"])-1 for x, y in zip(a, b)}
    r = contrasts["all"]
    criteria = dict(at_least_ten_percent=all(r[k]["change"] <= -.1+1.e-14 for k in ("weighted", "median")),
                    majority=2*r["improved"] > r["systems"],
                    nonincreasing_risk=all(risk[k]["delta"] <= 0 for k in ("severe", "long_drain")),
                    all_positive_evidence=sufficient(r), stable_positive_evidence=sufficient(contrasts["both_stable"]),
                    both_reliably_served=all(x["stable"] for x in a+b))
    return dict(**{m: point[m]["stats"] for m in (LINEAR, FULL)}, risk=risk, criteria=criteria,
                systems=items, full_slower=[x["index"] for x in items if x["full_slower"]],
                lost_reliability=[x["index"] for x in items if x["new_severe"] or x["new_long_drain"]],
                leave_one_out_weighted=leave_out, **contrasts)


def evaluation(slots, states, counts, forecasts, names):
    external, evidence, paired, singles, points = {}, {}, {}, {}, {}
    changes, initial, previous = {}, {}, {}
    net = Forecast().eval()
    for (first, u), docs in sorted(slots.items()):
        net.load_state_dict(forecasts[u])
        key = f"{first}_{u}"
        cases = {m: development(doc, u, states, counts, net, external, evidence)
                 for m, doc in docs.items()}
        singles[key] = {m: point["stats"] for m, point in cases.items()}
        if names != (LINEAR, FULL) or set(cases) != set(names):
            continue
        points[first, u] = cases
        result = compare(cases)
        result.update(first=first, checkpoint=u, steps=duration.PANELS[first][1])
        result["identical_systems"] = {
            k: sum(evidence[u, r["index"]][LINEAR]["arrays"][k] == evidence[u, r["index"]][FULL]["arrays"][k]
                   for r in cases[LINEAR]["rows"]) for k in ("x", "paths", "logp", "frames")}
        if u == (512 if first == 36 else 0):
            initial[first] = u
        if first in initial:
            baseline = points[first, initial[first]]
            result["relative_to_first_panel"] = dict(checkpoint=initial[first], **initial_gap(baseline, cases))
        if first in previous:
            prior = previous[first]
            baseline = points[first, prior]
            changes[key] = dict(previous_checkpoint=prior, **{
                m: duration.contrast(baseline[m]["rows"], cases[m]["rows"], BOOT) for m in names})
        previous[first] = u
        paired[key] = result
    return dict(single=singles, paired=paired, paired_changes=changes, external=external), list(evidence.values())


def decision(n, training_info, paired):
    missing = sorted(f"{i}_{u}" for i, u in GRID if f"{i}_{u}" not in paired)
    endpoints = {i: paired[f"{i}_{BUDGET}"]["criteria"] for i in (0, 24, 36) if f"{i}_{BUDGET}" in paired}
    if n != BUDGET or missing or not all(training_info[m]["complete"] for m in (FULL, LINEAR)):
        status = "incomplete"
    elif not all(c[k] for c in endpoints.values() for k in
                 ("at_least_ten_percent", "majority", "nonincreasing_risk")):
        status = "endpoint_not_met"
    elif not all(c["both_reliably_served"] for c in endpoints.values()):
        status = "reliability_not_established"
    elif not all(c["all_positive_evidence"] and c["stable_positive_evidence"] for c in endpoints.values()):
        status = "uncertain"
    else:
        status = "positive_development_contrast_only"
    return dict(status=status, missing_pairs=missing, endpoints=endpoints)


@torch.inference_mode()
def audit(n, interface=False):
    require(1 <= n <= BUDGET and (not interface or n == 2), "invalid prefix or interface budget")
    names = (CHECK,) if interface else (LINEAR, FULL)
    seed, budget = (CHECK_SEED, 2) if interface else (SEED, BUDGET)
    start = time.perf_counter()
    full, locked, provenance = sources(names)
    slots, inventory_info = inventory(n, interface, full, locked)
    train, states, samples, forecasts, counts = training(names, n, {u for _, u in slots}, seed, budget)
    panels, evidence = evaluation(slots, states, counts, forecasts, names)
    if interface:
        require(train[CHECK]["complete"] and not panels["paired"]
                and set(slots) == {(86, 0), (86, 2)} and len(evidence) == 4, "incomplete interface evidence")
        result = dict(status="interface_only")
    else:
        result = decision(n, train, panels["paired"])
    here = Path(__file__)
    scripts = [here, here.with_name("COMPACT.md"), here.with_name("learning_curves.py"),
               *[Path(x.__file__) for x in (ensemble, duration, field, history, shared, compat,
                                              paired_runs, compact_panels, ensemble_panels)]]
    report = dict(**result, through=n, seed=seed, budget_per_policy=budget,
                  bootstrap_draws=BOOT, bootstrap_seed=duration.BOOTSTRAP_SEED,
                  source=provenance, training=train, validation=inventory_info, **panels,
                  script_sha256={p.name: digest(p.read_bytes()) for p in scripts},
                  wall_before_export_s=time.perf_counter()-start, notes=[
        "Only matched, completed panels on the registered grid enter paired results.",
        "Relative change = full / linear - 1. Negative favours full. Relative-to-first is a gap in seconds.",
        "First 28-day comparison starts at 512, without an initial 28-day checkpoint.",
        "Both stable means no boundary above 10000 and natural drain <=900 s. Strict uses peaks <=20.",
        "Stable and strict subsets are post-outcome diagnostics. All failures remain in the primary totals.",
        "Bootstrap units are entire matched systems. Intervals are pointwise, not simultaneous.",
        "Identical demand learner and integrals permit different deployments, occupancy tables and internal states.",
        "Sampled probabilities are checked via recorded replay diagnostics. No physical engine is run here.",
        "These development data cannot certify independent learning over seeds, blind tests, or project completion."])
    return report, states, samples, evidence


def store(out, report, states, samples, evidence):
    contents = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2)
    out.mkdir()
    for name, records in (("states", states), ("training_pairs", samples), ("systems", evidence)):
        with (out/f"{name}.jsonl").open("x", encoding="utf8") as f:
            for row in records:
                print(json.dumps(row, allow_nan=False), file=f)
    rows = []
    for point in report["paired"].values():
        row = {k: point[k] for k in ("first", "steps", "checkpoint")}
        for m in (LINEAR, FULL):
            row.update({m+"_"+k: v for k, v in point[m].items()})
        for group in ("all", "both_stable", "both_at_most_20"):
            r = point[group]
            row[group+"_systems"] = r["systems"]
            row[group+"_improved"] = r.get("improved")
            for metric in ("weighted", "median"):
                v = r.get(metric, {})
                row[group+"_"+metric] = v.get("change")
                row[group+"_"+metric+"_low"], row[group+"_"+metric+"_high"] = v.get("paired_95") or (None, None)
        rows.append(row)
    if rows:
        with (out/"paired.csv").open("x", encoding="utf8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    (out/"report.json").write_text(contents, encoding="utf8")


def main():
    cli = argparse.ArgumentParser(allow_abbrev=False, description=__doc__)
    cli.add_argument("--through", type=int, required=True)
    cli.add_argument("--out", required=True)
    cli.add_argument("--interface-check", action="store_true")
    args = cli.parse_args()
    out = folder(args.out)
    require(not out.exists(), "new output directory required")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    report, *records = audit(args.through, args.interface_check)
    store(out, report, *records)
    print(out.name, report["status"], "paired", len(report["paired"]), "through", args.through)


if __name__ == "__main__":
    main()
