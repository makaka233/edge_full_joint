"""Offline paired H9/H8 review. No simulation, policy updates or candidate selection.

python -B -m research.REBUILD192.group_audit --through 48 --out group_review_0048
"""
import argparse
import csv
import io
import json
import math
from pathlib import Path
import time

# balanced_audit sets the four numerical library thread caps before importing torch.
from . import balanced_audit as base, balanced_panels, group_panels, repeat_check
from . import admission_audit as prior, duration, ensemble_audit as ensemble
from . import compact_audit as compact, h6_audit as history, field_audit as field
from . import compatibility as compat, paired_runs as paired, shared_audit as shared
from .paired_runs import digest, folder, require
import numpy as np
import torch


H8, H9 = METHODS = (base.H8, group_panels.SOURCE)
SEED, BUDGET = base.SEED, base.BUDGET
# The older two-arm readers key their before/after slots by method. These aliases
# are local to calls into those readers. Paths, labels and variants are never aliased.
SLOT = dict(zip(METHODS, base.METHODS, strict=True))


def slots(values):
    return {SLOT[m]: values[m] for m in METHODS}


def restore(row):
    row["methods"] = {m: row["methods"][SLOT[m]] for m in METHODS}
    return row


def anchor(meta):
    root = meta[history.H6]
    frozen, _ = duration.field_blobs(root["revision"], ())
    entry, _ = duration.field_blobs(group_panels.LOCK, ())
    extra = ensemble.isolated_additions(frozen, entry, history.H6)
    require(extra[0] == "groupmass" and "category" in extra, "incomplete H9 dispatcher")
    names = set(meta[H8]["hashes"]) | {name+"192.py" for name in extra}
    _, files = duration.field_blobs(group_panels.LOCK, tuple(sorted(names)))
    require(all(files[k] == v for k, v in meta[H8]["hashes"].items()), "changed H8 dependency")
    return dict(revision=group_panels.LOCK, entry=digest(entry), files=files, commands=extra)


def check_version(proof, files, baseline):
    commands = baseline["commands"]
    require(proof["added_commands"][-len(commands):] == commands
            and all(files.get(k) == v for k, v in baseline["files"].items()),
            "changed H9 module, dependency or dispatcher")


def sources():
    meta, locked, old, previous = base.sources()
    meta[H9], stamp = group_panels.training_source()
    new = anchor(meta)
    version = prior.version(meta, locked, H9, meta[H9])
    check_version(version, meta[H9]["hashes"], new)
    proof = dict(anchor=new, prior_chain=previous, run=dict(command=meta[H9]["argv"][1:],
                 run_sha256=stamp, hashes=meta[H9]["hashes"], version=version))
    return meta, locked, {H8: old, H9: new}, proof


def jobs(n):
    old = (job for job in base.jobs(BUDGET) if job["src"] == H8)
    for a, b in zip(old, group_panels.plan(), strict=True):
        require(all(a[k] == b[k] for k in ("first", "systems", "steps", "update", "at"))
                and b["src"] == H9 and b["name"] == f"group_dev_{b['first']}_{b['update']}"
                and b["cmd"][4:7] == ["study192", "groupmass", "validate"], "mismatched H9 grid")
        if min(a["at"]) <= n:
            yield a
            yield b


def inventory(meta, locked, baseline, n):
    groups, origins, pending = {}, {}, []
    for job in jobs(n):
        name, m = job["name"], job["src"]
        if not (folder(name)/"summary.json").is_file():
            pending.append(name)
            continue
        doc = repeat_check.registered_directory(job, meta, locked)
        proof = doc["provenance"]["version"]
        files = {**meta[history.H6]["hashes"], **proof["added_files"]}
        if m == H8:
            base.check_version(proof, files, baseline[m])
            if name == repeat_check.ORIGINAL:
                require(doc["path"].name == repeat_check.REPEAT and "repeated" in doc["provenance"],
                        "missing H8 day-28 repeat proof")
        else:
            check_version(proof, files, baseline[m])
        origins[name] = doc["provenance"]
        for u in job["at"]:
            if u <= n:
                groups.setdefault((job["first"], u), {})[m] = doc
    complete = {k: v for k, v in groups.items() if set(v) == set(METHODS)}
    unpaired = [dict(first=k[0], checkpoint=k[1], missing=sorted(set(METHODS)-set(v)))
                for k, v in groups.items() if k not in complete]
    return complete, dict(origins=origins, pending=pending, unpaired=unpaired)


def state(run, u, previous, population, observed, fresh, moments):
    m = run["path"].name
    raw = (run["path"]/f"w{u:05d}.pt").read_bytes()
    data = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    require((data.pop("variant"), data["seed"], data["update"]) == ({H8: "H8", H9: "H9"}[m], SEED, u),
            "wrong method, seed or checkpoint")
    for key, expected in (("population", population), ("counts", observed)):
        require(len(expected) == 2*u, "future observation")
        np.testing.assert_array_equal(data.pop(key).numpy(), expected, strict=True)
    fields, err = field.state_fields(data, field.H5)
    for k in ("actor", "forecast"):
        compact.geometry(data[k], fresh[k], k)
    require(torch.equal(data["torch_rng"], fresh["rng"]), "global RNG changed")
    compact.optimizer(data["optimizer"], fresh, u)
    actor = torch.cat([p.flatten() for p in data["actor"].values()])
    require(actor.numel() == 3387, "unexpected actor size")
    delta = 0.
    if u:
        delta = float((actor-previous).norm())
        require(math.isclose(delta, run["updates"][u-1]["delta"], abs_tol=1.e-12), "wrong step norm")
    else:
        require(all(fields[k] == shared.tensor_sha(fresh[k]) for k in ("actor", "forecast", "optimizer"))
                and all(not torch.count_nonzero(t) for t in data["response"].values()),
                "not a fresh random initialization")
    for k, target in moments.items():
        np.testing.assert_allclose(data["response"][k].numpy(), target, atol=1.e-10, rtol=2.e-12)
    lhs = (moments["gram"]+.002*np.eye(32)) @ data["response"]["coef"].numpy()[..., None]
    np.testing.assert_allclose(lhs[..., 0], moments["rhs"], atol=1.e-7, rtol=1.e-9)
    return (dict(sha256=digest(raw), fields=fields, actor_delta=delta, table_error=err,
                 optimizer_steps=4*u), actor, data["forecast"])


def compare_fields(before, after, u):
    require(before.keys() == after.keys(), "checkpoint schemas differ")
    diff = sorted(k for k in before if before[k] != after[k])
    require(all((u >= 1 and k == "actor") or (u >= 2 and k.startswith("response.")) for k in diff),
            f"unpaired checkpoint at {u}")
    return diff


def training(n, requested):
    runs = {m: field.prefix(folder(m), n) for m in METHODS}
    first = base.first_update(*(runs[m]["updates"][0] for m in METHODS))
    info, moments = {}, {}
    for m, run in runs.items():
        if run["info"]["summary"] is not None:
            for k in ("update", "episode"):
                require(digest((run["path"]/(k+"s.jsonl")).read_bytes()) == run["info"][k+"_prefix_sha256"],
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
    net, fresh = history.Forecast().eval(), compact.initial(history.H6, SEED)
    states, previous, forecasts, samples = [], {}, {}, []
    seen, beta = set(), None
    clocks = {m: [0] for m in METHODS}
    for u in range(n+1):
        if u:
            batch = base.append_batch(slots(runs), u, pop, counts, beta, net, slots(moments), seen)
            if u == 1:
                initial_checks = base.initial_summary(batch)
            samples.extend(restore(r) for r in batch)
        observed, population = counts[:2*u], pop[:2*u]
        beta = prior.coefficients(population, observed)
        row = dict(update=u, observations=2*u, counts_sha256=digest(observed.tobytes()),
                   population_sha256=digest(population.tobytes()), beta=None if beta is None else beta.tolist())
        for m in METHODS:
            record, actor, forecast = state(runs[m], u, previous.get(m), population, observed, fresh, moments[m])
            row[m], previous[m] = record, actor
            if u:
                clocks[m].append(clocks[m][-1]+int(record["actor_delta"] > 0))
            if m == H8:
                net.load_state_dict(forecast)
                if u in requested:
                    forecasts[u] = forecast, beta
        row["different_fields"] = compare_fields(row[H8]["fields"], row[H9]["fields"], u)
        if u == 0:
            initial = previous[H8].clone()
        if u == 1:
            step = base.first_step(initial, slots(previous))
            step["h9_norm"] = step.pop("h8_norm")
            step["h8_norm"] = step.pop("h7_norm")
            first["step"] = step
            row["first_update"] = first
        row["actor_distance"] = float((previous[H8]-previous[H9]).norm())
        states.append(row)
    return info, states, clocks, counts, forecasts, samples, initial_checks


def panel_system(sample, doc, m, u, i, steps, hist, checkpoint):
    label = f"{m}-{u}-base"
    require(doc["source"] == m and doc["hashes"][label] == checkpoint, "changed checkpoint")
    row, = doc["docs"][i][label]
    require((row["split"], row["index"], row["seed"], row["arm"], row["steps"], row["update"]) ==
            ("dev", i, history.address("dev", i, "eval"), 0, steps, None), "wrong dev key")
    path = doc["path"]/f"{i}_{label}_0.npz"
    f = sample.check(SLOT[m], path, row)["frames"]
    _, values, (bins, mass) = paired.system([row], [path])
    hist[bins] += mass
    item = dict(index=i, requests=row["requests"], copies=row["copies"],
                cold_peak=int(f[:8, 4].max()), cold_severe=int(f[:8, 4].max() > 10000),
                cold_requests=int(f[:8, 0].sum()), cold_area=float(f[:8, 3].sum()),
                severe_frames=int((f[:, 4] > 10000).sum()), **values)
    sample.info["methods"][SLOT[m]]["metrics"] = item
    return item


def risks(a, b, draws):
    values = ensemble.risks(a, b, draws)
    for risk in values.values():
        risk["h8"], risk["h9"] = risk.pop("h5"), risk.pop("h6")
    return values


def evaluation(groups, states, counts, forecasts, draws):
    panels = {m: {k: {} for k in duration.PANELS} for m in METHODS}
    identities, comparisons, evidence = {}, {}, []
    net = history.Forecast().eval()
    for (first, u), pair in sorted(groups.items()):
        size, steps, _ = duration.PANELS[first]
        rows = {m: [] for m in METHODS}
        identical = dict.fromkeys(("paths", "x", "logp", "load", "frames", "first_choice",
                                   "first_deployment"), 0)
        hists = {m: np.zeros(32768, dtype=np.int64) for m in METHODS}
        params, beta = forecasts[u]
        net.load_state_dict(params)
        for i in range(first, first+size):
            sample = base.Pair("dev", i, counts[:2*u], beta, net)
            for m in METHODS:
                rows[m].append(panel_system(sample, pair[m], m, u, i, steps, hists[m], states[u][m]["sha256"]))
            info = restore(sample.info)
            ext = info["external"]
            require(identities.setdefault(i, ext) == ext, f"different external inputs {i}")
            x, y = (info["methods"][m]["arms"][0] for m in METHODS)
            for k in x["arrays"]:
                identical[k] += int(x["arrays"][k] == y["arrays"][k])
            identical["first_choice"] += int(x["first_choices"][0] == y["first_choices"][0])
            identical["first_deployment"] += int(x["first_deployment_sha256"] == y["first_deployment_sha256"])
            evidence.append(dict(first=first, index=i, checkpoint=u, steps=steps, **info))
        for m in METHODS:
            point = ensemble.panel_point(pair[m], u, rows[m], hists[m])
            point["stats"]["severe_frames"] = sum(x["severe_frames"] for x in rows[m])
            panels[m][first][u] = point
        diff = duration.contrast(rows[H8], rows[H9], draws)
        comparisons[f"{u}_{first}"] = dict(checkpoint=u, first=first, steps=steps,
            h8=panels[H8][first][u]["stats"], h9=panels[H9][first][u]["stats"],
            identical_systems=identical, risk=risks(rows[H8], rows[H9], draws), **diff)
    return panels, identities, comparisons, evidence


def endpoint(entry):
    return prior.endpoint(dict(h6=entry["h8"], h7=entry["h9"], all=entry["all"]))


def result(reports, comparisons, inventory_info):
    final = {first: endpoint(comparisons[f"{BUDGET}_{first}"]) for first in duration.PANELS
             if f"{BUDGET}_{first}" in comparisons}
    expected = {f"{u}_{first}" for first, (_, _, grid) in duration.PANELS.items() for u in grid}
    incomplete = (inventory_info["pending"] or inventory_info["unpaired"] or set(comparisons) != expected
                  or any(reports[m]["status"] == "incomplete" for m in METHODS))
    return dict(status="incomplete" if incomplete else reports[H9]["status"], final=final,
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
        for m in ("h8", "h9"):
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
def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--through", type=int, required=True)
    cli.add_argument("--out", required=True)
    cli.add_argument("--draws", type=int, default=4000)
    args = cli.parse_args(argv)
    out, n = folder(args.out), args.through
    require(not out.exists() and 1 <= n <= BUDGET and args.draws >= 1000, "new output and valid prefix required")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    started = time.perf_counter()
    meta, locked, baseline, proof = sources()
    groups, validation = inventory(meta, locked, baseline, n)
    info, states, clocks, counts, forecasts, samples, initial = training(n, {u for _, u in groups})
    panels, external, paired_stats, evidence = evaluation(groups, states, counts, forecasts, args.draws)
    reports = {}
    for m in METHODS:
        by_panel = {k: duration.analyze(k, p, clocks[m], args.draws) for k, p in panels[m].items()}
        reports[m] = dict(status=duration.decision(by_panel, info[m]), panels=by_panel)
    verdict = result(reports, paired_stats, validation)
    scripts = [Path(__file__), Path(__file__).with_name("learning_curves.py")]
    scripts.extend(Path(module.__file__) for module in (duration, history, field, shared, paired, compat,
                       compact, ensemble, prior, base, balanced_panels, group_panels, repeat_check))
    report = dict(**verdict, options=vars(args), through=n, source=proof, training=info,
                  initial=dict(**initial, update=states[1]["first_update"], logp_atol=base.LOGP_ATOL,
                               gradient_rtol=base.GRAD_RTOL, gradient_atol=base.GRAD_ATOL),
                  validation=validation, external=external, paired=paired_stats, temporal=reports,
                  script_sha256={q.name: digest(q.read_bytes()) for q in scripts},
                  bootstrap_seed=duration.BOOTSTRAP_SEED, initial_dev_replays=sum(
                      r["checkpoint"] == 0 for r in evidence), paired_development_systems=len(evidence),
                  wall_before_export_s=time.perf_counter()-started, notes=[
        "Training u uses 2*(u-1) earlier systems. Dev u uses 2*u fit systems only.",
        "H8 long 48 uses its verified independent repeat once. See validation.origins.",
        "Both arms share opening, historical login estimates, prefix forecasts and quadrature draws.",
        "First batch requires exact actions and physics. Log probabilities use absolute tolerance.",
        "First update checks recorded gradient statistics and full actor displacement vectors.",
        "Raw gradient vectors and random uniforms were not archived. No resimulation.",
        "Paired change = H9/H8 minus one. Temporal change = later/earlier minus one.",
        "Pointwise 95% intervals resample systems. Both-stable and both-at-most-20 are post hoc.",
        "All requests include settlement. Severe counts systems with a frame-end backlog over 10000.",
        "H3 grid timing, final benefit and stability are separate. One seed on development only."])
    store(out, report, states, samples, evidence)
    print(out, verdict["status"], len(groups), "paired panels", len(evidence), "system pairs")


if __name__ == "__main__":
    main()
