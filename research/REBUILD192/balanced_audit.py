"""H8 vs H7 on the frozen H3 grid. Run from the project root.

python -B -m research.REBUILD192.balanced_audit --through 48 --out balanced_review_0048

No physical simulation, fitting or policy update. Read only committed prefixes.
The H6 manifest is used solely as the sealed root of the H7 provenance chain.
"""
import argparse
import csv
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

from . import admission_audit as prior, admission_panels, balanced_panels
from . import compact_audit as compact, ensemble_audit as ensemble
from . import duration, field_audit as field, h6_audit as history
from . import paired_runs as paired, shared_audit as shared, compatibility as compat
from .paired_runs import digest, folder, read, require


H7, H8 = prior.H7, balanced_panels.SOURCE
METHODS = H7, H8
SEED, BUDGET = prior.SEED, prior.BUDGET
LOCK = "3d9ba914037ccb9e9d3fa5bdfca166cc8197c19a"
EXTRA = ("stagebalance", "rowmass", "retain", "crossnoise", *prior.EXTRA)
LOGP_ATOL = 1.e-7
GRAD_RTOL, GRAD_ATOL = 1.e-7, 1.e-12


def anchor(locked):
    names = tuple(sorted(set(locked) | {cmd+"192.py" for cmd in EXTRA}))
    entry, hashes = duration.field_blobs(LOCK, names)
    require(all(hashes.get(k) == v for k, v in locked.items()), "H8 changed a frozen H7 dependency")
    require(digest((compat.ROOT/balanced_panels.MODULE).read_bytes()) == hashes["stagebalance192.py"],
            "local H8 module differs from the anchor")
    return hashes, digest(entry)


def check_version(proof, files, baseline):
    if "stagebalance192.py" in files:
        require(all(files.get(k) == v for k, v in baseline.items()) and
                proof["added_commands"][-len(EXTRA):] == list(EXTRA), "H8 module or dispatcher changed")


def sources():
    meta, locked, chain = prior.sources()
    baseline, entry = anchor(locked)
    path = folder(H8)/"run.json"
    meta[H8] = run = read(path)
    require(run["argv"][1:] == balanced_panels.TRAIN and "stagebalance192.py" in run["hashes"]
            and all(run["hashes"].get(k) == v for k, v in meta[H7]["hashes"].items()),
            "unregistered H8 training command or changed H7 code")
    launch = prior.version(meta, locked, H8, run)
    check_version(launch, run["hashes"], baseline)
    proof = dict(anchor=LOCK, anchor_entry=entry, anchor_manifest=digest(compat.canonical(baseline)),
                 prior_chain=chain, run=dict(command=run["argv"][1:], hashes=run["hashes"],
                                           run_sha256=digest(path.read_bytes()), version=launch))
    return meta, locked, baseline, proof


def jobs(n):
    grid = {(first, u) for first, (_, _, updates) in duration.PANELS.items() for u in updates}
    for m, stem, plan in ((H7, "h7", admission_panels.plan), (H8, "h8", balanced_panels.plan)):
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


def inventory(meta, locked, baseline, n):
    groups, origins, pending = {}, {}, []
    for job in jobs(n):
        name = job["name"]
        if not (folder(name)/"summary.json").is_file():
            pending.append(name)
            continue
        from .repeat_check import registered_directory
        doc = registered_directory(job, meta, locked)
        proof = doc["provenance"]["version"]
        check_version(proof, {**meta[history.H6]["hashes"], **proof["added_files"]}, baseline)
        origins[name] = doc["provenance"]
        for u in job["at"]:
            if u <= n:
                groups.setdefault((job["first"], u), {})[job["src"]] = doc
    complete = {k: v for k, v in groups.items() if set(v) == set(METHODS)}
    unpaired = [dict(first=k[0], checkpoint=k[1], missing=sorted(set(METHODS)-set(v)))
                for k, v in groups.items() if k not in complete]
    return complete, dict(origins=origins, pending=pending, unpaired=unpaired)


def check_sample(data, m, u, pop, counts):
    require(data.pop("variant") == ("H8" if m == H8 else "H7"), "wrong checkpoint variant")
    for key, target in (("counts", counts), ("population", pop)):
        stored = data.pop(key)
        require(stored.dtype == torch.int64 and len(stored) == len(target) == 2*u, "history length")
        np.testing.assert_array_equal(stored.numpy(), target, err_msg="wrong historical "+key)


def state(run, u, previous, pop, counts, fresh, moments):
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
        delta = float((actor-previous).norm())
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


def first_signature(row, tape):
    """Timers and replay diagnostics are separate from the physical ledger."""
    ignore = compat.TIMING | {"integration_error", "max_logit_spread"}
    require(ignore <= row.keys(), "missing first-batch diagnostics")
    ledger = {k: v for k, v in row.items() if k not in ignore}
    arrays = {k: (v.dtype.str, v.shape, digest(v.tobytes())) for k, v in tape.items() if k != "logp"}
    return dict(ledger_sha256=digest(compat.canonical(ledger)),
                arrays_sha256=digest(compat.canonical(arrays)),
                spread=row["max_logit_spread"], replay=row["integration_error"],
                logp=tape["logp"].copy())


def first_match(ref, current):
    for k in ("ledger_sha256", "arrays_sha256"):
        require(ref[k] == current[k], "initial action path or physical ledger changed")
    for k in ("replay", "spread", "logp"):
        np.testing.assert_allclose(ref[k], current[k], atol=LOGP_ATOL, rtol=0., equal_nan=False,
                                   err_msg="initial "+k+" differs")
    gaps = abs(current["logp"]-ref["logp"])
    return dict(ledger_sha256=ref["ledger_sha256"], arrays_except_logp_sha256=ref["arrays_sha256"],
                choices=len(gaps), first_logp_abs=float(gaps[0]), max_logp_abs=float(gaps.max()))


def first_update(before, after):
    """Check exact physical summaries and all recorded aggregate gradient diagnostics."""
    metrics = ("raw_norm", "direction_norm", "cosine", "delta")
    per_pair = ("norm", "contribution_norm", "largest_part", "severe_part")

    def compare(x, y, keys):
        errors = {}
        for k in keys:
            a, b = np.asarray(x[k]), np.asarray(y[k])
            require(a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all(), "bad "+k)
            np.testing.assert_allclose(b, a, rtol=GRAD_RTOL, atol=GRAD_ATOL, err_msg="first "+k)
            errors[k] = float(np.max(abs(a-b)))
        return errors

    def rest(row, skip):
        return compat.canonical({k: v for k, v in row.items() if k not in skip})

    skip = set(metrics) | field.UPDATE_TIMES | {"pair"}
    require(rest(before, skip) == rest(after, skip), "first update physical or predictor change")
    result = dict(max_abs=compare(before, after, metrics), pairs=[])
    require(len(before["pair"]) == len(after["pair"]) == 2, "missing pair")
    for x, y in zip(before["pair"], after["pair"], strict=True):
        skip = set(per_pair) | {"max_error"}
        require(rest(x, skip) == rest(y, skip), "first-period area or severity differs")
        require(all(0 <= z["max_error"] <= LOGP_ATOL for z in (x, y)), "bad logged action replay")
        result["pairs"].append(dict(max_abs=compare(x, y, per_pair),
                                    max_replay_error=[x["max_error"], y["max_error"]]))
    return result


def first_step(initial, previous):
    a, b = (previous[m]-initial for m in METHODS)
    torch.testing.assert_close(a, b, rtol=GRAD_RTOL, atol=GRAD_ATOL)
    delta = float((b-a).norm())
    require(delta <= GRAD_RTOL*float(a.norm())+GRAD_ATOL, "different first displacement")
    return dict(h7_norm=float(a.norm()), h8_norm=float(b.norm()), difference_l2=delta,
                max_abs=float((a-b).abs().max()), direction_difference_l2=delta/.04)


class Pair:
    """Both policies see the same opening and forecasting inputs regardless of actions."""
    def __init__(self, split, index, counts, beta, net):
        self.snapshot = prior.opening(split, index)
        self.counts, self.beta, self.net = counts, beta, net
        self.first = {}
        self.info = dict(opening_sha256=digest(self.snapshot.tobytes()), observations=len(counts),
                         population=self.snapshot.sum(0).tolist(), methods={})

    def check(self, m, path, row):
        # H8 and H7 intentionally have the very same NPZ schema.
        a = prior.tape(path, H7, row)
        ev = history.identity(row, a)
        ev.update(seed=row["seed"], steps=row["steps"], nodes=row["nodes"], split=row["split"])
        require(self.info.setdefault("external", ev) == ev, "unpaired inputs")
        if "demand" not in self.info:
            h = torch.from_numpy(a["history"]).float()
            base = np.stack([self.net(h[None, :8*t], torch.tensor([8*t]))[0].numpy()
                             for t in range(row["steps"])])
            prior.replay_opening(a, self.snapshot, self.beta, base)
            self.incoming = a["history"][:8].sum((0, 1), dtype=np.int64)
            self.info["arrivals"] = self.incoming.tolist()
        np.testing.assert_array_equal(a["opening"], self.snapshot, strict=True)
        market = history.market_check(a, row, self.counts)
        demand = dict(integration=market, rates_sha256=digest(a["rates"].tobytes()),
                      cold_predicted=(7200*a["rates"][0].sum(0)).tolist())
        require(self.info.setdefault("demand", demand) == demand, "unmatched forecast or scenario draw")
        method = self.info["methods"].setdefault(m, {})
        arrays = {k: digest(a[k].tobytes()) for k in ("paths", "x", "logp", "load", "frames")}
        starts = np.r_[0, a["count"][:-1].cumsum()]
        record = dict(tape_sha256=digest(path.read_bytes()), row_sha256=digest(compat.row_bytes(row)),
                      arrays=arrays, arm=row["arm"], delay=row["delay"], backlog=row["backlog"],
                      first_choices=a["paths"][starts].tolist(), first_logp=a["logp"][starts].tolist(),
                      first_deployment_sha256=digest(a["x"][0].tobytes()))
        if self.beta is None:
            signature = first_signature(row, a)
            if m == H7:
                self.first[row["arm"]] = signature
            else:
                record["initial_comparison"] = first_match(self.first[row["arm"]], signature)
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
    require(runs[H7]["updates"][u-1]["demand_loss"] == runs[H8]["updates"][u-1]["demand_loss"],
            "different shared forecast loss")
    for i, (population, actual, _) in enumerate(completed, start):
        pop[i], counts[i] = population, actual
    return [record for _, _, record in completed]


def training(n, requested):
    runs = {m: field.prefix(folder(m), n) for m in METHODS}
    first = first_update(*(runs[m]["updates"][0] for m in METHODS))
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
    fresh = compact.initial(history.H6, SEED)
    states, previous, forecasts, samples = [], {}, {}, []
    seen, beta = set(), None
    clocks = {m: [0] for m in METHODS}
    for u in range(n+1):
        if u:
            samples.extend(append_batch(runs, u, pop, counts, beta, net, moments, seen))
        observed, population = counts[:2*u], pop[:2*u]
        beta = prior.coefficients(population, observed)
        row = dict(update=u, observations=2*u, counts_sha256=digest(observed.tobytes()),
                   population_sha256=digest(population.tobytes()), beta=None if beta is None else beta.tolist())
        for m in METHODS:
            record, actor, forecast = state(runs[m], u, previous.get(m), population, observed, fresh, moments[m])
            row[m], previous[m] = record, actor
            if u:
                clocks[m].append(clocks[m][-1]+int(record["actor_delta"] > 0))
            if m == H7:
                net.load_state_dict(forecast)
                if u in requested:
                    forecasts[u] = forecast, beta
        f, g = row[H7]["fields"], row[H8]["fields"]
        diff = sorted(k for k in f if f[k] != g[k])
        require(not set(diff).intersection(("forecast", "optimizer", "torch_rng", "seed", "update"))
                and (u > 1 or (u == 1 and set(diff) <= {"actor"}) or not diff),
                f"unexpected checkpoint differences {u}")
        if u == 0:
            initial = previous[H7].clone()
        if u == 1:
            first["step"] = first_step(initial, previous)
            row["first_update"] = first
        row.update(different_fields=diff, actor_distance=float((previous[H7]-previous[H8]).norm()))
        states.append(row)
    return info, states, clocks, counts, forecasts, samples


def risks(before, after, draws):
    stats = prior.risks(before, after, draws)
    for item in stats.values():
        item["h8"] = item.pop("h7")
        item["h7"] = item.pop("h6")
    return stats


def evaluation(groups, states, counts, forecasts, draws):
    panels = {m: {k: {} for k in duration.PANELS} for m in METHODS}
    identities, comparisons, evidence = {}, {}, []
    net = history.Forecast().eval()
    for (first, u), pair in sorted(groups.items()):
        size, steps, _ = duration.PANELS[first]
        rows = {m: [] for m in METHODS}
        identical = {k: 0 for k in ("paths", "x", "logp", "load", "frames")}
        identical.update(first_choice=0, first_deployment=0)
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
            x, y = (sample.info["methods"][m]["arms"][0] for m in METHODS)
            for k in x["arrays"]:
                identical[k] += int(x["arrays"][k] == y["arrays"][k])
            identical["first_choice"] += int(x["first_choices"][0] == y["first_choices"][0])
            identical["first_deployment"] += int(x["first_deployment_sha256"] == y["first_deployment_sha256"])
            evidence.append(dict(first=first, index=i, checkpoint=u, steps=steps, **sample.info))
        for m in METHODS:
            point = ensemble.panel_point(pair[m], u, rows[m], hists[m])
            point["stats"]["severe_frames"] = sum(x["severe_frames"] for x in rows[m])
            panels[m][first][u] = point
        diff = duration.contrast(rows[H7], rows[H8], draws)
        comparisons[f"{u}_{first}"] = dict(checkpoint=u, first=first, steps=steps,
            h7=panels[H7][first][u]["stats"], h8=panels[H8][first][u]["stats"],
            identical_systems=identical, risk=risks(rows[H7], rows[H8], draws), **diff)
    return panels, identities, comparisons, evidence


def endpoint(entry):
    # The frozen H7 endpoint test uses h6, h7 as before, after, respectively.
    return prior.endpoint(dict(h6=entry["h7"], h7=entry["h8"], all=entry["all"]))


def initial_summary(samples):
    arms = [arm["initial_comparison"] for sample in samples[:2]
            for arm in sample["methods"][H8]["arms"]]
    require(len(arms) == 4, "incomplete first batch")
    return dict(episodes=4, deployments=48, sampled_choices=sum(a["choices"] for a in arms),
                max_logp_abs=max(a["max_logp_abs"] for a in arms),
                first_logp_abs=max(a["first_logp_abs"] for a in arms),
                equal_physical_ledgers=True, equal_paths=True, equal_first_actions=True)


def result(reports, comparisons, inventory):
    final = {first: endpoint(comparisons[f"{BUDGET}_{first}"]) for first in duration.PANELS
             if f"{BUDGET}_{first}" in comparisons}
    incomplete = bool(inventory["pending"] or inventory["unpaired"]
                      or any(r["status"] == "incomplete" for r in reports.values())
                      or len(final) != len(duration.PANELS))
    return dict(status="incomplete" if incomplete else reports[H8]["status"], final=final,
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
        for m in ("h7", "h8"):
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
    meta, locked, baseline, proof = sources()
    groups, inventory_info = inventory(meta, locked, baseline, n)
    info, states, clocks, counts, forecasts, samples = training(n, {u for _, u in groups})
    panels, ext, comparisons, evidence = evaluation(groups, states, counts, forecasts, args.draws)
    reports = {}
    for m in METHODS:
        by_panel = {k: duration.analyze(k, p, clocks[m], args.draws) for k, p in panels[m].items()}
        reports[m] = dict(status=duration.decision(by_panel, info[m]), panels=by_panel)
    verdict = result(reports, comparisons, inventory_info)
    scripts = [Path(__file__), Path(__file__).with_name("learning_curves.py")]
    scripts.extend(Path(module.__file__) for module in (duration, history, field, shared, paired, compat,
                                                       compact, ensemble, prior, admission_panels, balanced_panels))
    report = dict(**verdict, options=vars(args), through=n, source=proof, training=info,
                  initial=dict(**initial_summary(samples), update=states[1]["first_update"],
                               logp_atol=LOGP_ATOL, gradient_rtol=GRAD_RTOL, gradient_atol=GRAD_ATOL),
                  validation=inventory_info, external=ext, paired=comparisons, temporal=reports,
                  script_sha256={q.name: digest(q.read_bytes()) for q in scripts},
                  bootstrap_seed=duration.BOOTSTRAP_SEED, initial_dev_replays=sum(
                      r["checkpoint"] == 0 for r in evidence), paired_development_systems=len(evidence),
                  wall_before_export_s=time.perf_counter()-started, notes=[
        "Training u uses 2*(u-1) earlier independent systems. Dev u uses 2*u fit systems only.",
        "Opening recovered from the first exogenous CDF solely for independent verification.",
        "Both use the same historical login estimates, prefix forecasts and quadrature draws.",
        "Common input and checkpoint hashes, ordered sampled cells and stored replay errors checked.",
        "Exact initial physical records and paths. Log probabilities and numerical diagnostics use tolerances.",
        "First update checks recorded raw gradient statistics and full Actor displacement vectors.",
        "Raw gradient vectors and random uniforms were not archived. No resimulation.",
        "Paired change = H8/H7 minus one. Temporal change = later/earlier minus one.",
        "Pointwise 95% bootstrap resamples whole systems. Both-stable and both-at-most-20 are post hoc.",
        "All requests include settlement. Severe counts systems with a frame-end backlog over 10000.",
        "Long drain means over 900 s. Severe boundary counts are reported separately.",
        "Status uses H3 timing only. H8 endpoint benefit and final stability are separate.",
        "A single development seed cannot establish reliability, transfer or final project success."])
    store(out, report, states, samples, evidence)
    print(out, verdict["status"], len(groups), "paired panels", len(evidence), "system pairs")


if __name__ == "__main__":
    main()
