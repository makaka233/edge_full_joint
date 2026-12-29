"""Offline H8 versus its 30-parameter control. See PLAIN.md.

python -B -m research.REBUILD192.plain_audit --through 48 --out plain_review_0048

No World, policy sampling, optimizer step, or checkpoint restoration for training.
"""
import argparse
import csv
import io
import json
import math
import os
from pathlib import Path
import time

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np
import torch

from . import admission_audit as login, balanced_audit as full, compact_audit as compact
from . import compatibility as compat, duration, ensemble_audit as ensemble, field_audit as field
from . import h6_audit as history, paired_runs as paired, plain_panels, shared_audit as shared
from .paired_runs import digest, folder, read, require

LINEAR, FULL = plain_panels.SOURCE, full.H8
METHODS = LINEAR, FULL
SEED, BUDGET, BOOT = full.SEED, full.BUDGET, compact.BOOT
LOCK = "575a101166d0b09e147b8da824e0d1e5f4b192b7"
EXTRA = ("plain", "geometry", *full.EXTRA)
VARIANTS = {LINEAR: "H8_linear", FULL: "H8"}
THROUGH = compact.SHORT[1:]


def check_version(proof, files, baseline, method):
    full.check_version(proof, files, baseline)
    if method == LINEAR or "plain192.py" in files:
        require(proof["added_commands"][-len(EXTRA):] == list(EXTRA)
                and "plain192.py" in files, "wrong plain entry point")
    require(all(files.get(k) == v for k, v in baseline.items()), "changed audited source")


def sources():
    meta, locked, h8, chain = full.sources()
    names = tuple(sorted(set(h8) | {"plain192.py", "geometry192.py"}))
    entry, baseline = duration.field_blobs(LOCK, names)
    path = folder(LINEAR)/"run.json"
    meta[LINEAR] = launch = read(path)
    require(launch["argv"][1:] == plain_panels.TRAIN and
            all(baseline[k] == v for k, v in h8.items()), "wrong control command or H8 source")
    for k in ("plain192.py", "linear192.py", "compact192.py"):
        require(digest((compat.ROOT/"training"/k).read_bytes()) == baseline[k], "local drift "+k)
    proof = login.version(meta, locked, LINEAR, launch)
    check_version(proof, launch["hashes"], baseline, LINEAR)
    return meta, locked, (h8, baseline), dict(anchor=LOCK, entry=digest(entry), h8=chain,
        linear=dict(version=proof, command=launch["argv"][1:], hashes=launch["hashes"],
                    run_sha256=digest(path.read_bytes())))


def jobs(n):
    """H8's extra bundled checkpoints have no paired control and are never scored."""
    expected = {(i, u) for i, u in compact.GRID if u <= n}
    for m, items in ((FULL, full.jobs(n)), (LINEAR, plain_panels.plan())):
        seen = set()
        for job in items:
            i, end = job["first"], job["update"]
            if job["src"] != m or (i, end) not in expected:
                continue
            size, steps, _ = duration.PANELS[i]
            if m == LINEAR:
                require(job["name"] == f"plain_dev_{i}_{end}" and job["at"] == ([0, 48] if end == 48 else [end])
                        and (size, steps) == (job["systems"], job["steps"]), "wrong plain bundle")
            at = [u for u in job["at"] if (i, u) in expected]
            for u in at:
                require((i, u) not in seen, "duplicate panel")
                seen.add((i, u))
            yield job, at
        require(seen == expected, "incomplete paired grid")


def inventory(n, meta, locked, anchors):
    groups, origins, pending = {}, {}, []
    for job, at in jobs(n):
        name, m = job["name"], job["src"]
        if not (folder(name)/"summary.json").is_file():
            pending.append(name)
            continue
        doc = login.directory(job, meta, locked)
        proof = doc["provenance"]["version"]
        files = {**meta[history.H6]["hashes"], **proof["added_files"]}
        check_version(proof, files, anchors[int("plain192.py" in files)], m)
        origins[name] = doc["provenance"]
        for u in at:
            groups.setdefault((job["first"], u), {})[m] = doc
    return {k: v for k, v in groups.items() if set(v) == set(METHODS)}, dict(origins=origins, pending=pending)


def state(data, m, u, fresh, counts, pop, moments):
    require(data.pop("variant") == VARIANTS[m] and (data["seed"], data["update"]) == (SEED, u),
            "wrong source variant, seed or update")
    for k, actual in (("counts", counts), ("population", pop)):
        require(len(actual) == 2*u and actual.dtype == np.int64, "bad history length")
        np.testing.assert_array_equal(data.pop(k).numpy(), actual, strict=True, err_msg=k)
    fields, error = field.state_fields(data, field.H5)
    for k in ("actor", "forecast"):
        compact.geometry(data[k], fresh[k], k)
    compact.optimizer(data["optimizer"], fresh, u)
    require(torch.equal(data["torch_rng"], fresh["rng"]), "unexpected RNG state")
    actor = torch.cat([v.flatten() for v in data["actor"].values()])
    require(actor.numel() == (30 if m == LINEAR else 3387), "wrong Actor")
    response = data["response"]
    if u == 0:
        require(all(fields[k] == shared.tensor_sha(fresh[k]) for k in ("actor", "forecast", "optimizer"))
                and all(not torch.count_nonzero(t) for t in response.values()), "non-fresh initialization")
    for k, val in moments.items():
        np.testing.assert_allclose(response[k].numpy(), val, atol=1.e-10, rtol=2.e-12)
    lhs = (moments["gram"]+.002*np.eye(32))@response["coef"].numpy()[..., None]
    np.testing.assert_allclose(lhs[..., 0], moments["rhs"], atol=1.e-7, rtol=1.e-9)
    return dict(fields=fields, params=actor.numel(), table_error=error, optimizer_steps=4*u), actor


def common_fields(point):
    a, b = (point[m]["fields"] for m in METHODS)
    diff = sorted(k for k in a if a[k] != b[k])
    require(a.keys() == b.keys() and all(k == "actor" or k.startswith("response.") for k in diff),
            "unmatched demand network, optimizer, seed, step or RNG")
    return diff


class Inputs:
    """Pair all arms on observations and exogenous states. Actions may differ even at u=0."""
    def __init__(self, split, index, counts, beta, net):
        self.snapshot = login.opening(split, index)
        self.counts, self.beta, self.net = counts, beta, net
        self.info = dict(observations=len(counts), opening_sha256=digest(self.snapshot.tobytes()),
                         population=self.snapshot.sum(0).tolist(), methods={})

    def check(self, m, path, row):
        a = login.tape(path, login.H7, row)  # H7/H8 use the identical file schema with opening.
        ext = history.identity(row, a)
        ext.update(seed=row["seed"], steps=row["steps"], nodes=row["nodes"], split=row["split"])
        require(self.info.setdefault("external", ext) == ext, "different external inputs")
        np.testing.assert_array_equal(a["opening"], self.snapshot, strict=True)
        demand = dict(rates_sha256=digest(a["rates"].tobytes()),
                      integration=history.market_check(a, row, self.counts))
        if "demand" not in self.info:
            h = torch.from_numpy(a["history"]).float()
            base = np.stack([self.net(h[None, :8*t], torch.tensor([8*t]))[0].numpy()
                             for t in range(row["steps"])])
            login.replay_opening(a, self.snapshot, self.beta, base)
            self.incoming = a["history"][:8].sum((0, 1), dtype=np.int64)
            self.info["arrivals"] = self.incoming.tolist()
        require(self.info.setdefault("demand", demand) == demand, "different forecast or scenario draw")
        self.info["methods"].setdefault(m, []).append(dict(arm=row["arm"], delay=row["delay"],
            backlog=row["backlog"], row_sha256=digest(compat.row_bytes(row)), tape_sha256=digest(path.read_bytes()),
            arrays={k: digest(a[k].tobytes()) for k in ("x", "paths", "logp", "frames")}))
        return a


def batch(runs, u, counts, beta, net, moments, seen):
    rates = {m: [] for m in METHODS}
    samples = []
    for pair in (0, 1):
        index = history.address("fit", SEED, ("estate", u, pair))
        require(index not in seen, "repeated training system")
        seen.add(index)
        sample = Inputs("fit", index, counts, beta, net)
        offset = 4*(u-1)+2*pair
        for m, run in runs.items():
            costs, peaks = [], []
            for arm, row in enumerate(run["episodes"][offset:offset+2]):
                require((row["index"], row["seed"], row["arm"], row["steps"]) == (index, SEED, arm, 12),
                        "wrong training arm")
                a = sample.check(m, run["path"]/f"e{u:05d}_{index}_{arm}.npz", row)
                compact.accumulate(moments[m], a, row["nodes"])
                rates[m].append(a["rates"].sum((1, 2)))
                costs.append(a["exposure"].sum(1))
                peaks.append(a["frames"][:, 4].reshape(-1, 8).max(1))
            log = run["updates"][u-1]["pair"][pair]
            gap = (costs[0]-costs[1])[::-1].cumsum()[::-1]
            np.testing.assert_array_equal(-np.diff(np.r_[gap, 0]), log["source_area_gap"])
            np.testing.assert_array_equal(np.maximum(*peaks) > 10000, log["severe"])
        samples.append(dict(update=u, pair=pair, **sample.info))
    require(all(np.mean(rates[m]) == runs[m]["updates"][u-1]["rates"] for m in METHODS)
            and len({r["updates"][u-1]["demand_loss"] for r in runs.values()}) == 1,
            "different demand diagnostics")
    return samples


def training(n, requested):
    runs = {m: field.prefix(folder(m), n) for m in METHODS}
    fresh = {m: compact.initial(k, SEED) for m, k in zip(METHODS, (compact.LINEAR, compact.FULL))}
    moments = {m: dict(gram=np.zeros((2, 32, 32)), rhs=np.zeros((2, 32))) for m in METHODS}
    info = {}
    for m, run in runs.items():
        if run["info"]["summary"] is not None:
            for k in ("episode", "update"):
                require(digest((run["path"]/(k+"s.jsonl")).read_bytes()) == run["info"][k+"_prefix_sha256"],
                        "extra training records")
        rows = run["episodes"]
        total = sum(r["requests"] for r in rows)
        info[m] = dict(**run["info"], updates=n, episodes=4*n, systems=2*n, deployments=n*48,
                       requests=total, weighted_s=math.fsum(r["total"] for r in rows)/total,
                       severe=sum(r["backlog"] > 10000 for r in rows),
                       seconds=run["updates"][-1]["cumulative"])
    counts, pop = np.empty((2*n, 8), np.int64), np.empty((2*n, 8, 2), np.int64)
    states, forecasts, samples, previous, seen = [], {}, [], {}, set()
    net = history.Forecast().eval()
    for u in range(n+1):
        if u:
            start = 2*(u-1)
            # Both systems see only the prior history. Append just once per system.
            observed = batch(runs, u, counts[:start], beta, net, moments, seen)
            for i, item in enumerate(observed, start):
                pop[i], counts[i] = item["population"], item["arrivals"]
            samples.extend(observed)
        c, p = counts[:2*u], pop[:2*u]
        beta = login.coefficients(p, c)
        point = dict(update=u, counts_sha256=digest(c.tobytes()), population_sha256=digest(p.tobytes()),
                     beta=None if beta is None else beta.tolist())
        for m, run in runs.items():
            raw = (run["path"]/f"w{u:05d}.pt").read_bytes()
            data = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
            point[m], actor = state(data, m, u, fresh[m], c, p, moments[m])
            delta = float((actor-previous[m]).norm()) if u else 0.
            require(not u or math.isclose(delta, run["updates"][u-1]["delta"], abs_tol=1.e-12),
                    "different Actor step")
            point[m].update(sha256=digest(raw), actor_delta=delta)
            previous[m] = actor
        point["different_fields"] = common_fields(point)
        net.load_state_dict(data["forecast"])
        if u in requested:
            forecasts[u] = data["forecast"], beta
        states.append(point)
    return info, states, counts, forecasts, samples


def compare(points):
    """Reuse the compact comparison's arithmetic, not its stricter median-CI gate."""
    alias = {compact.LINEAR: points[LINEAR], compact.FULL: points[FULL]}
    result = compact.compare(alias)
    for rec in (result, *result["risk"].values()):
        rec[LINEAR], rec[FULL] = rec.pop(compact.LINEAR), rec.pop(compact.FULL)
    gate = login.endpoint(dict(h6=result[LINEAR], h7=result[FULL], all=result["all"]))
    result["criteria"] = dict(**gate["criteria"], full_stable=gate["stable"])
    return result


def evaluation(groups, states, counts, forecasts):
    external, paired_results, records, first_point = {}, {}, [], {}
    net = history.Forecast().eval()
    for (first, u), docs in sorted(groups.items()):
        size, steps, _ = duration.PANELS[first]
        params, beta = forecasts[u]
        net.load_state_dict(params)
        rows = {m: [] for m in METHODS}
        hist = {m: np.zeros(32768, dtype=np.int64) for m in METHODS}
        for i in range(first, first+size):
            inputs = Inputs("dev", i, counts[:2*u], beta, net)
            metrics = {}
            for m in METHODS:
                d, tag = docs[m], f"{m}-{u}-base"
                require(d["hashes"][tag] == states[u][m]["sha256"], "checkpoint changed")
                row, = d["docs"][i][tag]
                require((row["split"], row["index"], row["steps"], row["seed"], row["arm"], row["update"])
                        == ("dev", i, steps, history.address("dev", i, "eval"), 0, None), "wrong dev key")
                path = d["path"]/f"{i}_{tag}_0.npz"
                a = inputs.check(m, path, row)
                _, stats, (idx, mass) = paired.system([row], [path])
                hist[m][idx] += mass
                peak = int(a["frames"][:8, 4].max())
                metrics[m] = dict(index=i, requests=row["requests"], copies=row["copies"], cold_peak=peak,
                                  cold_severe=int(peak > 10000), **stats)
                rows[m].append(metrics[m])
            ext = inputs.info["external"]
            require(external.setdefault(i, ext) == ext, "system changed between checkpoints")
            records.append(dict(first=first, checkpoint=u, index=i, metrics=metrics, **inputs.info))
        point = {m: ensemble.panel_point(docs[m], u, rows[m], hist[m]) for m in METHODS}
        rec = compare(point)
        rec.update(first=first, checkpoint=u, steps=steps)
        alias = {compact.LINEAR: point[LINEAR], compact.FULL: point[FULL]}
        if u == (512 if first == 36 else 0):
            first_point[first] = u, alias
        if first in first_point:
            prior, start = first_point[first]
            rec["relative_to_first_panel"] = dict(checkpoint=prior, **compact.initial_gap(start, alias))
        paired_results[f"{first}_{u}"] = rec
    return paired_results, records


def decision(n, info, paired_results):
    missing = sorted(f"{i}_{u}" for i, u in compact.GRID if f"{i}_{u}" not in paired_results)
    final = {i: paired_results[f"{i}_{BUDGET}"]["criteria"] for i in duration.PANELS
             if f"{i}_{BUDGET}" in paired_results}
    if n != BUDGET or missing or any(info[m]["summary"] is None for m in METHODS):
        status = "incomplete"
    elif any(not v["full_stable"] for v in final.values()):
        status = "reliability_not_established"
    elif any(not all(v[k] for k in ("mean_10pct", "median_10pct", "majority")) for v in final.values()):
        status = "endpoint_not_met"
    elif any(not all(v.values()) for v in final.values()):
        status = "uncertain"
    else:
        status = "positive_development_contrast_only"
    return dict(status=status, missing_pairs=missing, endpoints=final)


@torch.inference_mode()
def audit(n):
    require(n in THROUGH, "not a registered comparison checkpoint")
    start = time.perf_counter()
    meta, locked, anchors, source = sources()
    groups, inv = inventory(n, meta, locked, anchors)
    info, states, counts, forecasts, samples = training(n, {u for _, u in groups})
    comparisons, evidence = evaluation(groups, states, counts, forecasts)
    scripts = [Path(__file__), Path(__file__).with_name("PLAIN.md"),
               *[Path(m.__file__) for m in (login, full, compact, ensemble, history, field, duration,
                                             compat, shared, paired, plain_panels, full.balanced_panels)]]
    report = dict(**decision(n, info, comparisons), source=source, through=n, seed=SEED,
                  bootstrap_draws=BOOT, bootstrap_seed=duration.BOOTSTRAP_SEED, validation=inv,
                  training=info, paired=comparisons, wall_before_export_s=time.perf_counter()-start,
                  script_sha256={p.name: digest(p.read_bytes()) for p in scripts}, notes=[
        "Matched development systems only. Negative relative change = lower delay for H8 full.",
        "Full / linear - 1 uses all requests. Paired 95% intervals resample entire systems.",
        "Both stable and both backlog <=20 are post-outcome diagnostics. Failures remain in all.",
        "The first paired 28-day checkpoint is 512. No plateau inference from this sparse grid.",
        "Logged replay errors and physical ledgers are checked without rerunning the simulator.",
        "A positive single-seed contrast cannot establish blind generalization or project completion."])
    return report, states, samples, evidence


def store(out, report, states, samples, evidence):
    contents = json.dumps(report, allow_nan=False, indent=2)
    out.mkdir()
    for name, records in (("states", states), ("training_pairs", samples), ("systems", evidence)):
        with (out/f"{name}.jsonl").open("x", encoding="utf8") as f:
            for entry in records:
                print(json.dumps(entry, allow_nan=False), file=f)
    with (out/"paired.csv").open("x", encoding="utf8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["first", "checkpoint", "steps", "set", "systems", "full_wins", "metric",
                         "full_over_linear_minus_one", "low95", "high95"])
        for rec in report["paired"].values():
            for k in ("all", "both_stable", "both_at_most_20"):
                for metric in ("weighted", "median"):
                    part = rec[k].get(metric, {})
                    writer.writerow([rec["first"], rec["checkpoint"], rec["steps"], k, rec[k]["systems"],
                                     rec[k].get("improved"), metric, part.get("change"),
                                     *(part.get("paired_95") or (None, None))])
    (out/"report.json").write_text(contents, encoding="utf8")


def main(argv=None):
    cli = argparse.ArgumentParser(allow_abbrev=False)
    cli.add_argument("--through", required=True, type=int, choices=THROUGH)
    cli.add_argument("--out", required=True)
    args = cli.parse_args(argv)
    out = folder(args.out)
    require(not out.exists(), "new output directory required")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    result = audit(args.through)
    store(out, *result)
    print(out.name, result[0]["status"], len(result[0]["paired"]), "paired panels")


if __name__ == "__main__":
    main()
