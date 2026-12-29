"""Late H6 one-step paired diagnostic. See research/REBUILD192/WEIGHTTEST.md."""
import argparse
import json
import math
import os
from pathlib import Path
import time

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np
import torch

from research.REBUILD192 import compatibility as compat, ensemble_audit as origin, h6_audit as history
from research.REBUILD192.paired_runs import digest, folder, read, require
from simulation.catalog192 import key
from training import transfer192 as transfer
from training.ensemble192 import frozen, run
from training.impact192 import ARGS, worlds
from training.learn192 import paired_gradient, unit, vector
from training.run192 import start, write

SOURCE, FIRST, LAST = "h6_joint", 1025, 1535
SIZES = {"last": 55, "other": 18, "clear": 438}
ARMS = ("actual", "before", "joint")
LEDGERS = {"run.json": "cfa45a7bae5ecc536a6a742ff5f5954f60c78779e69710ab099e65a40966bbdd",
           "updates.jsonl": "ca76f12a5898250fe372366c181620e9cddde361559c7fbe630e515ee56c116b",
           "episodes.jsonl": "577848ba70997ae9cc9ad9fd570d1af3bbabae8512ac5659a1bda4738a5bfca8",
           "summary.json": "2bc994ff4b25a7ad645254b49e36b8b398adb356002ee0cf18fbfe66c87d8f14"}


def tape_path(row):
    return folder(SOURCE)/f"e{row['update']:05d}_{row['index']}_{row['arm']}.npz"


def event(tape):
    """Only classify the first over-limit deployment of a source arm."""
    frames = tape["frames"]
    hit = np.flatnonzero(frames[:, 4] > 10000)
    if not len(hit):
        return None
    t = int(hit[0]//8)
    x, paths, count = tape["x"][t], tape["paths"], tape["count"]
    end = int(count[:t+1].sum())
    require(count[t] >= 2 and paths[end-1] == x.size, "missing stop")
    np.testing.assert_array_equal(np.sort(paths[end-count[t]:end-1]), np.flatnonzero(x))
    stage, node = divmod(int(paths[end-2]), x.shape[1])
    load = tape["measured"][t, :x.shape[1]]
    require(np.isfinite(load).all() and (load >= 0).all(), "invalid measured CPU")
    last = bool(x[stage].sum() == 1 and node == np.argmax(load))
    return dict(step=t, stage=stage, node=node, copies=int(x[stage].sum()),
                max_node=int(np.argmax(load)), cpu=float(load[node]), last=last)


def batch_rows(logs, u):
    return logs["episodes"][4*u-4:4*u]


def census(logs):
    bins, details = {k: [] for k in SIZES}, {}
    for u in range(FIRST, LAST+1):
        severe = np.asarray([r["severe"] for r in logs["updates"][u-1]["pair"]])
        require(severe.shape == (2, 12) and severe.dtype == bool, "severity shape")
        events, pair = [], np.zeros_like(severe)
        for slot, row in enumerate(batch_rows(logs, u)):
            if row["backlog"] <= 10000:
                continue
            path = tape_path(row)
            with np.load(path, allow_pickle=False) as z:
                peak = z["frames"][:, 4].reshape(12, 8).max(1)
                require(peak.max() == row["backlog"], "different archived peak")
                pair[slot//2] |= peak > 10000
                events.append(dict(slot=slot, sha=digest(path.read_bytes()), **event(z)))
        np.testing.assert_array_equal(pair, severe)
        name = "last" if any(e["last"] for e in events) else "other" if events else "clear"
        bins[name].append(u)
        if events:
            details[u] = events
        for a, b in (batch_rows(logs, u+1)[:2], batch_rows(logs, u+1)[2:]):
            require((a["hash"], a["requests"]) == (b["hash"], b["requests"]), "unpaired successor")
    require({k: len(v) for k, v in bins.items()} == SIZES, "unexpected population")
    overlap = [u for u in bins["last"] if any(not e["last"] for e in details[u])]
    require(len(overlap) == 8, "unexpected overlap")
    return dict(bins=bins, events=details, mixed=overlap, **sample(bins))


def sample(bins):
    all_ids = [u for ids in bins.values() for u in ids]
    require(len(set(all_ids)) == len(all_ids), "nonexclusive strata")
    seeds, selected = {}, []
    for name, ids in bins.items():
        require(len(ids) >= 8, "undersized stratum")
        seeds[name] = key("audit", FIRST, ("weighttest", name))
        chosen = np.random.default_rng(seeds[name]).permutation(sorted(ids))[:8]
        for u in sorted(chosen.tolist()):
            selected.append(dict(update=u, successor=u+1, stratum=name,
                                 inclusion=8/len(ids), weight=len(ids)/8))
    selected.sort(key=lambda r: r["update"])
    ids = {r["update"] for r in selected}
    return dict(seeds=seeds, selected=selected, adjacent=[[u, u+1] for u in sorted(ids) if u+1 in ids])


@torch.no_grad()
def probabilities(actor, traces):
    worst = 0.
    for trace in traces:
        pick, log = trace.replay(actor)
        mask = torch.from_numpy(trace.mask)
        require(torch.isfinite(log[mask]).all() and torch.isneginf(log[~mask]).all()
                and torch.isfinite(pick).all() and np.isfinite(trace.logp).all(), "invalid support")
        torch.testing.assert_close(log.exp().sum(1), torch.ones_like(pick), rtol=0., atol=1.e-10)
        np.testing.assert_allclose(pick.numpy(), trace.logp, rtol=0., atol=1.e-7)
        worst = max(worst, float(np.abs(pick.numpy()-trace.logp).max()))
    return worst


def checked(case, model, row, path=None):
    s, stream, arm = case
    # Keep the live traces for replay even in the two counterfactual arms.
    ep = run(s, stream, *model, row["update"], arm, ARGS)
    if path is None:
        path = tape_path(row)
        native = json.loads(json.dumps(ep.row, allow_nan=False, default=lambda x: x.tolist()))
        require(compat.row_bytes(native) == compat.row_bytes(row), "non-timing ledger mismatch")
    else:
        with path.open("xb") as f:
            np.savez_compressed(f, **ep.tape)
    saved = history.tape(path, ep.row, model[3])
    require(saved.keys() == ep.tape.keys(), "archive fields")
    for k, a in ep.tape.items():
        # Match np.savez_compressed conversion of numeric sequences, e.g. pulls.
        a = np.asarray(a)
        b = saved[k]
        require(a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes(),
                f"array drift {path.name}/{k}")
    info = dict(file=path.name, sha=digest(path.read_bytes()), external=history.identity(ep.row, saved),
                market=history.market_check(saved, ep.row, model[3]),
                max_error=probabilities(model[0], ep.traces))
    return ep, info


def matched(old, new, raw, ref):
    """No retry with another update or substitution of an unmatched arm."""
    try:
        joint, scale = transfer.match(old, new, raw, ref)
        target, achieved = ref.mean(new), ref.mean(joint)
        if not (0 < target < math.inf and abs(achieved-target) <= max(1.e-11, 1.e-5*target)):
            raise ArithmeticError("failed independent KL check")
        torch.testing.assert_close(vector(old)-vector(joint), scale["norm"]*unit(raw),
                                   rtol=1.e-9, atol=1.e-13)
        return joint, dict(ok=True, **scale, error=abs(target-achieved))
    except ArithmeticError as error:
        return None, dict(ok=False, reason=str(error))


def directions(logs, u):
    old, initial = frozen(SOURCE, u-1)
    new, updated = frozen(SOURCE, u)
    src, info = zip(*(checked(c, old, r) for c, r in zip(worlds(u), batch_rows(logs, u), strict=True)))
    for a, b in zip(info[::2], info[1::2]):
        require(a["external"] == b["external"] and a["market"] == b["market"], "source pairing")
    np.testing.assert_array_equal(new[3][:-2], old[3])
    np.testing.assert_array_equal(new[3][-2:], np.stack([e.tape["history"][:8].sum((0, 1)) for e in src[::2]]))
    record = logs["updates"][u-1]
    pairs, reports = zip(*(paired_gradient(old[0], a, b) for a, b in zip(src[::2], src[1::2])))
    for report, logged in zip(reports, record["pair"], strict=True):
        for k in ("severe", "source_area_gap"):
            np.testing.assert_array_equal(report[k], logged[k])
        for k in ("norm", "contribution_norm", "max_error"):
            np.testing.assert_allclose(report[k], logged[k], rtol=1.e-8, atol=1.e-13)
    raw, actual = sum(pairs), sum(unit(g) for g in pairs)/2
    step = vector(old[0])-vector(new[0])
    torch.testing.assert_close(step, .04*actual, rtol=1.e-9, atol=1.e-13)
    np.testing.assert_allclose([float(raw.norm()), float(actual.norm()), float(step.norm()),
                                float(unit(raw) @ unit(actual))],
                               [record[k] for k in ("raw_norm", "direction_norm", "delta", "cosine")],
                               rtol=1.e-9, atol=1.e-12)
    ref = transfer.PrefixKL([t for e in src for t in e.traces], old[0])
    joint, match = matched(old[0], new[0], raw, ref)
    models = dict(actual=new, before=(old[0], *new[1:]))
    if joint is not None:
        models["joint"] = (joint, *new[1:])
    doc = dict(initial=initial, updated=updated, source=info, reports=reports, match=match,
               step_error=float((step-.04*actual).abs().max()), raw_cosine=record["cosine"],
               kl={k: ref.terms(model[0]) for k, model in models.items()})
    return models, doc


def successor(case, models, row, out):
    base, info = checked(case, models["actual"], row)
    ref = transfer.PrefixKL(base.traces, models["actual"][0])
    trials = {}
    for name, model in models.items():
        if name == "actual":
            ep, check = base, info
        else:
            path = out/f"s{row['update']:05d}_{row['index']}_{row['arm']}_{name}.npz"
            ep, check = checked(case, model, row, path)
            require(check["external"] == info["external"] and check["market"] == info["market"],
                    "different successor inputs")
            for k in ("rates", "history", "market", "indices"):
                np.testing.assert_array_equal(base.tape[k], ep.tape[k])
        changed = (ep.tape["x"] != base.tape["x"]).sum((1, 2))
        trials[name] = dict(**ep.row, check=check, kl=ref.terms(model[0]), changed=changed)
    return trials


def estimate(groups, sizes, denominator):
    """Stratified finite-population contrast with a known (not sampled) denominator."""
    require(groups.keys() == sizes.keys() and denominator > 0, "estimator population")
    weighted, change, variance = {}, {}, []
    for name, items in groups.items():
        n, total = len(items), sizes[name]
        require(2 <= n <= total and not weighted.keys() & items.keys(), "invalid sampling units")
        values = np.array(list(items.values()), dtype=float)
        require(np.isfinite(values).all(), "non-finite effect")
        variance.append(total**2*(1.-n/total)*values.var(ddof=1)/n)
        for u, y in items.items():
            weighted[u] = y*total/n
            change[u] = total*(values.mean()-y)/(n-1)
    point = math.fsum(weighted.values())/denominator
    se = math.sqrt(math.fsum(variance))/denominator
    omit = {u: point+delta/denominator for u, delta in change.items()}
    mass = math.fsum(map(abs, weighted.values()))
    largest = max(weighted, key=lambda u: abs(weighted[u]))
    return dict(estimate=point, sampling_se=se, descriptive95=[point-1.96*se, point+1.96*se],
                negative=sum(y < 0 for y in weighted.values()), ties=sum(y == 0 for y in weighted.values()),
                largest_update=largest, largest_absolute_share=abs(weighted[largest])/mass if mass else 0.,
                without_largest=omit[largest], delete_one=[min(omit.values()), max(omit.values())],
                without_each=omit, weighted_numerators=weighted)


def totals(rows):
    return dict(requests=sum(r["requests"] for r in rows),
                area=math.fsum(r["total"] for r in rows),
                severe=sum(int(r["backlog"] > 10000) for r in rows),
                long_drain=sum(int(r["elapsed_physical"] > 86400+900) for r in rows))


def compare(bins, rows, logs, arms):
    pop = [u for ids in bins.values() for u in ids]
    full = totals([ep for u in pop for ep in batch_rows(logs, u+1)])
    sizes = {k: len(v) for k, v in bins.items()}
    w = {d["update"]: d["spec"]["weight"] for d in rows}
    observed = {d["update"]: {k: totals([trial[k] for trial in d["trials"]]) for k in arms}
                for d in rows}
    result = dict(population=len(pop), sample=len(rows), actual=full,
                  actual_s=full["area"]/full["requests"], arms={}, contrasts={})
    for k in arms:
        denom = math.fsum(w[u]*cases[k]["requests"] for u, cases in observed.items())
        all_rows = [t[k] for d in rows for t in d["trials"]]
        result["arms"][k] = dict(
            weighted_sample_s=math.fsum(w[u]*a[k]["area"] for u, a in observed.items())/denom,
            sample_over=sum(a[k]["severe"] for a in observed.values()),
            max_backlog=max(t["backlog"] for t in all_rows),
            max_delay_s=max(t["delay"] for t in all_rows),
            source_kl_mean=np.mean([d["kl"][k] for d in rows]),
            successor_kl_mean=np.mean([t["kl"] for t in all_rows]),
            changed_deployments=sum(int(np.count_nonzero(t["changed"])) for t in all_rows))
    for left, right in (("joint", "actual"), ("actual", "before"), ("joint", "before")):
        if left not in arms:
            continue
        pair = {}
        for metric, denominator in (("area", full["requests"]), ("severe", 4*len(pop)),
                                    ("long_drain", 4*len(pop))):
            groups = {k: {u: observed[u][left][metric]-observed[u][right][metric]
                          for u in ids if u in observed} for k, ids in bins.items()}
            pair["delay_s" if metric == "area" else metric+"_rate"] = estimate(groups, sizes, denominator)
        result["contrasts"][left+"_minus_"+right] = pair
    return result


def summary(plan, rows, logs):
    require([r["spec"] for r in rows] == plan["selected"] and
            len({r["update"] for r in rows}) == len(rows), "missing or duplicated selected update")
    failures = []
    for d in rows:
        u = d["update"]
        require(u == d["spec"]["update"] and len(d["trials"]) == 4, "incomplete successor")
        if not d["match"]["ok"]:
            failures.append(u)
        expected = set(ARMS if d["match"]["ok"] else ARMS[:2])
        for t, r in zip(d["trials"], batch_rows(logs, u+1), strict=True):
            require(set(t) == expected and all(t[k][f] == r[f] for k in t for f in
                    ("arm", "index", "hash", "update", "requests")), "mismatched trial")
            require(totals([t["actual"]]) == totals([r]), "changed actual outcome")
    bins = plan["bins"]
    arms = ARMS[:2] if failures else ARMS
    groups = {name: compare({name: ids}, [d for d in rows if d["update"] in ids], logs, arms)
              for name, ids in bins.items()}
    groups["pooled"] = compare(bins, rows, logs, arms)
    return dict(status="incomplete_joint" if failures else "paired", unmatched=failures, groups=groups,
                max_error=max([v["max_error"] for d in rows for v in d["source"]]+
                              [v["check"]["max_error"] for d in rows for t in d["trials"] for v in t.values()]),
                max_step_error=max(d["step_error"] for d in rows))


def main(argv=None):
    cli = argparse.ArgumentParser(allow_abbrev=False)
    cli.add_argument("--run", required=True)
    cli.add_argument("--workers", type=int, default=1, choices=(1,))
    args = cli.parse_args(argv)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    start_time = time.perf_counter()
    meta, _ = origin.training_sources()
    source = folder(SOURCE)
    require({k: digest((source/k).read_bytes()) for k in LEDGERS} == LEDGERS, "changed H6 ledger")
    logs = history.prefix(source, LAST+1, ARGS.seed, LAST+1)
    plan = census(logs)
    files = [Path(__file__), Path(transfer.__file__), Path(history.__file__),
             Path(origin.__file__), Path(history.__file__).with_name("WEIGHTTEST.md")]
    out = start(args)
    cfg = read(out/"run.json")
    version = origin.verify_version(meta, SOURCE, cfg)
    require(cfg["argv"][1:3] == ["study192", "weighttest"] and "weighttest" in version["added_commands"],
            "use committed project command")
    write(out/"inputs.json", dict(plan=plan, source=SOURCE, sha=LEDGERS, prefix=logs["info"],
                                  version=version, files={p.name: digest(p.read_bytes()) for p in files}))
    rows, row_sha = [], {}
    for spec in plan["selected"]:
        u, then = spec["update"], time.perf_counter()
        try:
            models, doc = directions(logs, u)
            doc.update(spec=spec, update=u)
            write(out/f"source_{u}.json", doc)
            cases = zip(worlds(u+1), batch_rows(logs, u+1), strict=True)
            doc["trials"] = [successor(c, models, r, out) for c, r in cases]
            doc["seconds"] = time.perf_counter()-then
            write(out/f"row_{u}.json", doc)
            row_sha[u] = digest((out/f"row_{u}.json").read_bytes())
            rows.append(doc)
            print(u, spec["stratum"], "matched", doc["match"]["ok"], len(rows), "of", len(plan["selected"]),
                  "seconds", round(doc["seconds"], 2), "elapsed", round(time.perf_counter()-start_time, 1),
                  flush=True)
        except Exception as exc:
            write(out/"error.json", dict(spec=spec, completed=list(row_sha), error=repr(exc)))
            raise
    report = summary(plan, rows, logs)
    report.update(seconds=time.perf_counter()-start_time, row_sha=row_sha,
                  input_sha=digest((out/"inputs.json").read_bytes()), run_sha=digest((out/"run.json").read_bytes()))
    write(out/"summary.json", report)
    print(report["status"], "unmatched", report["unmatched"], "seconds", round(report["seconds"], 1), flush=True)
