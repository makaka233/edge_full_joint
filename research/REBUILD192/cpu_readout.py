"""Frozen H7 CPU readout diagnostics. No physical transitions, training or compilation.

python -B -m research.REBUILD192.cpu_readout --out cpu_readout_a
"""
import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
import subprocess
import time
from types import SimpleNamespace
from unittest.mock import patch

from . import after_entry as ae  # Sets single-thread library defaults before NumPy.
from .after_entry import BASE, BUS, M, OLD, ROOT, STEP, read, require, save

import numpy as np
from scipy.stats import rankdata
import torch
from training import complement192 as comp
from training.agent192 import work_readout
from training.mixture192 import Mixture

AFTER, ARM = BASE/"after_entry_b", BASE/"complement_a"
ENTRY_SHA = "714716cdd07174412e972fe1e515132875dfb4dee1930b70b1776e9e0c0f054d"
ARM_SHA = {
    "cases_0.json": "79c4f9dbebba94a7fe18917e79d5efcb5962641b266430daa1fbda0ccac1c798",
    "cases_1.json": "05347db0085234febf35659954c95c796572b19c9cd6cfd316653c991baaa47e",
    "data_0.npz": "de09d74291f3463fe76b1da9a52b7b8412b937e34a7a35169dc30afd90d69100",
    "data_1.npz": "4ddfa13678f1f7bb73ef43bd86a43078d67f9b4621a6676ec70348b6021e34be",
    "inputs.json": "c94e2e39bdb44bb7eeebba0e52d039aeac5c686e14060e5768d2c203b88f39e1",
    "run.json": "63e49137506c55e3e4c8343b4cb2b5467ede59e0bcbd81b8fb9a351bbf4dff26",
    "summary.json": "43afbe7bf5b99bce1da1b582ba8cb120c103fdad8a4668d443e1d05415224061",
}
GRID = np.arange(513)/512.


def tables(response):
    """Transform at the grid knots, before interpolation. Only the CPU row changes."""
    h = np.maximum(0., GRID[:, None]-np.arange(32)/32.)
    fit = np.maximum(0., (h @ response.coef.T)[:, 0])
    np.testing.assert_allclose(work_readout(fit[None])[0], response.table[0], rtol=2.e-12, atol=2.e-12)
    y = np.expm1(fit)
    require(np.isfinite(y).all(), "nonfinite inverse")
    return {"H7": response.table[0].copy(), "Y": y, "F": fit}


def feature(name, delta):
    return np.arcsinh(delta) if name == "Y" else delta


def replace_cpu(d, mask, value):
    """Split a signed CPU increment matrix exactly as contextual does, with no scale."""
    ok = mask[:-1].reshape(value.shape)
    v = np.where(ok, value, 0.)
    avg = v.sum(axis=1, keepdims=True)/np.maximum(ok.sum(axis=1, keepdims=True), 1)
    out = d.copy()
    out[:-1, 3] = (v-avg).ravel()
    out[:-1, 5] = np.broadcast_to(avg, value.shape).ravel()
    out[:-1, 7:10:2] = out[:-1, 3:6:2]*(out[:-1, 0:1] > 0)
    out[-1, ae.CPU] = 0.
    return out


def snapshot(k, i, tr, b, c, value, raw, d):
    """Normalize over all competitors, including STOP whenever legal."""
    mask, n = tr.mask[k], value.shape[1]
    logits, _ = ae.terms(b, c, d)
    logp = np.full(len(mask), -np.inf)
    z = logits[mask]-logits[mask].max()
    logp[mask] = z-np.logaddexp.reduce(z)
    frozen = SimpleNamespace(mask=tr.mask, ids=tr.ids, dynamic={k:d})
    q = ae.cold_point(k, i, n, frozen, b, c, np.broadcast_to(logp, (k+1, len(logp))), value[i])
    q["table_difference"] = raw[i, q["slots"]]
    q["choice_logp"] = logp[tr.ids[k]]
    return q


def compare_points(old, new):
    """Separate changing the target CPU term from changing its competitors."""
    for name in ("static", "count", "wire"):
        np.testing.assert_array_equal(old["components"][name], new["components"][name])
    np.testing.assert_array_equal(old["slots"], new["slots"])
    np.testing.assert_allclose(old["without"]["cpu"]["p"], new["without"]["cpu"]["p"], atol=2.e-12)
    if not len(old["slots"]):
        return None
    # Log probability gain = target log-sum change minus change in the global normalizer.
    target = np.logaddexp.reduce(new["logits"])-np.logaddexp.reduce(old["logits"])
    log_change = new["mass"]["logp"]-old["mass"]["logp"]
    return dict(log_p_change=log_change, target_log_sum_change=target,
                normalizer_log_change=target-log_change,
                p_change=new["mass"]["p"]-old["mass"]["p"])


def case_summary(row, series):
    k = row["first"]
    out = {key:row[key] for key in ("update", "system", "arm", "stage", "first", "cells", "peak", "certified")}
    for name, points in series.items():
        first, terminal = points[k], points[-1]
        vals = ae.after_summary(points[k+1:])
        np.testing.assert_array_equal(terminal["slots"], row["detail"]["terminal_sites"])
        fits = np.asarray(row["detail"]["predicted_max_if_added"]) <= 1.
        vals.update(first=first["mass"], first_sign=first["sign"], p_stop=terminal["p_stop"],
                    terminal_fit_mass=np.exp(terminal["logp"][fits]).sum(),
                    path_logp=sum(p["choice_logp"] for p in points))
        out[name] = vals
    return out


@torch.no_grad()
def cold(row, log, prior_points, params, sources, dest):
    """Replay only the observed behavior trace. The diagnostic tables never sample."""
    s = ae.provision(ae.draw("fit", row["system"]))
    a = ae.read_episode(log, sources)
    require(a["market"].shape == (32, 8), "unexpected cold scenario count")
    caps = s.exogenous(12*STEP)[1]
    net, _, response, _, _ = params
    # Reuse all after_entry checks on the actor key, market, X, load and log probabilities.
    original, seen = ae.bracket192.policy, []

    def capture(*args, **kw):
        trace, error = original(*args, **kw)
        seen.append(trace)
        return trace, error

    with patch.object(ae.bracket192, "policy", capture):
        info, reference = ae.cold(s, a, row, caps, params)
    require(len(seen) == 1 and info["error"] <= 1.e-7, "behavior replay")
    tr, i, n = seen[0], row["stage"], s.n
    require(len(tr.ids) == row["cells"]+1 and len(reference) == len(prior_points), "wrong prefix count")
    for ref, old in zip(reference, prior_points):
        require(ref["k"] == old["k"] and ref["choice"] == old["choice"], "prefix mismatch")
        np.testing.assert_array_equal(ref["slots"], old["slots"])
        for key in ("logits", "logp", "delta_cpu", "p_stop"):
            np.testing.assert_allclose(ref[key], old[key], rtol=0., atol=1.e-7)
    b, c = (v.numpy() for v in net(tr.z))
    mixes = {name:Mixture(s.work, caps[0, :n], table, a["market"])
             for name, table in tables(response).items()}
    series = {name:[] for name in mixes}
    error = 0.
    for k, j in enumerate(tr.ids):
        for name, mix in mixes.items():
            raw = mix.delta()
            # Mixture.delta takes the arithmetic mean of the scenario differences first.
            value = feature(name, raw)
            d = replace_cpu(tr.dynamic[k], tr.mask[k], value)
            if name == "H7":
                np.testing.assert_allclose(d, tr.dynamic[k], rtol=2.e-10, atol=2.e-10)
                d = tr.dynamic[k]
            q = snapshot(k, i, tr, b, c, value, raw, d)
            if name == "H7":
                error = max(error, abs(q["choice_logp"]-tr.logp[k]))
            else:
                q["vs_h7"] = compare_points(series["H7"][-1], q)
            series[name].append(q)
            if j != M*n:
                mix.add(*divmod(j, n))
    require(error <= 1.e-7, "reconstructed logits differ")
    report = case_summary(row, series)
    report.update(replay_error=error, file=row["points"])
    save(dest/row["points"], dict(summary=report, series=series))
    return report


def cold_stats(cases):
    groups = {}
    for label, subset in (("all", cases), ("terminal_available", [r for r in cases if r["certified"]]),
                          ("terminal_blocked", [r for r in cases if not r["certified"]])):
        block = dict(n=len(subset))
        for name in ("H7", "Y", "F"):
            stats = {k:int(sum(r[name][k] for r in subset)) for k in
                     ("after_prefixes", "with_legal_sites", "decreasing_prefixes", "all_increasing_prefixes",
                      "legal_candidate_visits", "negative_visits")}
            for key in ("first", "max_probability", "terminal_probability", "terminal_fit_mass", "p_stop"):
                def get(r, entry):
                    v = r[entry][key]
                    return v["p"] if key == "first" else v
                vals = [get(r, name) for r in subset]
                stats[key] = dict(median=np.median(vals), maximum=max(vals),
                    increased=sum(int(get(r, name)>get(r, "H7")) for r in subset))
            block[name] = stats
        groups[label] = block
    return groups


def ratio(n, d):
    return float(n/d) if d else None


def direction(pred, actual, stable):
    """Compare changes versus the original deployment, never count self-comparison."""
    down, better = pred < 0., actual < 0.
    err = np.sign(pred) != np.sign(actual)
    return dict(n=len(pred), stable=int(stable.sum()), stable_rate=ratio(stable.sum(), len(pred)),
                lower=int(down.sum()), physical_better=int(better.sum()),
                errors=int(err.sum()), error_rate=ratio(err.sum(), len(err)),
                missed=int((~down & better).sum()), false_gain=int((down & ~better).sum()),
                flat=int((pred == 0.).sum()), stable_lower=int(stable[down].sum()),
                stable_given_lower=ratio(stable[down].sum(), down.sum()),
                lower_given_stable=ratio(stable[down].sum(), stable.sum()))


def ordering(score, cpu):
    """Tie-aware Spearman and pairwise inversion frequency."""
    x, y = rankdata(score), rankdata(cpu)
    a, b = np.triu_indices(len(score), 1)
    product = np.sign(x[a]-x[b])*np.sign(y[a]-y[b])
    good, bad = int((product > 0).sum()), int((product < 0).sum())
    return dict(n=len(score), spearman=(float(np.corrcoef(x, y)[0, 1]) if np.ptp(x)*np.ptp(y) else None),
                concordant=good, discordant=bad, tied=len(a)-good-bad,
                pair_error_rate=ratio(bad, good+bad))


def compare_actions(actions, score, cpu, cost, stable):
    """All scores are relative to action 0. Keep the baseline in the choice set."""
    sizes = np.array([len(a) for a in actions])
    require(actions[0] == () and score[0] == 0 and len(set(actions)) == len(actions), "bad action set")
    actual = cpu-cpu[0]
    lookup = {a:j for j, a in enumerate(actions)}
    rank = rankdata(score, method="min")
    cpu_rank = rankdata(cpu, method="min")
    cost_rank = rankdata(cost, method="min")

    def describe(j):
        return dict(add=actions[j], change=score[j], rank=rank[j], cpu_rank=cpu_rank[j], cpu=cpu[j],
                    cost_rank=cost_rank[j], cost=cost[j], stable=bool(stable[j]))

    def path(j):
        # Both sequential orders for a pair. Recompute the second edge before asinh.
        return [dict(first=describe(lookup[(i,)]), remaining=score[j]-score[lookup[(i,)]],
                     remaining_cpu=cpu[j]-cpu[lookup[(i,)]]) for i in actions[j]] if sizes[j] == 2 else []

    best_cpu = np.flatnonzero(cpu_rank == 1)
    best_readout = np.flatnonzero(rank == 1)
    out = dict(all=ordering(score, cpu), all_stable_rate=float(stable.mean()),
               selected=[describe(j) for j in best_readout],
               selected_stable_rate=float(stable[best_readout].mean()),
               cpu_best=[dict(**describe(j), paths=path(j)) for j in best_cpu],
               cost_best=[describe(j) for j in np.flatnonzero(cost_rank == 1)])
    for label, keep in (("changed", sizes > 0), ("single", sizes == 1), ("pair", sizes == 2)):
        ids = np.flatnonzero(keep)
        winners = ids[score[ids] == score[ids].min()]
        out[label] = dict(vs_base=direction(score[ids], actual[ids], stable[ids]),
                          order=ordering(score[ids], cpu[ids]), best=[describe(j) for j in winners])
    edges = [(lookup[(i,)], j) for j, a in enumerate(actions) if len(a) == 2 for i in a]
    a, b = np.array(edges).T
    out["second_edges"] = direction(score[b]-score[a], cpu[b]-cpu[a], stable[b])
    return out


def values(loads, table):
    """Compare final matrices, with all CPU sites at the same start-of-step supply."""
    v = np.interp(loads/(1.+loads), GRID, table)
    return v.sum(axis=1), (v-v[0]).sum(axis=1)


def verify_ledger(rows, f, history, prefix, prior_exposure):
    """Recover branch-only CPU area from completions since system start, minus prior area."""
    n = int(history.sum())
    require(n > 0 and all(r["requests"] == n for r in rows), "request denominator")
    np.testing.assert_array_equal(f[:, :, 0], np.broadcast_to(history.sum((1, 2)), f[:, :, 0].shape))
    np.testing.assert_array_equal(f[:, -1, 23], 0)
    np.testing.assert_array_equal(f[:, :, 1].sum(1), n+prefix[-1, 23])
    np.testing.assert_array_equal(f[:, :, 4].max(1), [r["peak"] for r in rows])
    cpu = np.array([r["cpu"] for r in rows])
    cost = np.array([r["cost"] for r in rows])
    total = np.array([r["row"]["cpu_wire_radio"][0]*r["row"]["requests"] for r in rows])
    np.testing.assert_allclose(total, prefix[:, 8].sum()+f[:, :, 8].sum(1), rtol=2.e-11, atol=1.e-7)
    err = abs(total-prior_exposure-cpu*n)
    require(err.max() <= 1.e-4, "CPU area did not close")
    np.testing.assert_allclose(cost*n, f[:, :, 3].sum(1), rtol=2.e-10, atol=1.e-7)
    np.testing.assert_allclose(cost*n+prefix[:, 3].sum(), [r["row"]["total"] for r in rows],
                               rtol=2.e-8, atol=1.e-7)
    np.testing.assert_allclose(f[:, -1, 19]-900*(len(prefix)+len(history)), [r["extra"] for r in rows],
                               rtol=2.e-10, atol=1.e-7)
    stable = np.array([r["peak"] <= 10000 and r["extra"] <= 900 for r in rows])
    np.testing.assert_array_equal(stable, [r["stable"] for r in rows])
    require(len({r["row"]["hash"] for r in rows}) == 1, "changed external requests")
    return cpu, cost, stable, err.max()


def arm_scan(arm, s, response, original, get, dest):
    records = json.loads(get(f"cases_{arm}.json"))
    require(sha256(original).hexdigest() == records["input_sha"], "different training archive")
    rows = records["records"]
    t, i, n = comp.T, comp.ROW, s.n
    a, z = t*STEP, (t+1)*STEP
    with np.load(io.BytesIO(original), allow_pickle=False) as src, \
            np.load(io.BytesIO(get(f"data_{arm}.npz")), allow_pickle=False) as raw:
        actions = [tuple(r["add"]) for r in rows]
        x, history, caps, f = (raw[k] for k in ("actions", "history", "caps", "frames"))
        require(actions == comp.choices(s, raw["pins"], x[0], i), "incomplete legal interventions")
        np.testing.assert_array_equal(x[0], src["x"][t])
        np.testing.assert_array_equal(raw["previous"], src["x"][t-1])
        np.testing.assert_array_equal(history, src["history"][:z])
        np.testing.assert_array_equal(caps, s.exogenous(12*STEP)[1][:z])
        expected = np.broadcast_to(x[0], x.shape).copy()
        for j, sites in enumerate(actions):
            for site in sites:
                expected[j, i, site] = 1
        np.testing.assert_array_equal(x, expected)
        cpu, cost, stable, err = verify_ledger(rows, f, history[a:], src["frames"][:a],
                                               src["exposure"][:t, :n].sum())
        rates = dict(predicted=src["rates"][t].sum(0), realized=history[a:].sum((0, 1))/7200.)
        load = src["load"][t, :n]
    result = dict(n=len(rows), stable=int(stable.sum()), max_cpu_error_seconds=err,
                  hash=rows[0]["row"]["hash"], requests=rows[0]["requests"], rates=rates)
    detail = [dict(add=r["add"], cpu=r["cpu"], cpu_change=r["cpu"]-cpu[0], cost=r["cost"],
                   cost_change=r["cost"]-cost[0], peak=r["peak"], extra=r["extra"],
                   stable=r["stable"]) for r in rows]
    for when, forecast in rates.items():
        scale = (s.work/caps[a, :n])*forecast[BUS, None]
        loads = (scale*x/x.sum(2, keepdims=True)).sum(1)
        if when == "predicted":
            np.testing.assert_allclose(loads[0], load, rtol=1.e-11, atol=1.e-11)
        np.testing.assert_allclose(loads, [r[when]["loads"] for r in rows], rtol=2.e-12, atol=2.e-12)
        result[when] = {}
        for name, grid in tables(response).items():
            total, delta = values(loads, grid)
            if name == "H7":
                np.testing.assert_allclose(total, [r[when]["value"] for r in rows], rtol=2.e-12, atol=2.e-12)
            result[when][name] = compare_actions(actions, delta, cpu, cost, stable)
            for j, item in enumerate(detail):
                item.setdefault(when, {})[name] = dict(value=total[j], difference=delta[j],
                                                         feature=feature(name, delta[j]))
    save(dest/f"arm_{arm}.json", dict(records=detail, summary=result))
    return result


def checked(path, digest, sources):
    raw = read(path, sources)
    require(sha256(raw).hexdigest() == digest, "input changed "+str(path))
    return raw


def main(argv=None):
    cli = argparse.ArgumentParser(allow_abbrev=False)
    cli.add_argument("--out", required=True)
    name = cli.parse_args(argv).out
    require(name.startswith("cpu_readout_") and name.isidentifier(), "new cpu_readout_ directory required")
    started = time.perf_counter()
    priority = ae.low_priority()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    sources = {}
    meta = json.loads(checked(AFTER/"summary.json", ENTRY_SHA, sources))

    def after(file):
        return checked(AFTER/file, meta["files"][file], sources)

    def get(file):
        return checked(ARM/file, ARM_SHA[file], sources)

    old = json.loads(after("sources.json"))
    dll, rev, logs = ae.audit_inputs(sources)
    incidents = [json.loads(line) for line in after("incidents.jsonl").splitlines()]
    rows = [r for r in incidents if r["t"] == 0]
    require(len(incidents) == 19 and len(rows) == 13 and sum(bool(r["certified"]) for r in rows) == 8,
            "unexpected cold inventory")
    entries = {(r["update"], r["index"], r["arm"]):r for r in logs}
    registration = json.loads(get("inputs.json"))
    arm_base = json.loads(get("summary.json"))["results"]
    arm_meta = json.loads(get("run.json"))
    require(rev == meta["training"] == registration["source"] and
            (comp.SITE, comp.U, comp.T, comp.ROW) == tuple(registration[k] for k in
                ("system", "episode", "step", "row")), "wrong intervention")
    checked(ROOT/"training/complement192.py", arm_meta["hashes"]["complement192.py"], sources)
    checked(Path(__file__).with_name("COMPLEMENT.md"), registration["protocol"], sources)
    for path in (Path(__file__), Path(__file__).with_name("CPU_READOUT.md"), ROOT/"tests/test_cpu_readout192.py"):
        read(path, sources)

    def model(u):
        path = OLD/f"w{u:05d}.pt"
        prior = old[path.relative_to(ROOT).as_posix()]
        checked(path, prior, sources)
        params, weight = ae.login.frozen(OLD.name, u)
        require(weight == prior, "different checkpoint")
        return params, weight

    require(not ae.world192.load.cache_info().currsize, "use an independent audit process")
    dest = BASE/name
    dest.mkdir(exist_ok=False)
    cases, arms = [], []
    with patch.object(ae.world192, "compile_lib", return_value=dll):
        for row in rows:
            prior = json.loads(after(row["points"]))
            require(prior["incident"] == row and row["checkpoint"] == row["update"]-1, "incident mismatch")
            log = entries[row["update"], row["system"], row["arm"]]
            params, _ = model(row["checkpoint"])
            cases.append(cold(row, log, prior["prefixes"], params, sources, dest))
    params, digest = model(comp.U-1)
    require(digest == registration["weight_sha"], "different intervention checkpoint")
    s = ae.provision(ae.draw("fit", comp.SITE))
    for arm in (0, 1):
        origin = read(OLD/f"e{comp.U:05d}_{comp.SITE}_{arm}.npz", sources)
        stats = arm_scan(arm, s, params[2], origin, get, dest)
        ref = arm_base[arm]
        for label in ("single", "pair"):
            actual = stats["predicted"]["H7"][label]["vs_base"]
            require((actual["n"], actual["stable"], actual["physical_better"]) ==
                    tuple(ref[label][k] for k in ("n", "stable", "cpu_better")), "wrong physical counts")
            for when in ("predicted", "realized"):
                hit = stats[when]["H7"][label]["vs_base"]
                require(hit["n"]-hit["errors"] == ref[label][when]["sign_ok"], "H7 signs")
        arms.append(stats)
    require(arms[0]["hash"] == arms[1]["hash"] and ae.fingerprint(dll) == ae.DLL_SHA, "source drift")
    for key, value in sources.items():
        if key.startswith(OLD.relative_to(ROOT).as_posix()+"/"):
            require(old[key] == value, "changed H7 source "+key)
    save(dest/"sources.json", sources)
    report = dict(training=rev, analysis=subprocess.check_output(["git", "rev-parse", "HEAD"],
                  cwd=ROOT, text=True).strip(), priority=priority, seconds=time.perf_counter()-started,
                  files={p.name:ae.fingerprint(p) for p in dest.iterdir()},
                  selection="H7 first severe cold episodes and two selected hot arms of one training system",
                  cold=cold_stats(cases), cases=cases, arms=arms)
    save(dest/"summary.json", report)
    print(ae.encode(report["cold"]["terminal_available"]), flush=True)
    for ix, r in enumerate(arms):
        for when in ("predicted", "realized"):
            print(ix, when, ae.encode({k:dict(best=v["selected"], rho=v["all"]["spearman"],
                  mistakes=v["changed"]["vs_base"]["errors"]) for k, v in r[when].items()}), flush=True)


if __name__ == "__main__":
    main()
