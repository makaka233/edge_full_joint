"""Read-only H7 STOP/replication audit, updates 897..1280. No simulator steps or training.

python -B -m research.REBUILD192.after_entry --out after_entry_a
"""
import argparse
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import subprocess
import time
from types import SimpleNamespace
from unittest.mock import patch

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
import torch

from simulation import world192
from simulation.catalog192 import BUS, M, draw, key, provision
from training import admission192 as login, bracket192, ensemble192
from training.mixture192 import Mixture
from .assignment_floor import BASE, ROOT, STEP, bounds, count_short, read, recover, require
from .availability_audit import low_priority, opening_cpu
from .last_coverage import last_cells

OLD = BASE/"h7_login"
FROM, THROUGH, SEED = 897, 1280, 192941
RUN_SHA = "f3ccc10323fb3d80dd6b3446d21343442a98f66acd134245925316dcf5ad5cee"
DLL_SHA = "423c680b726b21f4022bd49fb7b6dcf48efacb9c16ff3f1ba68bf70f79f92d54"
CPU, WIRE = [3, 5, 7, 9], [4, 6, 8, 10]
TOL = 2.e-10


def encode(x):
    return json.dumps(x, allow_nan=False, default=lambda y:y.tolist() if isinstance(y, np.ndarray) else y.item())


def save(path, data):
    with path.open("x", encoding="utf8") as f:
        f.write(encode(data)+"\n")


def fingerprint(path):
    return sha256(path.read_bytes()).hexdigest()


def audit_inputs(sources):
    meta = json.loads(read(OLD/"run.json", sources))
    require(fingerprint(OLD/"run.json") == RUN_SHA, "not registered H7")
    dll = BASE/"native"/meta["dll"]
    require(fingerprint(dll) == DLL_SHA, "original library required, will not compile")
    read(dll, sources)
    for name, stamp in meta["hashes"].items():
        folder = "simulation/edge192" if name.endswith((".cpp", ".hpp")) else (
            "simulation" if name in ("catalog192.py", "world192.py") else "training")
        data = read(ROOT/folder/name, sources)
        require(sha256(data).hexdigest() == stamp, "source changed "+name)
    for name in ("after_entry.py", "AFTER_ENTRY.md", "availability_audit.py", "last_coverage.py",
                 "assignment_floor.py", "cap_bound.py"):
        read(Path(__file__).with_name(name), sources)
    read(ROOT/"tests/test_after_entry192.py", sources)
    logs = [json.loads(z) for z in read(OLD/"episodes.jsonl", sources, 4*THROUGH).splitlines()]
    updates = [json.loads(z) for z in read(OLD/"updates.jsonl", sources, THROUGH).splitlines()]
    for u in range(FROM, THROUGH+1):
        batch = logs[4*u-4:4*u]
        row = updates[u-1]
        require(row["update"] == u and row["peak"] == max(x["backlog"] for x in batch), "batch mismatch")
        for j, r in enumerate(batch):
            i = key("fit", SEED, ("estate", u, j//2))
            require((r["update"], r["index"], r["arm"], r["seed"], r["steps"], r["split"]) ==
                    (u, i, j%2, SEED, 12, "fit") and
                    (r["hash"], r["requests"]) == (batch[j^1]["hash"], batch[j^1]["requests"]),
                    "H7 stream identity")
    return dll, meta["revision"], logs[4*(FROM-1):]


def read_episode(r, sources):
    file = OLD/f"e{r['update']:05d}_{r['index']}_{r['arm']}.npz"
    with np.load(io.BytesIO(read(file, sources)), allow_pickle=False) as z:
        a = {k:z[k] for k in ("x", "paths", "count", "logp", "rates", "frames", "history", "exposure", "load")}
        if r["backlog"] > 10000 and z["frames"][:STEP, 4].max() > 10000:
            a.update({k:z[k] for k in ("market", "opening", "indices")})
    last_cells(a["x"], a["paths"], a["count"])
    a["offsets"] = np.r_[0, a["count"].cumsum()]
    f = a["frames"]
    require(len(f) == STEP*12 and int(f[:, 4].max()) == r["backlog"] and
            int(f[:, 0].sum()) == int(f[:, 1].sum()) == r["requests"] and f[-1, 23] == 0
            and len(a["logp"]) == len(a["paths"]) and np.isfinite(a["logp"]).all()
            and np.all(a["logp"] <= 0.), "episode inventory")
    np.testing.assert_array_equal(f[:, 0], a["history"].sum((1, 2)))
    np.testing.assert_array_equal(f[:, 23], (f[:, 0]-f[:, 1]).cumsum())
    np.testing.assert_allclose(a["exposure"].sum(1), f[:, 3].reshape(12, STEP).sum(1), rtol=2.e-8, atol=1.e-7)
    np.testing.assert_allclose(f[:, 3].sum(), r["total"], rtol=2.e-8)
    return a


def extras(s, cells, stage):
    """Additional sites ignoring future coverage. Exact on a full unpinned X."""
    ok = ~cells[stage].astype(bool)
    for budget in (s.ram, s.disk):
        ok &= budget[M:]-budget[:M].astype(np.int64)@cells >= budget[stage]
    return ok


def support(s, matrices, t, stage, entry):
    """Pin superset at each host. Feasible with the superset implies feasible with actual pins."""
    x = matrices[t]
    lower = np.logical_or.reduce(matrices[:t+1], axis=0) if t and entry else x
    return extras(s, lower, stage), extras(s, x, stage)


def risk_steps(f):
    peaks = f[:, 4].reshape(-1, STEP).max(1)
    return np.arange(min(len(peaks), 1+int(np.sum(np.maximum.accumulate(peaks) <= 10000))))


def mark(s, a, r, t, cpu):
    x = a["x"][t]
    rate = a["rates"][t].sum(0)[BUS]
    frac = x*s.work*rate[:, None]/x.sum(1, keepdims=True)/cpu
    load = a["load"][t, :s.n]
    np.testing.assert_allclose(frac.sum(0), load, rtol=2.e-10, atol=1.e-8)
    j = int(load.argmax())
    i = int(frac[:, j].argmax())
    f = a["frames"][t*STEP:t*STEP+STEP]
    entry = int(a["frames"][t*STEP-1, 4]) if t else 0
    a0, a1 = a["offsets"][t:t+2]
    ids = a["paths"][a0:a1-1]//s.n
    first = np.full(M, len(ids))
    np.minimum.at(first, ids, np.arange(len(ids)))
    legal, relaxed = support(s, a["x"], t, i, entry)
    lp = float(a["logp"][a1-1])
    return dict(update=r["update"], system=r["index"], arm=r["arm"], t=int(t), entry=entry,
                peak=int(f[:, 4].max()), severe=bool(f[:, 4].max() > 10000),
                step_area=f[:, 3].sum(), requests=int(f[:, 0].sum()), node=j, stage=i, predicted=rate[i],
                rho=load[j], own=frac[i, j], first=int(first[i]), cells=len(ids), copies=int(x[i].sum()),
                last=bool(first[i] == len(ids)-1), earliest_stop=bool(first.max() == len(ids)-1),
                logp_stop=lp, p_stop=np.exp(lp), log_proves_free=lp < 0.,
                certified=int(legal.sum()), relaxed=int(relaxed.sum()),
                actual_dominant=int(a["exposure"][t].argmax()))


def physical(s, a, row, tape):
    """Post-outcome validation, not an input to the risk flag."""
    cdf, caps = tape
    t, i, j = row["t"], row["stage"], row["node"]
    arrivals = recover("fit", s.index, a["history"], cdf, t)
    _, b, size, _ = arrivals
    supply = caps[t*STEP:t*STEP+STEP, :s.n]*900.
    bound = bounds(a["x"][t], s.work, supply, key("fit", s.index, ("S", 0)), arrivals)
    actual = bound["assigned_frame_mi"].sum(0)[:, j]
    people = size[b == BUS[i]]
    full = supply.sum(0)/s.work[i]
    pre = caps[t*STEP, :s.n]/s.work[i]
    x = a["x"][t, i].astype(bool)
    require(bound["fixed_s"].max() <= row["peak"], "bound exceeds physical backlog")
    return dict(actual_synthetic_stage=int(actual.argmax()), share=actual[i]/actual.sum(),
                area_share=a["exposure"][t, j]/a["exposure"][t].sum(), business=int(BUS[i]),
                observed_rate=len(people)/7200., observed_size_rate=people.sum()/7200.,
                stage_requests=len(people), assigned_nodes=np.flatnonzero(x), current_rate=pre[x].sum(),
                mean_rate=full[x].sum()/7200., fastest_node=int(full.argmax()),
                fastest_rate=full.max()/7200., fastest_current_node=int(pre.argmax()),
                best_single_shortage=count_short(people, full.max()), any_s=int(bound["any_s"].max()),
                fixed_s=int(bound["fixed_s"].max()))


def sign_stats(values):
    a = np.asarray(values, dtype=float)
    require(a.ndim == 1 and np.isfinite(a).all(), "invalid deltas")
    return dict(legal=len(a), minimum=a.min() if len(a) else None, maximum=a.max() if len(a) else None,
                negative=int((a < 0).sum()), zero=int((a == 0).sum()), positive=int((a > 0).sum()),
                clear_negative=int((a < -TOL).sum()), near_zero=int((np.abs(a) <= TOL).sum()),
                clear_positive=int((a > TOL).sum()))


def row_mass(logits, mask, focus):
    legal = np.flatnonzero(mask)
    hit = np.flatnonzero(mask & focus)
    require(len(legal) and np.isfinite(logits[legal]).all(), "bad categorical support")
    if not len(hit):
        return dict(p=0., logp=None)
    lp = float(np.logaddexp.reduce(logits[hit])-np.logaddexp.reduce(logits[legal]))
    return dict(p=float(np.exp(lp)), logp=lp)


def terms(b, c, d):
    products = d*c
    parts = dict(static=b, count=products[:, :3].sum(1), cpu=products[:, CPU].sum(1),
                 wire=products[:, WIRE].sum(1))
    logits = b+np.einsum("ij,ij->i", d, c)
    np.testing.assert_allclose(sum(parts.values()), logits, rtol=1.e-11, atol=1.e-10)
    return logits, parts


def cold_point(k, stage, n, tr, b, c, full, delta):
    """All legal sites of one row. Exclude STOP only for the conditional diagnostic."""
    mask = tr.mask[k]
    d = tr.dynamic[k]
    logits, parts = terms(b, c, d)
    focus = np.arange(len(mask))//n == stage
    cells = np.flatnonzero(mask & focus)
    ids = cells % n
    raw = d[cells, 3]+d[cells, 5]
    np.testing.assert_allclose(raw, delta[ids], rtol=2.e-10, atol=TOL)
    mass = row_mass(logits, mask, focus)
    if len(cells):
        np.testing.assert_allclose(mass["logp"], np.logaddexp.reduce(full[k, cells]), rtol=0., atol=1.e-7)
    no_stop = mask.copy()
    no_stop[-1] = False
    conditional = row_mass(logits, no_stop, focus) if no_stop.any() else None
    omit = {name:row_mass(logits-val, mask, focus) for name, val in parts.items()}
    target = row_mass(logits-np.where(focus, parts["cpu"], 0.), mask, focus)
    return dict(k=k, choice=int(tr.ids[k]), slots=ids, delta_cpu=raw, sign=sign_stats(raw),
                components={name:val[cells] for name, val in parts.items()}, logits=logits[cells],
                logp=full[k, cells], mass=mass, if_continue=conditional,
                stop_legal=bool(mask[-1]), p_stop=np.exp(full[k, -1]),
                without=omit, without_target_cpu=target)


def nominal_addition(load, work_per_site, installed, sites):
    """Nominal synchronous load at the same observed rates, without changing the trace."""
    k = int(installed.sum())
    require(k >= 1, "covered row required")
    ix = np.asarray(sites, int)
    require(not installed[ix].any(), "already installed site")
    after = np.broadcast_to(load-work_per_site*installed/(k*(k+1)), (len(ix), len(load))).copy()
    after[np.arange(len(ix)), ix] += work_per_site[ix]/(k+1)
    return after.max(1)


def after_summary(points):
    eligible = [v for v in points if v["sign"]["legal"] > 0]
    final = points[-1]
    return dict(after_prefixes=len(points), with_legal_sites=len(eligible),
                legal_candidate_visits=sum(v["sign"]["legal"] for v in eligible),
                negative_visits=sum(v["sign"]["negative"] for v in eligible),
                clear_negative_visits=sum(v["sign"]["clear_negative"] for v in eligible),
                decreasing_prefixes=sum(v["sign"]["clear_negative"] > 0 for v in eligible),
                all_increasing_prefixes=sum(v["sign"]["minimum"] > TOL for v in eligible),
                min_cpu=min((v["sign"]["minimum"] for v in eligible), default=None),
                first_after=points[0]["mass"]["p"], max_probability=max(v["mass"]["p"] for v in points),
                sum_probability=sum(v["mass"]["p"] for v in points),
                terminal_probability=final["mass"]["p"], terminal_if_continue=final["if_continue"],
                terminal_sign=final["sign"], terminal_without=final["without"],
                terminal_without_target_cpu=final["without_target_cpu"])


@torch.no_grad()
def cold(s, a, row, caps, params):
    net, _, response, counts, beta = params
    i, n = row["stage"], s.n
    zero = np.zeros_like(a["x"][0])
    w = SimpleNamespace(s=s, pins=zero, previous=zero, cached=zero, t=0,
                        residual=np.zeros((caps.shape[1], 2)), last=None, caps=caps[:1])
    w.check = lambda x:world192.World.check(w, x)
    np.testing.assert_array_equal(login.sensor(s), a["opening"])
    rate = login.rates(a["opening"], beta)
    np.testing.assert_array_equal(rate, a["rates"][0])
    market, ids = ensemble192.integrate("fit", s.index, counts, rate.sum(0))
    np.testing.assert_array_equal(market, a["market"])
    np.testing.assert_array_equal(ids, a["indices"])
    source = key("fit", s.index, ("actor", SEED, row["arm"], 0))
    tr, err = bracket192.policy(w, net, response, rate, np.random.default_rng(source), market)
    for name, actual in (("x", tr.x), ("load", tr.load)):
        np.testing.assert_array_equal(actual, a[name][0])
    for name, actual in (("paths", tr.ids), ("logp", tr.logp)):
        np.testing.assert_array_equal(actual, a[name][:a["count"][0]])
    require(err <= 1.e-7 and tr.x[i].sum() == 1, "replay or singleton assumption")
    b, c = (v.numpy() for v in net(tr.z))
    full = tr.replay(net)[1].numpy()
    mix = Mixture(s.work, caps[0, :n], response.table[0], market)
    points = []
    for k, j in enumerate(tr.ids):
        if k >= row["first"]:
            points.append(cold_point(k, i, n, tr, b, c, full, mix.delta()[i]))
        if j != M*n:
            mix.add(*divmod(j, n))
    end = points[-1]
    np.testing.assert_array_equal(end["slots"], np.flatnonzero(extras(s, tr.x, i)))
    require(len(end["slots"]) == row["certified"] == row["relaxed"], "cold support")
    info = after_summary(points[1:])
    sites = end["slots"]
    alt = nominal_addition(tr.load[:n], row["predicted"]*s.work[i]/caps[0, :n], tr.x[i], sites)
    info.update(arm_key=source, error=err, at_selection=points[0]["mass"],
                terminal_sites=sites, predicted_max_if_added=alt, min_after=alt.min() if len(alt) else None,
                fit_count=int((alt <= 1.).sum()), fit_mass=np.exp(end["logp"][alt <= 1.]).sum())
    return info, points


def warm(s, a, row, caps, params):
    """No imputed hot state. Evaluate only unmasked CPU features and certified subsets."""
    t, i, n = row["t"], row["stage"], s.n
    start, end = a["offsets"][t:t+2]
    ids, lp = a["paths"][start:end], a["logp"][start:end]
    require(row["copies"] == 1, "post-entry mass bound assumes a single occurrence")
    lower, upper = support(s, a["x"], t, i, row["entry"])
    mix = Mixture(s.work, caps[t*STEP, :n], params[2].table[0], a["rates"][t].sum(0)[None])
    x = np.zeros_like(a["x"][t])
    points = []
    for k, j in enumerate(ids):
        if k > row["first"]:
            relaxed = extras(s, x, i)
            require(j//n != i and not (lower & ~relaxed).any(), "invalid bound")
            values = mix.delta()[i]
            points.append(dict(k=k, choice=int(j), selected_logp=lp[k], row_prob_upper=-np.expm1(lp[k]),
                certified_sites=np.flatnonzero(lower), relaxed_sites=np.flatnonzero(relaxed),
                relaxed_cpu=values[relaxed], certified=sign_stats(values[lower]), relaxed=sign_stats(values[relaxed])))
        if j != M*n:
            x.flat[j] = 1
            mix.add(*divmod(j, n))
    np.testing.assert_array_equal(x, a["x"][t])
    np.testing.assert_array_equal(points[-1]["relaxed_sites"], np.flatnonzero(upper))
    np.testing.assert_allclose(mix.load[0], a["load"][t, :n], rtol=1.e-10, atol=1.e-8)
    return dict(selected_cell_p=np.exp(lp[row["first"]]), first_upper=points[0]["row_prob_upper"],
                second_upper=points[min(len(points)-1, 1)]["row_prob_upper"],
                last_upper=points[-1]["row_prob_upper"], certified=points[-1]["certified"],
                relaxed=points[-1]["relaxed"], terminal_relaxed_sites=np.flatnonzero(upper),
                terminal_certified_sites=np.flatnonzero(lower)), points


def classify(row):
    return dict(all=True, cold=row["t"] == 0, hot=row["t"] != 0, last=row["last"],
                top_two=row["first"] < 2, first_legal_stop=row["earliest_stop"],
                free_stop=row["log_proves_free"], same_row_certified=row["certified"] > 0,
                no_same_row=row["relaxed"] == 0, unknown=row["certified"] == 0 < row["relaxed"],
                own_gt1=row["own"] > 1., own_gt1_free=row["own"] > 1. and row["certified"] > 0,
                own_gt1_1_free=row["own"] > 1.1 and row["certified"] > 0,
                any_s=row["any_s"] > 10000, fixed_s=row["fixed_s"] > 10000,
                any_s_free=row["any_s"] > 10000 and row["certified"] > 0,
                matched_cpu=row["node"] == row["actual_dominant"],
                sufficient_prediction=row["predicted"] >= row["observed_size_rate"])


def confusion(risk, threshold):
    def stats(q):
        true = sum(r["severe"] for r in q)
        return dict(n=len(q), hit=true, false=len(q)-true)
    alerts = [r for r in risk if r["rho"] > threshold]
    eligible = [r for r in alerts if r["certified"] > 0]
    return dict(threshold=threshold, steps=len(risk), severe=sum(r["severe"] for r in risk),
                missed=sum(r["severe"] and r["rho"] <= threshold for r in risk),
                alerts=stats(alerts), cold=stats([r for r in alerts if not r["t"]]),
                warm=stats([r for r in alerts if r["t"]]), certified=stats(eligible),
                free_stop=stats([r for r in alerts if r["log_proves_free"]]),
                own_certified=stats([r for r in eligible if r["own"] > threshold]),
                earliest_own=stats([r for r in eligible if r["own"] > threshold and r["earliest_stop"]]))


def development(sources):
    """Separate check on fixed panels, not additional training examples."""
    report = {}
    streams = {}
    panels = [(g, u, (36,)) for g, last in ((6, 1536), (7, 1000), (8, 512))
              for u in (48, 512, 1000, 1536) if u <= last]
    panels.append((7, 1000, (0, 24)))
    for group, update, starts in panels:
        n, total, alerts = 0, 0, []
        for first in starts:
            folder = BASE/("h8_repeat_36_48" if (group, update) == (8, 48)
                           else f"h{group}_dev_{first}_{update}")
            labels = json.loads(read(folder/"summary.json", sources))["results"]
            label = {6:"h6_joint", 7:"h7_login", 8:"h8_balance"}[group] + f"-{update}-base"
            require(label in labels, "panel mismatch")
            for ix in range(first, first+(8 if first == 36 else 12)):
                ref = json.loads(read(folder/f"{ix}.json", sources))[label][0]
                path = folder/f"{ix}_{label}_0.npz"
                with np.load(io.BytesIO(read(path, sources)), allow_pickle=False) as a:
                    f = a["frames"]
                    load = a["load"][:, :a["x"].shape[2]].max(1)
                    tag = (ref["hash"], ref["requests"], sha256(a["history"].tobytes()).hexdigest())
                require(streams.setdefault(ix, tag) == tag and f[:, 4].max() == ref["backlog"]
                        and f[:, 0].sum() == f[:, 1].sum() == ref["requests"], "dev population")
                for t in risk_steps(f):
                    high = f[t*STEP:t*STEP+STEP, 4].max() > 10000
                    n += 1
                    total += int(high)
                    if high or load[t] > 1.:
                        alerts.append(dict(ix=ix, step=t, severe=high, rho=load[t]))
        report[f"h{group}_{update}_{'long' if first == 36 else 'day'}"] = dict(
            n=n, failures=total, details=alerts, thresholds=[
                dict(threshold=h, flags=sum(a["rho"] > h for a in alerts),
                     hit=sum(bool(a["severe"]) and a["rho"] > h for a in alerts))
                for h in (1., 1.1, 1.5, 2.)])
    return report


def study(sources, dest, logs):
    risk, incidents = [], []
    for j in range(0, len(logs), 2):
        s = provision(draw("fit", logs[j]["index"]))
        cap = opening_cpu(s, 12)
        prior_history = None
        tape = None
        for r in logs[j:j+2]:
            a = read_episode(r, sources)
            if prior_history is not None:
                np.testing.assert_array_equal(a["history"], prior_history)
            prior_history = a["history"]
            for t in risk_steps(a["frames"]):
                rec = mark(s, a, r, t, cap[t])
                risk.append(rec)
                if not rec["severe"]:
                    continue
                if tape is None:
                    tape = s.exogenous(12*STEP)
                    np.testing.assert_allclose(tape[1][::STEP, :s.n], cap, rtol=1.e-12, atol=1.e-10)
                source = r["update"]-1
                path = OLD/f"w{source:05d}.pt"
                params, weight = login.frozen(OLD.name, source)
                require(sha256(read(path, sources)).hexdigest() == weight, "weight changed")
                evidence = physical(s, a, rec, tape)
                fn = cold if t == 0 else warm
                info, points = fn(s, a, rec, tape[1], params)
                name = f"{r['update']}_{s.index}_{r['arm']}.json"
                incident = dict(**rec, episode_area=r["total"], **evidence, checkpoint=source,
                                detail=info, points=name)
                save(dest/name, dict(incident=incident, prefixes=points))
                incidents.append(incident)
        if (j+2) % 256 == 0:
            print(j+2, "episodes", len(risk), "steps", len(incidents), "first severe", flush=True)
    require(len(incidents) == sum(r["backlog"] > 10000 for r in logs), "incident inventory")
    for name, dataset in (("steps", risk), ("incidents", incidents),
                          ("false_gt_1", [r for r in risk if r["rho"] > 1. and not r["severe"]])):
        with (dest/(name+".jsonl")).open("x", encoding="utf8") as f:
            for item in dataset:
                f.write(encode(item)+"\n")
    area = sum(r["episode_area"] for r in incidents)
    groups = {}
    for name in classify(incidents[0]):
        sub = [r for r in incidents if classify(r)[name]]
        groups[name] = dict(episodes=len(sub), area_share=sum(r["episode_area"] for r in sub)/area)
    cold_free = [r["detail"] for r in incidents if r["t"] == 0 and r["certified"]]
    return dict(episodes=len(logs), at_risk=len(risk), area_severe_episodes=area, groups=groups,
        confusion=[confusion(risk, h) for h in (1., 1.1, 1.5, 2.)],
        replay_max_error=max(r["detail"]["error"] for r in incidents if not r["t"]),
        cold_free=dict(n=len(cold_free), max_p=max(q["max_probability"] for q in cold_free),
            max_p_stop_prefix=max(q["terminal_probability"] for q in cold_free),
            max_conditional=max(q["terminal_if_continue"]["p"] for q in cold_free),
            any_clear_cpu_reduction=sum(q["clear_negative_visits"] > 0 for q in cold_free),
            final_clear_cpu_reduction=sum(q["terminal_sign"]["clear_negative"] > 0 for q in cold_free),
            any_nominal_fit=sum(q["fit_count"] > 0 for q in cold_free)))


def main(argv=None):
    cli = argparse.ArgumentParser(allow_abbrev=False)
    cli.add_argument("--out", required=True)
    args = cli.parse_args(argv)
    require(args.out.startswith("after_entry_") and args.out.isidentifier(), "new after_entry_ name required")
    start = time.perf_counter()
    priority = low_priority()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    sources = {}
    dll, revision, logs = audit_inputs(sources)
    dest = BASE/args.out
    dest.mkdir(exist_ok=False)
    # Keep the default compiler and cache uncalled. Bind only the already checked DLL.
    require(not world192.load.cache_info().currsize, "use an independent audit process")
    with patch.object(world192, "compile_lib", return_value=dll):
        report = study(sources, dest, logs)
    require(fingerprint(dll) == DLL_SHA, "native input changed")
    report.update(first=FROM, through=THROUGH, seed=SEED, training=revision, priority=priority,
                  version=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                  dev=development(sources))
    save(dest/"sources.json", sources)
    report.update(files={p.name:fingerprint(p) for p in dest.iterdir() if p.is_file()},
                  seconds=time.perf_counter()-start)
    save(dest/"summary.json", report)
    print(encode(report["cold_free"]), flush=True)


if __name__ == "__main__":
    main()
