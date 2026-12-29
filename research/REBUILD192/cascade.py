"""Read-only H3 28-day ledgers and static route reconstruction, no physical replay.

python -B -m research.REBUILD192.cascade --out cascade_a
"""
import argparse
import json
import os
from pathlib import Path

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"
import numpy as np
from simulation.catalog192 import BUS, FIRST, M, draw
from .long_loss import BASE, ROOT, N, F, load, read, sha, encode
from .learning_curves import require


SECONDS = 7200
SCALE_MAX = 1.5  # engine.cpp, World::admit uses 0.5 + an open uniform draw
UPDATES = (512, 1000)


def provenance(u):
    p = BASE/f"h3_dev_36_{u}"
    run = read(p/"run.json")
    label = f"h3_duration-{u}-base"
    ck = BASE/"h3_duration"/f"w{u:05d}.pt"
    require(sha(ck) == read(p/"sources.json")[label], "different checkpoint")
    for suffix in ("catalog192.py", "world192.py", "edge192/engine.cpp", "edge192/flow.hpp",
                   "edge192/processor.hpp", "edge192/decision.cpp"):
        path = ROOT/"simulation"/suffix
        require(run["hashes"][path.name] == sha(path), f"changed source {suffix}")
    return dict(revision=run["revision"], dll=run["dll"], hashes=run["hashes"],
                checkpoint=sha(ck), json={f.name: sha(f) for f in sorted(p.glob("*.json"))})


def check(s, a):
    x = a["x"]
    for v in (s.ram, s.disk):
        require(np.all(v[:M].astype(np.int64) @ x <= v[M:]), "standalone matrix capacity")
    for k, stop in enumerate(a["end"]):
        seq = a["paths"][stop-a["count"][k]:stop]
        require(seq[-1] == x[k].size and np.array_equal(np.sort(seq[:-1]), np.flatnonzero(x[k])),
                f"trace/matrix mismatch {s.index}/{k}")
    old, new, cap = a["offered"].transpose(1, 0, 2)
    require((old >= 0).all() and (new >= 0).all() and (cap > 0).all(), "work sign")
    np.testing.assert_allclose(new.sum(0), a["resources"][:, 1], rtol=1.e-8)
    np.testing.assert_allclose(a["pairs"][:, :, 1].sum(0), a["exposure"][:, :s.n].sum(0), rtol=1.e-8)
    np.testing.assert_allclose(a["measured"], ((old+new)/cap)[:, :s.n+s.edges], rtol=1.e-12)
    # Last interval includes a natural drain beyond its nominal supply.
    used = old[:-1]+new[:-1]-old[1:]
    require(np.min(used/cap[:-1]) >= -1.e-8 and np.max(used/cap[:-1]) <= 1.+1.e-8, "work balance")
    require(np.isfinite(a["load"]).all() and (a["load"] >= 0.).all(), "predicted load")
    require(a["frames"][-1, 23] == 0, "unfinished requests")


def incidents(a):
    f = a["frames"]
    q = f[:, 4]
    bad = q > 10000
    starts = np.flatnonzero(bad & ~np.r_[False, bad[:-1]])
    ends = np.flatnonzero(bad & ~np.r_[bad[1:], False])+1
    for lo, hi in zip(starts, ends, strict=True):
        peak = int(lo+np.argmax(q[lo:hi]))
        normal = np.flatnonzero(q[hi:] <= 20)
        yield dict(first=lo, last=hi-1, frames=hi-lo, peak_frame=peak, peak=q[peak],
                   back_to_10000=hi if hi < len(q) else None,
                   back_to_20=hi+normal[0] if len(normal) else None,
                   area_s=f[lo:hi, 3].sum(), share=f[lo:hi, 3].sum()/a["row"]["total"])


def stage(s, a, k, node, j):
    x = a["x"][k]
    weight = x[:, node]*s.work[:, node]*a["prediction"][k, BUS]/a["copies"][k]
    share = weight[j]/weight.sum() if weight.sum() else 0.
    end = a["end"][k]
    seq = a["paths"][end-a["count"][k]:end-1]//s.n
    return dict(stage=j, hosts=np.flatnonzero(x[j]), copies=x[j].sum(),
                first_add=int(np.flatnonzero(seq == j)[0]), additions=len(seq),
                stop_logp=a["logp"][end-1], share_of_predicted_work=share,
                stage_load=share*a["load"][k, node], predicted_rate=a["prediction"][k, BUS[j]],
                observed_rate=a["actual"][k, BUS[j]])


def route_parts(s, a, k, edge):
    """Uniform-S offered rate in Mbit/s given the full matrix and pre-action forecast."""
    p = s.paths[:, :, edge]
    rate = a["rates"][k]
    by_node = np.zeros((s.n, 8))
    np.add.at(by_node, s.entry, rate)
    w = a["x"][k]/a["copies"][k, :, None]
    pieces = {}
    for b, (lo, hi) in enumerate(zip(FIRST, FIRST[1:])):
        pieces[f"in>{lo}"] = (by_node[:, b] @ p @ w[lo])*s.mb[lo]
        for j in range(lo, hi-1):
            pieces[f"{j}>{j+1}"] = rate[:, b].sum()*(w[j] @ p @ w[j+1])*s.mb[j+1]
        pieces[f"{hi-1}>out"] = (w[hi-1] @ p @ by_node[:, b])*s.mb[M+b]
    z = s.n+edge
    load = a["load"][k, z]
    total = sum(pieces.values())
    if not total:
        require(load == 0., "missing modeled traffic")
        return dict(total_mbps=0.)
    initial_rate = total/load
    require(.61-1.e-9 <= initial_rate/s.rates[z] <= .97+1.e-9, "wire rate outside model")
    return dict(total_mbps=total, inferred_initial_mbps=initial_rate,
                shares={leg: v/total for leg, v in pieces.items() if v > 0.})


def new_ceiling(s, x, history, edge):
    """Upper bound per new request, maximizing over all selected sites at every stage.

    Use the union of sites across the interval for a multi-step bound. This
    relaxes time ordering and permits more paths than were actually possible.
    """
    path = s.paths[:, :, edge].astype(float)
    maximum = np.zeros_like(history, dtype=float)
    for b, (lo, hi) in enumerate(zip(FIRST, FIRST[1:])):
        hosts = np.flatnonzero(x[lo])
        cost = path[s.entry[:, None], hosts[None, :]]*s.mb[lo]
        for j in range(lo+1, hi):
            dst = np.flatnonzero(x[j])
            cost = (cost[:, :, None]+s.mb[j]*path[hosts[:, None], dst[None, :]]).max(1)
            hosts = dst
        maximum[:, b] = (cost+s.mb[M+b]*path[hosts[None, :], s.entry[:, None]]).max(1)
    return SCALE_MAX*np.sum(history*maximum)


def link_certificate(s, a):
    """Deterministic volume bounds for the only measured multi-step wire overload."""
    left, right, prior = 221, 226, 193
    node, edge, stage_id = 1, 12, 12
    z = s.n+edge
    radio = s.n+s.edges
    paths = s.paths[:, :, edge]
    x, pairs, e = a["x"], a["pairs"], a["exposure"]
    h = a["history"].reshape(N, F, 32, 8).sum(1)
    old, new, cap = a["offered"].transpose(1, 0, 2)
    require(s.index == 42 and s.src[edge] == node and s.dst[edge] == 32 and
            np.flatnonzero(paths.any(1)).tolist() == [node], "transit not excluded")
    require(np.all((x[prior:right, stage_id+1] > 0) <= paths[node]), "unexpected bypass")
    volume, supply = new[left:right, z].sum(), cap[left:right, z].sum()
    fresh = new_ceiling(s, x[left:right].any(0), h[left:right].sum(0), edge)
    # No path from another node uses this edge. Each entry therefore follows
    # an AP upload at node 1, or a CPU completion at node 1, without a prior hop.
    aps = np.flatnonzero(s.entry == node)
    ap_area = e[left-1, radio+aps].sum()
    require(ap_area < SECONDS, "unresolved AP carry")
    # An upload born before step 220 and still present at 221 would alone
    # contribute at least 7200 request-seconds to these two radios at step 220.
    ingress = SCALE_MAX*(h[left-1:right, aps].sum((0, 1)) @ s.mb[FIRST[:-1]])
    packet = np.array([s.mb[j+1] if j+1 < FIRST[BUS[j]+1] else s.mb[M+BUS[j]] for j in range(M)])
    possible = x[prior:right, :, node].any(0)
    other = possible.copy()
    other[stage_id] = False
    # At most one already dispatched stage per outstanding job can still
    # execute outside the union of subsequently selected stage-host cells.
    start_jobs = a["frames"][prior*F-1, 4]
    carry = SCALE_MAX*start_jobs*packet.max()
    alternate = SCALE_MAX*(pairs[other, node, 0] @ packet[other])
    basic = volume-ingress-carry-alternate
    # A tighter bound for stage 2, the first stage of speech. A request
    # born before 220 whose stage 2 finishes on CPU1 in [221,226) spent
    # all of step 220 either upstream (radio, wire, image wait) or on CPU1.
    # Charge all non-CPU exposure at step 220 plus every stage-2 CPU1
    # residence in the entire 28 days. Round the count UP, conservatively.
    j = 2
    require(j == FIRST[BUS[j]] and other[j], "stage 2 not an eligible first stage")
    area_bound = e[left-1, s.n:].sum()+pairs[j, node, 1]
    old_count = np.ceil(area_bound/SECONDS)
    later_count = h[left-1:right, :, BUS[j]].sum()
    saved = SCALE_MAX*packet[j]*max(0., pairs[j, node, 0]-old_count-later_count)
    # A request born from 221 onwards could contribute via 12@1 only if
    # born no later than the last step that can dispatch 12 to this node.
    last = left+np.flatnonzero(x[left:right, stage_id, node])[-1]
    recent = h[left:last+1, :, BUS[stage_id]].sum()*SCALE_MAX*packet[stage_id]
    bound = basic+saved-recent
    require(0 <= bound <= volume and 0 <= basic <= volume, "inconsistent contribution bounds")
    return dict(first=left, end_exclusive=right, source=node, destination=s.dst[edge], edge=edge,
                admitted_mbit=volume, supply_mbit=supply, initial_mbit=old[left, z], end_mbit=old[right, z],
                fresh_mbit_upper=fresh, older_mbit_lower=max(0., volume-fresh),
                aps=aps, previous_ap_area=ap_area, ingress_mbit_upper=ingress,
                eligible_since_193=np.flatnonzero(possible), outstanding_at_193=start_jobs,
                exceptions_mbit_upper=carry, other_stages_mbit_upper=alternate,
                stage12_to_13_basic_lower=basic, stage2_area_upper_s=area_bound,
                stage2_earlier_jobs_upper=old_count, stage2_later_births=later_count,
                stage2_whole_count=pairs[j, node, 0], stage2_discount_mbit=saved,
                last_stage12_dispatch_step=last, fresh_stage12_mbit_upper=recent,
                stage12_to_13_older_mbit_lower=bound, older_to_supply_lower=bound/supply,
                older_to_admitted_lower=bound/volume, excess_lower_mbit=bound-supply)


def resource(s, a, k, z):
    old, new, cap = a["offered"][k, :, z]
    return dict(id=z, modeled=a["load"][k, z], old=old, admitted=new, supply=cap,
                old_ratio=old/cap, admitted_ratio=new/cap, area_s=a["exposure"][k, z])


def system(u, s, a):
    n, end = s.n, s.n+s.edges
    old, new, cap = a["offered"].transpose(1, 0, 2)
    actual = new/cap
    modeled = a["load"]
    q = a["frames"][:, 4].reshape(N, F)
    e = a["exposure"]
    r = a["row"]
    cpu = int(e[:, :n].sum(0).argmax())
    link = int(e[:, n:end].sum(0).argmax())
    wire = n+link
    major_stage = int(a["pairs"][:, cpu, 1].argmax())
    pred = modeled[:, n:end] > 1
    obs = actual[:, n:end] > 1
    flags = []
    for k, j in zip(*np.nonzero(pred | obs)):
        flags.append(dict(step=k, edge=j, src=s.src[j], dst=s.dst[j], **resource(s, a, k, n+j),
                          path=route_parts(s, a, k, j)))
    item = dict(update=u, index=s.index, npz_sha256=a["file_sha"], requests=r["requests"],
                delay=r["delay"], total=r["total"], peak=r["backlog"], instantaneous_peak=r["peak"],
                components=r["cpu_wire_radio"], startup=r["startup"], incidents=list(incidents(a)),
                dominant_cpu=cpu, cpu_s_per_request=e[:, cpu].sum()/r["requests"],
                dominant_stage=major_stage, cpu_stage_s_per_request=a["pairs"][major_stage, cpu, 1]/r["requests"],
                dominant_wire=link, wire_src=s.src[link], wire_dst=s.dst[link],
                wire_s_per_request=e[:, wire].sum()/r["requests"],
                wire_screen=dict(predicted=pred.sum(), actual=obs.sum(), overlap=(pred & obs).sum(),
                                 max_prediction=modeled[:, n:end].max(), max_actual=actual[:, n:end].max(),
                                 flags=flags))
    rows = []
    for k in range(N):
        f = a["frames"][k*F:(k+1)*F]
        row = dict(update=u, index=s.index, step=k, start=a["frames"][k*F-1, 4] if k else 0,
                   peak=q[k].max(), last=q[k, -1], arrivals=f[:, 0].sum(), completions=f[:, 1].sum(),
                   cpu_area=e[k, :n].sum(), wire_area=e[k, n:end].sum(), total_area=e[k].sum(),
                   max_pred_cpu=modeled[k, :n].max(), max_pred_wire=modeled[k, n:end].max(),
                   max_admitted_cpu=actual[k, :n].max(), max_admitted_wire=actual[k, n:end].max(),
                   dominant_cpu=resource(s, a, k, cpu), dominant_wire=resource(s, a, k, wire),
                   dominant_stage=stage(s, a, k, cpu, major_stage))
        if s.index in (37, 42):
            node, j = (33, 6) if s.index == 37 else (1, 12)
            row["focus_cpu"] = resource(s, a, k, node)
            row["focus_stage"] = stage(s, a, k, node, j)
        if s.index == 42 and 190 <= k <= 235:
            row["link12"] = resource(s, a, k, n+12)
            row["link12"]["path"] = route_parts(s, a, k, 12)
            row["stage13_hosts"] = np.flatnonzero(a["x"][k, 13])
            h = a["history"][k*F:(k+1)*F].sum(0)
            upper = new_ceiling(s, a["x"][k], h, 12)
            row["link12"].update(fresh_upper=upper, older_lower=max(0., new[k, n+12]-upper))
        rows.append(row)
    if s.index == 42 and u == 1000:
        item["certificate"] = link_certificate(s, a)
    return item, rows


def main(argv=None):
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--out", required=True)
    name = parser.parse_args(argv).out
    require(name.isidentifier() and name.startswith("cascade_") and not (BASE/name).exists(),
            "use an unoccupied cascade_* directory")
    sources = {u: provenance(u) for u in UPDATES}
    require(sources[512]["dll"] == sources[1000]["dll"], "different physical kernel")
    systems, rows, aggregate = [], [], {}
    for i in range(36, 44):
        s = draw("dev", i)  # static topology and work only, no exogenous tape or world
        a, b = [load(u, i, s) for u in UPDATES]
        require(a["row"]["hash"] == b["row"]["hash"], "unmatched requests")
        np.testing.assert_array_equal(a["history"], b["history"])
        np.testing.assert_array_equal(a["offered"][:, 2], b["offered"][:, 2])
        for u, sample in zip(UPDATES, (a, b)):
            check(s, sample)
            info, records = system(u, s, sample)
            systems.append(info)
            rows.extend(records)
    for u in UPDATES:
        cases = [c for c in systems if c["update"] == u]
        count = sum(c["requests"] for c in cases)
        summary = read(BASE/f"h3_dev_36_{u}"/"summary.json")["results"][f"h3_duration-{u}-base"]
        delay = sum(c["total"] for c in cases)/count
        require(count == summary["requests"] and np.isclose(delay, summary["delay"], rtol=1.e-12)
                and sum(c["peak"] > 10000 for c in cases) == summary["severe"], "summary mismatch")
        aggregate[u] = dict(requests=count, delay=delay, deployments=len(cases)*N,
                            **{k: sum(c["wire_screen"][k] for c in cases)
                               for k in ("predicted", "actual", "overlap")})
    notes = [
        "All steps, frames, nodes, edges and stages are zero-based. Steps have eight 900-second frames.",
        "Same external streams and integrated supplies, different internal states. No inference, simulator or update.",
        "Static coverage, RAM, storage and trace verified. Dynamic pins rely on the archived kernel's installation check.",
        "Exposure is the actual time integral by resource and step. Stage CPU areas are whole-run totals only.",
        "Predicted ratios use the archived forecast, final sampled matrix and initial rate, assuming immediate flow.",
        "Observed admissions include earlier cohorts. Ratios use integrated supply. The final step includes drain.",
        "Link flags count directed resource-step pairs. Path shares are expected, not observed business labels.",
        "Dominant resources use whole-run exposure. The certificate uses deterministic upper bounds on alternate traffic.",
        "The certificate concerns volume, not request-specific latency, avoidability or alternative policy outcomes."
    ]
    out = BASE/name
    out.mkdir()
    with (out/"steps.jsonl").open("x", encoding="utf8") as f:
        for row in rows:
            f.write(encode(row)+"\n")
    report = dict(script_sha256=sha(Path(__file__)), helper_sha256=sha(Path(__file__).with_name("long_loss.py")),
                  step_sha256=sha(out/"steps.jsonl"), sources=sources, aggregate=aggregate, systems=systems,
                  notes=notes)
    with (out/"summary.json").open("x", encoding="utf8") as f:
        f.write(encode(report))
    print(encode(aggregate), sha(out/"summary.json"))


if __name__ == "__main__":
    main()
