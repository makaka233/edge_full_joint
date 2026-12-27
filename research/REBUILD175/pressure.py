"""Read REBUILD175 traces only. Example: python research/REBUILD175/pressure.py --run F_175001_a --until 4"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "runs" / "results" / "REBUILD175"
PERIOD = 7200.


def path_incidence():
    source = (ROOT / "simulation/native/scenario.hpp").read_text("utf8")

    def matrix(name, shape):
        content = source.split(name + " = {", 1)[1].split("};", 1)[0]
        return np.array(list(map(int, re.findall(r"-?\d+", content)))).reshape(shape)

    route = matrix("ROUTE[32][32][6]", (32, 32, 6))
    length = matrix("ROUTE_L[32][32]", (32, 32))
    paths = np.zeros((32, 32, 104), bool)
    for i, j in np.ndindex((32, 32)):
        paths[i, j, route[i, j, :length[i, j]]] = True
    return paths


def inspect_period(a, b, paths, step, stream):
    x = a["x"][b].astype(bool)
    k = x.sum(1)
    if np.any(k == 0):
        raise ValueError("incomplete deployment")
    stage = a["stages"][b]
    service = stage[:, 0].astype(int)
    work, data = stage[:, 3], stage[:, 4]
    cap, bandwidth = a["nodes"][b, :, 0], a["links"][b, :, 2]
    first = np.flatnonzero(stage[:, 1] == 0)
    last = np.flatnonzero(stage[:, 1] + 1 == stage[:, 2])
    od = a["od"][b]
    dispatch = od.sum(1)
    ready = od.sum(2)
    actual = a["actual"][b]
    np.testing.assert_array_equal(dispatch.ravel(), actual[:704])
    before = a["carry"][b]
    pending = (before[:, :32, 0] + before[:, :32, 2] +
               dispatch - a["completed_stage"][b]).sum(0)
    if np.any(pending < 0):
        raise ValueError("negative assigned balance")
    h = a["boundary_dwell"][b]
    dwell = np.c_[h[:704].reshape(22, 32), h[704:2992].reshape(22, 104)]
    cost = dwell.sum(0)
    cpu, wire = cost[:32], cost[32:]
    carry = (before[:, :, 1] + before[:, :, 3]).sum(0) / PERIOD
    valid = a["valid"][b].astype(bool)
    arrivals = ready[first].T / PERIOD
    # Current-period readiness is a diagnostic oracle. Only history is available
    # at action time. Both are constant-rate proxies for the full service chain.
    freq = arrivals.sum(0)
    history = a["h"][b][:, :, valid].mean(-1) if valid.any() else None
    single = x & (k[:, None] == 1)
    forced = single * (freq[service] * work)[:, None] / cap
    base = forced.sum(0)
    same = np.zeros(32, bool)
    for s in range(8):
        same |= single[service == s].sum(0) >= 2
    multiple = single.sum(0) >= 2
    # Each deployed source must cross the intersection of all destination
    # paths. For a noninitial stage, intersect across predecessor hosts too.
    unavoidable = np.zeros((22, 104))
    historical = np.zeros_like(unavoidable)
    for i in range(22):
        common = paths[:, x[i]].all(1)
        s = service[i]
        if i in first:
            unavoidable[i] = arrivals[:, s] @ common
            if history is not None:
                historical[i] = history[:, s] @ common
        else:
            cut = common[x[i-1]].all(0)
            unavoidable[i] = freq[s] * cut
            if history is not None:
                historical[i] = history[:, s].sum() * cut
    unavoidable *= data[:, None] / bandwidth
    cut = unavoidable.sum(0)
    # The OD accounting estimates CPU commitments at the observed work/frame.
    # Link submissions are measured at entry, including bytes from old frames.
    cpu_load = (dispatch * work[:, None] / cap / PERIOD).sum(0) + carry[:32]
    link_stage = (actual[704:2992].reshape(22, 104) / bandwidth +
                  before[:, 32:, 1]) / PERIOD
    link_load = link_stage.sum(0)
    z = Counter(periods=1, cpu=float(cpu.sum()), wire=float(wire.sum()),
                radio=float(h[2992:].sum()), assigned_pending=float(pending.sum()),
                nominal_cpu_fraction=float((freq[service] * work).sum() / cap.sum()),
                isolated_stage_excess=int(np.sum(freq[service] * work > x @ cap)),
                replicas=int(x.sum()))
    for i in range(22):
        z[f"k_{i}"] = int(k[i])
        z[f"unique_{i}"] = int(k[i] == 1)
        z[f"stage_cpu_{i}"] = float(dwell[i, :32].sum())
        z[f"stage_wire_{i}"] = float(dwell[i, 32:].sum())
    for name, mask in {
        "multiple_singletons": multiple,
        "same_service_singletons": same,
        "different_service_singletons_only": multiple & ~same,
        "forced": base > 1,
        "forced_only_jointly": (base > 1) & (forced.max(0) <= 1),
        "forced_same_service": (base > 1) & same,
        "forced_with_carry": base + carry[:32] > 1,
        "carry_pushed_over": (base <= 1) & (base + carry[:32] > 1),
        "dispatched_with_carry": cpu_load > 1,
    }.items():
        z[name] = int(mask.sum())
        z[name + "_cpu"] = float(cpu[mask].sum())
        z[name + "_pending"] = float(pending[mask].sum())
    for name, mask in {
        "intersection": cut > 1,
        "intersection_only_jointly": (cut > 1) & (unavoidable.max(0) <= 1),
        "intersection_with_carry": cut + carry[32:] > 1,
        "submitted_with_carry": link_load > 1,
        "submitted_only_jointly": (link_load > 1) & (link_stage.max(0) <= 1),
    }.items():
        z[name] = int(mask.sum())
        z[name + "_wire"] = float(wire[mask].sum())
    columns = a["columns"][b].astype(int)
    match = np.arange(22)[None, :, None] == columns[:, None, :]
    chain = service[None, :, None] == service[columns][:, None, :]
    for kind, sl in [("cpu", slice(0, 32)), ("wire", slice(32, 136))]:
        observed = a["interference"][b, sl]
        z[kind + "_self"] = float(observed[match[sl]].sum())
        z[kind + "_sibling"] = float(observed[(chain & ~match)[sl]].sum())
        z[kind + "_other"] = float(observed[(~chain)[sl]].sum())
        z[kind + "_contention"] = float((cost[sl] - actual[2992:3128][sl]).sum())
    # Carry is continuous. Weight the costs by the fraction of equivalent
    # demand already committed at the left boundary, without tuning a cutoff.
    for name, values, old, offered in [
        ("cpu", cpu, carry[:32], cpu_load),
        ("wire", wire, before[:, 32:, 1].sum(0) / PERIOD, link_load),
    ]:
        z[name + "_carry_weighted"] = float(values @ (old / np.maximum(offered, 1.e-12)))
    for label, ii in (("adjacent", np.flatnonzero(stage[:, 1] > 0)),
                      ("final_pair", last)):
        co = x[ii] & x[ii-1]
        locked = single[ii] & single[ii-1]
        local = np.diagonal(od[ii], axis1=1, axis2=2)
        for category, m in (("both_unique", locked), ("has_choice", co & ~locked)):
            key = label + "_" + category
            z[key] = int(m.sum())
            z[key + "_ready"] = float(ready[ii][m].sum())
            z[key + "_local"] = float(local[m].sum())
            z[key + "_cpu"] = float(cpu[m.any(0)].sum())
    if history is not None:
        z["history_periods"] = 1
        hist_freq = history.sum(0)
        z["history_mape"] = float(np.mean(abs(hist_freq - freq) / np.maximum(freq, 1.e-12)))
        pred_cpu = (single * (hist_freq[service] * work)[:, None] / cap).sum(0)
        pred_wire = (historical * data[:, None] / bandwidth).sum(0)
        for name, predicted, observed, value in [
            ("cpu", pred_cpu + carry[:32], cpu_load, cpu),
            ("wire", pred_wire + carry[32:], link_load, wire),
        ]:
            detected = predicted > 1
            event = observed > 1
            for key, mask in (("tp", event & detected), ("fp", ~event & detected),
                              ("fn", event & ~detected), ("tn", ~event & ~detected)):
                z[name + "_" + key] = int(mask.sum())
            z[name + "_detected"] = float(value[detected].sum())
            z[name + "_history_cost"] = float(value.sum())

    node = int(cpu.argmax())
    edge = int(wire.argmax())
    peak = dict(step=step, stream=stream, t=int(a["t"][b]),
                node=node, node_dwell=float(cpu[node]), node_load=float(cpu_load[node]),
                node_before=float(carry[node]), node_forced=float(base[node]),
                unique_stages=np.flatnonzero(single[:, node]).tolist(),
                forced_shares=forced[single[:, node], node].tolist(),
                edge=edge, endpoints=a["links"][b, edge, :2].astype(int).tolist(),
                edge_dwell=float(wire[edge]), edge_load=float(link_load[edge]),
                edge_before=float(carry[32 + edge]), edge_forced=float(cut[edge]),
                edge_stages=np.flatnonzero(unavoidable[:, edge]).tolist(),
                edge_shares=unavoidable[unavoidable[:, edge] > 0, edge].tolist())
    return z, peak


def ratio(num, den):
    return num / den if den else None


def summarize(z, stages=False):
    n = z["periods"]
    total = z["cpu"] + z["wire"] + z["radio"]
    summary = dict(periods=n, dwell=total, cpu_share=ratio(z["cpu"], total),
                   wire_share=ratio(z["wire"], total), radio_share=ratio(z["radio"], total),
                   assigned_pending=z["assigned_pending"],
                   mean_replicas=ratio(z["replicas"], n),
                   mean_cpu_offered_fraction=ratio(z["nominal_cpu_fraction"], n),
                   isolated_stage_excess=z["isolated_stage_excess"],
                   history_periods=z["history_periods"],
                   demand_history_mape=ratio(z["history_mape"], z["history_periods"]))
    for kind in ("cpu", "wire"):
        groups = {}
        for key in z:
            if not key.endswith("_" + kind):
                continue
            label = key[:-(len(kind)+1)]
            entry = dict(count=z[label], residence_share=ratio(z[key], z[kind]))
            if label + "_pending" in z:
                entry["pending_share"] = ratio(z[label + "_pending"], z["assigned_pending"])
            if label + "_local" in z:
                entry["local_fraction"] = ratio(z[label + "_local"], z[label + "_ready"])
            groups[label] = entry
        estimate = {k:11 * z[kind + "_" + k] for k in ("self", "sibling", "other")}
        summary[kind] = dict(groups=groups, contention_seconds=z[kind + "_contention"],
                             sampled_contention_estimate=estimate,
                             history_vs_observed={k:z[kind + "_" + k] for k in ("tp","fp","fn","tn")},
                             history_detected_share=ratio(z[kind + "_detected"], z[kind + "_history_cost"]),
                             carry_weighted_share=ratio(z[kind + "_carry_weighted"], z[kind]))
    if stages:
        summary["stages"] = [dict(stage=i, mean_k=ratio(z[f"k_{i}"], n),
                                  unique_count=z[f"unique_{i}"],
                                  cpu_share=ratio(z[f"stage_cpu_{i}"], z["cpu"]),
                                  wire_share=ratio(z[f"stage_wire_{i}"], z["wire"]))
                             for i in range(22)]
    return summary


def run(name, until):
    path = (RESULTS / name).resolve()
    if path.parent != RESULTS.resolve() or until < 1:
        raise ValueError("expected a run name and a positive update count")
    rows = {}
    for line in (path / "updates.jsonl").read_text("utf8").splitlines():
        if len(rows) == until:
            break
        row = json.loads(line)
        step = row["step"]
        if step in rows:
            raise ValueError("duplicate update, specify a clean run")
        rows[step] = row
    paths = path_incidence()
    main, branch = Counter(), Counter()
    streams = defaultdict(Counter)
    updates, peaks, paired = [], [], []
    keys = ("x", "t", "valid", "h", "nodes", "links", "stages", "carry", "od",
            "completed_stage", "actual", "boundary_dwell", "columns", "interference")
    for step in range(1, until + 1):
        row = rows[step]
        with np.load(path / row["trace"], allow_pickle=False) as trace:
            a = {k:trace[k].astype(float) for k in keys}
        if a["x"].shape != (10, 22, 32):
            raise ValueError("expected four main paths and one comparison, two periods each")
        aggregate = Counter()
        scores = []
        for b in range(10):
            z, peak = inspect_period(a, b, paths, step, b // 2)
            scores.append(z)
            if b < 8:
                peaks.append(peak)
                main.update(z)
                streams[b // 2].update(z)
                aggregate.update(z)
            else:
                branch.update(z)
        updates.append(dict(step=step, trace=row["trace"], main=summarize(aggregate)))
        p = 2 * row["pair"]
        for key in ("t", "carry", "h", "nodes", "stages"):
            np.testing.assert_array_equal(a[key][p], a[key][8])
        paired.append(dict(step=step, stream=row["pair"], changed_bits=row["swap_bits"],
                           first_cpu_delta=scores[p]["cpu"] - scores[8]["cpu"],
                           first_wire_delta=scores[p]["wire"] - scores[8]["wire"],
                           first_forced_delta=scores[p]["forced"] - scores[8]["forced"],
                           first_cut_delta=scores[p]["intersection"] - scores[8]["intersection"],
                           two_period_delta=row["pair_delta"]))
    report = dict(run=name, until=until, main=summarize(main, True), branch=summarize(branch, True),
                  main_by_stream={k:summarize(v) for k,v in streams.items()},
                  updates=updates, main_peaks=peaks, paired_main_minus_branch=paired,
                  definitions=[
                      "Zero-based IDs. Only ordinary 7200 s dwell, excluding settlement. Branches are separate.",
                      "Groups overlap. CPU and wire residence shares use the corresponding resource cost as denominator.",
                      "Assigned pending counts dispatched stages still unfinished, excluding unscheduled radio requests.",
                      "Forced uses only stages with exactly one copy. Intersection takes all possible paths for each adjacent stage pair.",
                      "Only jointly means total pressure exceeds one and each individual stage pressure is at most one.",
                      "Contention seconds equal dwell minus busy. Sampled totals multiply the two observed columns by 22/2. Self denotes same stage, sibling another stage of the same service, other a different service. Sparse estimates can be very noisy.",
                      "Both use observed first-stage readiness and current frame sizes as a stationary proxy. They are not exact per-period lower bounds.",
                      "Carry adds active and in-flight service seconds divided by 7200. Carry-weighted shares are descriptive, not causal.",
                      "Observed CPU is dispatched work at current catalog sizes plus carry. Old request frames can differ. Observed wire uses true submitted Mbit plus active residual.",
                      "History predictions replace current readiness by the mean of all valid history bins, excluding cold starts. TP/FP/FN/TN compare pressure > 1.",
                      "Adjacent counts stage-pair/node occurrences. Residence counts each selected node once per group. Local fraction conditions on upstream completions at those nodes.",
                      "Paired differences reflect entire actions. Individual placement effects cannot be inferred from these groups.",
                  ])
    output = path / f"pressure_{until}.json"
    output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
    print(output)
    print(json.dumps(summarize(main), allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--until", required=True, type=int)
    args = parser.parse_args()
    run(args.run, args.until)
