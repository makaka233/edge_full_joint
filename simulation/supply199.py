"""REBUILD199 whole-population supply audit. No policy or event runs.

From the project root: python -B -m simulation.supply199
Conditional means only: no sampled counts, dispatches or delay observations.
"""
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from simulation.world199 import make


LABELS = "ABCDEFGH"
DAY = 86400
SEEDS = tuple(range(1994101, 1994109))
MIB_TO_GBIT = 8 * 2**20 / 1.e9


def _native(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    raise TypeError(type(x))


def _stats(a):
    return dict(zip(("min", "mean", "p95", "max"),
                    (a.min(), a.mean(), np.quantile(a, .95), a.max())))


def _upload_msec(mib):
    # Mean X=1, B in decimal Mbit/s, E[1/B] = log(120/40)/(120-40).
    return 8. + mib * 2**20 * 8 / 1000. * (np.log(3.) / 80.)


def audit(seed, factory=make):
    w = factory(seed, 14)
    n = len(w["ram"])
    m = len(w["nominal_bw"])
    off, biz = w["offset"], w["biz"]
    duration = 14 * DAY
    assert w["demand"].shape == (14 * 96, n, 8)
    assert w["bw"].shape == (14 * 288, m)
    assert np.isclose(w["ref_work"].sum(),5.232)
    if factory is make:
        assert np.allclose([w["ref_s"].sum(), w["ref_r"].sum()],[1262.25, 193.5])
    assert np.allclose(w["ref_r"]*w["scale"][biz],w["r"])
    assert np.allclose(w["ref_s"]*w["scale"][biz],w["s"])
    assert np.array_equal(biz, np.repeat(np.arange(8), np.diff(off)))
    assert n >= len(biz) and w["s"].max() <= w["ssd"].min() and w["r"].max() <= w["ram"].min()
    assert np.allclose(w["routes"][:, :, 2*n:-1] @ w["edge_km"] * 5.e-6, w["prop"])
    assert np.all(w["routes"][-1, :, -1] == 1) and not w["routes"][:-1, :, -1].any()
    rate_zb = w["demand"].mean(axis=0)
    rate = rate_zb.sum(axis=0)
    site_rate = rate_zb.sum(axis=1)
    arrivals = rate.sum()
    counts = rate * duration
    by_stage = rate[biz]
    work = w["work"]
    assert np.allclose(work, (w["ref_work"] * (1 + (1 - w["alpha"]) *
                       (w["scale"][biz] - 1)))[:, None] *
                       (w["alpha"][:, None] / w["v_cpu"] + (1 - w["alpha"][:, None]) / w["v_mem"]))
    best = work.min(axis=1)
    random = work.mean(axis=1)
    worst = work.max(axis=1)
    by_b = lambda x: np.add.reduceat(x, off[:-1])
    best_core = by_b(best)
    expected_core = by_b(random)
    max_core = by_b(worst)
    fastest_ms = 1000 * by_b(best / w["p"])
    random_ms = 1000 * by_b(random / w["p"])
    upload_ms = _upload_msec(w["inputs"])
    last = off[1:] - 1
    inter = np.ones(len(biz), dtype=bool)
    inter[last] = False
    inner_mib = by_b(w["data"] * inter)
    out_mib = w["data"][last]
    logical = by_stage * w["data"] * inter
    offered = by_stage * random
    cpu = w["cpu"].sum(axis=1)
    lam_frame = np.repeat(w["demand"].sum(axis=1), 3, axis=0)
    demand_cpu = lam_frame @ np.column_stack([best_core, expected_core, max_core])
    ratios = {}
    for tag, windows in (("5m", 1), ("4h", 48), ("day", 288)):
        supply = cpu.reshape(-1, windows).sum(axis=1)
        rho = demand_cpu.reshape(-1, windows, 3).sum(axis=1) / supply[:, None]
        ratios[tag] = {key: dict(_stats(rho[:, i]), above_one=int((rho[:, i] > 1).sum()))
                       for i, key in enumerate(("best", "uniform_node", "worst"))}

    r, s = w["r"], w["s"]
    ram, ssd = w["ram"], w["ssd"]
    def resident(mask):
        return (r[mask].sum() <= ram) & (s[mask].sum() <= ssd)

    def footprint(mask):
        fit = resident(mask)
        paired = (mask & np.roll(mask, -1) & inter)
        return dict(stages=np.flatnonzero(mask), ram_gib=r[mask].sum(), ssd_gib=s[mask].sum(),
                    nodes=int(fit.sum()), request_site_share=site_rate[fit].sum()/arrivals,
                    compute_share=offered[mask].sum()/offered.sum(),
                    reference_compute_share=(by_stage[mask] @ w["ref_work"][mask]) /
                                            (by_stage @ w["ref_work"]),
                    internal_bytes_share=logical[paired].sum()/logical.sum(),
                    outgoing_bytes_share=logical[mask].sum()/logical.sum())

    chains = np.array([resident(biz == b) for b in range(8)])
    entry_fit = (rate_zb * chains.T).sum(axis=0) / rate
    services = {}
    for b, name in enumerate(LABELS):
        mask = biz == b
        have_ram = ram >= r[mask].sum()
        have_ssd = ssd >= s[mask].sum()
        services[name] = dict(
            req_s=rate[b], count=counts[b], scale=w["scale"][b], upload_ms=upload_ms[b],
            fastest_ms=fastest_ms[b], uniform_node_ms=random_ms[b], cores=expected_core[b] * rate[b],
            logical_gbps=rate[b] * inner_mib[b] * MIB_TO_GBIT, input_mib=w["inputs"][b],
            inter_mib=inner_mib[b], result_mib=out_mib[b], ram_gib=r[mask].sum(), ssd_gib=s[mask].sum(),
            fit_nodes=np.flatnonzero(chains[b]), fit_at_source=entry_fit[b],
            ram_only_block=int((~have_ram & have_ssd).sum()),
            ssd_only_block=int((have_ram & ~have_ssd).sum()),
            both_block=int((~have_ram & ~have_ssd).sum()))
    pair_count = {}
    for i, j in combinations(range(8), 2):
        separate = chains[i] & chains[j]
        together = resident((biz == i) | (biz == j))
        pair_count[LABELS[i]+LABELS[j]] = dict(eligible=int(separate.sum()),
                                              cannot_coexist=int((separate & ~together).sum()))
    triple = [3, 6, 7]
    all_pairs = np.logical_and.reduce([resident((biz == i) | (biz == j))
                                       for i, j in combinations(triple, 2)])
    all_three = resident(np.isin(biz, triple))
    first = np.zeros(len(biz), dtype=bool)
    first[off[:-1]] = True
    cheap = (w["ref_r"] <= 4) & (w["ref_s"] <= 4)
    # Same three services in the matched tests, regardless of their new size.
    bgh = np.isin(biz, [1, 6, 7])
    groups = dict(all_stages=footprint(np.ones(len(biz), bool)),
                  first=footprint(first), prefix=footprint(inter), cheap=footprint(cheap),
                  post_BGH=footprint(bgh), post_cheap_BGH=footprint(cheap | bgh))
    net = w["bw"].mean(axis=0) * MIB_TO_GBIT
    prop = w["prop"][:-1]
    mask = ~np.eye(n, dtype=bool)
    summary = dict(seed=seed, hosts=n, directed_backbone=m-2*n-1, sources=w["sources"].sum(),
                   req_s=arrivals, count=counts.sum(), stage_count=counts @ np.diff(off),
                   req_s_frames=_stats(lam_frame.sum(axis=1)), cores_phy=w["nominal_cpu"].sum(),
                   cores_available=cpu.mean(), best_cores=rate @ best_core,
                   uniform_cores=rate @ expected_core, worst_cores=rate @ max_core,
                   uniform_load=rate @ expected_core/cpu.mean(),
                   min_load=rate @ best_core/cpu.mean(), max_load=rate @ max_core/cpu.mean(),
                   upload_ms=rate @ upload_ms/arrivals, fastest_ms=rate @ fastest_ms/arrivals,
                   relaxed_floor_ms=rate @ (upload_ms + fastest_ms) / arrivals,
                   uniform_iso_ms=rate @ (upload_ms + random_ms) / arrivals,
                   incoming_gbps=rate @ w["inputs"] * MIB_TO_GBIT,
                   logical_gbps=rate @ inner_mib * MIB_TO_GBIT, result_gbps=rate @ out_mib * MIB_TO_GBIT,
                   nic_out_gbps=net[:n].sum(), nic_in_gbps=net[n:2*n].sum(),
                   directed_backbone_gbps=net[2*n:-1].sum(), external_gbps=net[-1],
                   prop_ms=_stats(1000 * prop[mask]), ram_gib=ram.sum(), ssd_gib=ssd.sum(),
                   catalogue_ram_gib=r.sum(), catalogue_ssd_gib=s.sum(),
                   chain_fit_nodes=chains.sum(), chain_fit_source_share=rate @ entry_fit / arrivals,
                   chain_fit_cores_share=rate @ (entry_fit*expected_core)/(rate @ expected_core),
                   chain_fit_traffic_share=rate @ (entry_fit*inner_mib)/(rate @ inner_mib),
                   triple_pair_eligible=all_pairs.sum(), triple_block=(all_pairs & ~all_three).sum())
    hardware = {key: w[key] for key in
                ("xy", "q", "nominal_cpu", "physical_ram", "ram", "disk_gb", "ssd", "nic_gbps",
                 "v_cpu", "v_mem", "sources", "edge", "edge_km", "gateway", "nominal_bw",
                 "cpu_minutes", "bw_minutes", "density", "span")}
    hardware.update(mean_cpu=w["cpu"].mean(axis=0), mean_bw_mib_s=w["bw"].mean(axis=0))
    transactions = {key: w[key] for key in
                    ("offset", "p", "r", "s", "alpha", "inputs", "data", "work", "scale", "bias",
                     "base", "demand_hours", "demand_km", "day_phase", "week_phase", "day_amp",
                     "week_amp", "demand_sd")}
    return dict(summary=summary, pressure=ratios, services=services, groups=groups, pairs=pair_count,
                hardware=hardware, transactions=transactions, mean_demand=rate_zb)


def main(factory=make, label="supply"):
    dest = Path("runs/results/REBUILD199") / label
    dest.mkdir(parents=True, exist_ok=True)
    rows = [audit(seed,factory) for seed in SEEDS]
    def save(name, data):
        (dest / name).write_text(json.dumps(data, default=_native, ensure_ascii=False,
                                            allow_nan=False, indent=2) + "\n", encoding="utf-8")
    for row in rows:
        s = row["summary"]
        save(str(s["seed"]) + ".json", row)
        print(s["seed"], s["hosts"], *(round(s[k], 4) for k in
              ("req_s", "uniform_load", "relaxed_floor_ms", "uniform_iso_ms", "chain_fit_source_share")),
              round(row["pressure"]["4h"]["uniform_node"]["max"], 4))
    total = lambda k: sum(row["summary"][k] for row in rows)
    def weighted(k, weight="count"):
        return sum(r["summary"][k]*r["summary"][weight] for r in rows)/total(weight)
    means = {k: total(k) / len(rows) for k in (
        "req_s", "stage_count", "cores_available", "uniform_cores", "incoming_gbps", "logical_gbps",
        "result_gbps", "nic_out_gbps", "nic_in_gbps", "directed_backbone_gbps", "external_gbps",
        "catalogue_ram_gib", "catalogue_ssd_gib", "ram_gib", "ssd_gib")}
    pooled = dict(seeds=SEEDS, hosts=total("hosts"), expected_count=total("count"),
                  system_mean=means, uniform_load=total("uniform_cores")/total("cores_available"),
                  best_load=total("best_cores")/total("cores_available"),
                  worst_load=total("worst_cores")/total("cores_available"),
                  upload_ms=weighted("upload_ms"), fastest_ms=weighted("fastest_ms"),
                  relaxed_floor_ms=weighted("relaxed_floor_ms"), uniform_iso_ms=weighted("uniform_iso_ms"),
                  chain_fit_fraction=total("chain_fit_nodes")/(8*total("hosts")),
                  chain_fit_source_share=weighted("chain_fit_source_share"),
                  chain_fit_cores_share=weighted("chain_fit_cores_share", "uniform_cores"),
                  chain_fit_traffic_share=weighted("chain_fit_traffic_share", "logical_gbps"),
                  triple_pair_eligible=total("triple_pair_eligible"), triple_block=total("triple_block"))
    pooled["pressure_max_4h"] = {k: max(r["pressure"]["4h"][k]["max"] for r in rows)
                                 for k in ("best", "uniform_node", "worst")}
    pooled["groups"] = {}
    for g in rows[0]["groups"]:
        t = dict(nodes=sum(r["groups"][g]["nodes"] for r in rows))
        for k, weight in (("compute_share", "uniform_cores"), ("internal_bytes_share", "logical_gbps"),
                          ("outgoing_bytes_share", "logical_gbps"), ("request_site_share", "count")):
            t[k] = sum(r["groups"][g][k]*r["summary"][weight] for r in rows) / total(weight)
        pooled["groups"][g] = t
    pooled["services"] = {}
    for b in LABELS:
        records = [r["services"][b] for r in rows]
        pooled["services"][b] = dict(
            fit_nodes=sum(len(x["fit_nodes"]) for x in records),
            request_share=sum(x["count"] for x in records)/total("count"),
            cpu_share=sum(x["cores"] for x in records)/total("uniform_cores"),
            traffic_share=sum(x["logical_gbps"] for x in records)/total("logical_gbps"),
            **{k: sum(x[k] for x in records) for k in ("ram_only_block", "ssd_only_block", "both_block")})
    save("summary.json", pooled)
    print(json.dumps(pooled, default=_native, allow_nan=False))


if __name__ == "__main__":
    main()
