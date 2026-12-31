"""Supply, legal targets and per-business accounting on a completed REBUILD200 panel.

Pure readers. The generator recreates the hardware and external rate frames only.
No policy, simulator, trained state or earlier result directory is consulted.
"""
from __future__ import annotations

import argparse
from itertools import combinations
import json
import re

import numpy as np

from simulation.audit200 import COMPONENTS, ROOT, STAGES, TOL, read_cell, require
from simulation.world200 import make


BUSINESSES = "ABCDEFGH"


def _ratio(a, b):
    return float(a/b) if b else None


def _native(value):
    if isinstance(value, dict):
        return {k: _native(v) for k, v in value.items()}
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def _duration(seconds, step):
    return np.minimum(step, seconds - np.arange(0, seconds, step))


def _integral(series, seconds, step):
    dt = _duration(seconds, step)
    return np.tensordot(dt, series[:len(dt)], axes=1)


def _sum(rows):
    return {k: sum(r[k] for r in rows) for k in rows[0]}


def _supply(w, seconds, seen):
    """Site-level feasibility from empty hosts. A pair must first fit separately."""
    off = w["offset"]
    require(np.array_equal(np.diff(off), STAGES), "different stage dependencies")
    n = len(w["ram"])
    require(seen.shape == (n, len(STAGES)), "different source population")
    add = lambda values: np.add.reduceat(values, off[:-1])
    ram, ssd = w["ram"], w["ssd"]
    r, s = add(w["r"]), add(w["s"])
    fit_r, fit_s = r[:, None] <= ram+1e-9, s[:, None] <= ssd+1e-9
    fits = fit_r & fit_s
    stage_fit = (w["r"][:, None] <= ram+1e-9) & (w["s"][:, None] <= ssd+1e-9)
    alone = np.logical_and.reduceat(stage_fit, off[:-1], axis=0)
    expected = _integral(w["demand"], seconds, 900).sum(axis=0)
    capacity = _integral(w["cpu"], seconds, 300)
    network = _integral(w["bw"], seconds, 300)
    logical = w["data"].copy()
    logical[off[1:]-1] = 0
    totals = dict(
        hosts=n, observation_s=seconds, requests=int(seen.sum()),
        expected_requests=expected.sum(),
        available_core_s=capacity.sum(), installed_core_s=w["nominal_cpu"].sum()*seconds,
        reference_core_s=expected @ add(w["ref_work"]),
        uniform_host_core_s=expected @ add(w["work"].mean(axis=1)),
        logical_mib_expected=expected @ add(logical),
        ram_gib=ram.sum(), ssd_gib=ssd.sum(),
        catalogue_ram_gib=r.sum(), catalogue_ssd_gib=s.sum(),
        all_catalogue_fit=((r.sum() <= ram+1e-9) & (s.sum() <= ssd+1e-9)).sum(),
        fit_any_one=fits.any(axis=0).sum(), fit_every_one_separately=fits.all(axis=0).sum(),
        single_chain_host_pairs=fits.size, single_chain_fits=fits.sum(),
        stages_fit_but_chain_does_not=(alone & ~fits).sum(),
        home_chain_fits=(seen*fits.T).sum(), outbound_supply_mib=network[:n].sum(),
        inbound_supply_mib=network[n:2*n].sum(), backbone_supply_mib=network[2*n:-1].sum())
    chains = {}
    for i, name in enumerate(BUSINESSES):
        chains[name] = dict(hosts=n, fit=fits[i].sum(), ram_only=(~fit_r[i]&fit_s[i]).sum(),
                            ssd_only=(fit_r[i]&~fit_s[i]).sum(), both=(~fit_r[i]&~fit_s[i]).sum(),
                            stages_fit_but_chain_does_not=(alone[i]&~fits[i]).sum(),
                            arrivals=seen[:, i].sum(), home_fits=seen[:, i] @ fits[i])
    pairs = {}
    conflicts = np.zeros(n, bool)
    for i, j in combinations(range(len(STAGES)), 2):
        eligible = fits[i] & fits[j]
        br = r[i]+r[j] > ram+1e-9
        bs = s[i]+s[j] > ssd+1e-9
        blocked = eligible & (br | bs)
        conflicts |= blocked
        pairs[BUSINESSES[i]+BUSINESSES[j]] = dict(
            separately_fit=eligible.sum(), cannot_coexist=blocked.sum(),
            ram_only=(eligible&br&~bs).sum(), ssd_only=(eligible&~br&bs).sum(),
            both=(eligible&br&bs).sum())
    totals.update(hosts_with_pair_conflict=conflicts.sum(), **_sum(list(pairs.values())))
    return dict(totals=totals, chains=chains, pairs=pairs,
                fit_hosts={b: np.flatnonzero(fits[i]) for i, b in enumerate(BUSINESSES)},
                chain_ram_gib=r, chain_ssd_gib=s)


def _pool_supply(rows):
    def combine(key):
        return {k: _sum([s[key][k] for s in rows]) for k in rows[0][key]}
    t = _sum([r["totals"] for r in rows])
    chains, pairs = combine("chains"), combine("pairs")
    for c in chains.values():
        c.update(fit_share=c["fit"]/c["hosts"], home_fit_share=_ratio(c["home_fits"], c["arrivals"]))
    for p in pairs.values():
        p["conflict_share"] = _ratio(p["cannot_coexist"], p["separately_fit"])
    return dict(**t, chains=chains, pairs=pairs,
                request_rate=t["requests"]/t["observation_s"],
                nominal_load=t["reference_core_s"]/t["installed_core_s"],
                uniform_host_load=t["uniform_host_core_s"]/t["available_core_s"],
                single_chain_fit_share=t["single_chain_fits"]/t["single_chain_host_pairs"],
                home_fit_share=t["home_chain_fits"]/t["requests"],
                conflict_share=_ratio(t["cannot_coexist"], t["separately_fit"]))


def _ledger(w, stem, seconds, cold):
    with np.load(stem.with_suffix(".npz"), allow_pickle=False) as d:
        x, z = d["x"], d["stats"][-1]
        installs = int(d["meta"][-1, 11])
        visits = d["visits"][-1]
        offered = d["offered"][-1]
        sent = d["sent"][-1]
    # read_cell also verifies binary targets, exact coverage and actual execution.
    dt = _duration(seconds, 14400)
    require(len(x) == len(dt), f"{stem}: deployment clock")
    used = {}
    for resource, size in (("ram", "r"), ("ssd", "s")):
        occupancy = w[size] @ x
        require((occupancy <= w[resource]+1e-9).all(), f"{stem}: {resource} over capacity")
        used[resource+"_peak"] = (occupancy/w[resource]).max()
        used[resource+"_gib_s"] = dt @ occupancy.sum(axis=1)
        used[resource+"_capacity_gib_s"] = seconds*w[resource].sum()
    require(np.isclose(offered.sum(), z[:, 8].sum(), rtol=TOL), f"{stem}: CPU demand")
    # Pre-install traffic is included in cumulative link counters. Remove it
    # from the observation window, retaining any later installation traffic.
    n = len(w["ram"])
    pre_mib = np.zeros(n) if cold else (w["s"] @ x[0])*1024.
    live = sent - pre_mib @ w["routes"][-1]
    require((live >= -TOL*np.maximum(sent, 1)).all(), f"{stem}: pre-installation ledger")
    runtime_installs = installs - (0 if cold else int(x[0].sum()))
    require(runtime_installs >= 0, f"{stem}: pre-installation count")
    if not runtime_installs:
        # The cumulative sent counter and direct initial-size sum have
        # different floating point addition orders. Zero downloads means
        # exactly zero post-opening warehouse traffic.
        require(abs(live[-1]) <= TOL*max(sent[-1], 1.), f"{stem}: initial artifact size")
        live[-1] = 0.
    return dict(z=z, peak_cpu_load=np.max(offered/_integral(w["cpu"], seconds, 300)),
                totals=dict(**used, matrices=len(x), replica_s=dt @ x.sum(axis=(1, 2)),
                            assigned_nominal_core_s=(visits*w["work"]).sum(),
                            runtime_installs=runtime_installs,
                            preinstall_mib=pre_mib.sum(), runtime_install_mib=live[-1],
                            outbound_mib=live[:n].sum(), inbound_mib=live[n:2*n].sum(),
                            backbone_mib=live[2*n:-1].sum()))


def _cost(z, requests, total_area):
    # CPU and wire solo times are evaluated at the instant service starts.
    # The signed residual also includes any later capacity changes.
    time = {k: z[i] for k, i in COMPONENTS.items()}
    time.update(extra_cpu=time["cpu"]-time["solo_cpu"],
                extra_wire=time["wire"]-time["solo_wire"])
    return dict(requests=int(z[0]), request_share=z[0]/requests,
                cost_s=z[2], cost_share=z[2]/total_area, core_s=z[8],
                wire_share=_ratio(z[5], z[2]), wire_mib=z[9], logical_mib=z[10],
                remote_mib=z[12], remote_mib_share=_ratio(z[12], z[10]),
                contribution_ms={k: 1000*v/requests for k, v in time.items()},
                within_ms={k: _ratio(1000*v, z[0]) for k, v in time.items()})


def _pool_arm(rows, supply):
    totals = _sum([r["totals"] for r in rows])
    for key in ("ram", "ssd"):
        totals[key+"_peak"] = max(r["totals"][key+"_peak"] for r in rows)
        totals[key+"_fraction"] = totals[key+"_gib_s"]/totals[key+"_capacity_gib_s"]
    z = sum(r["z"] for r in rows)
    full = z.sum(axis=0)
    require(full[0] == supply["requests"], "arm population")
    business = {b: _cost(z[i], full[0], full[2]) for i, b in enumerate(BUSINESSES)}
    return dict(**totals, **_cost(full, full[0], full[2]), businesses=business,
                mean_replicas=totals["replica_s"]/supply["observation_s"],
                actual_load=full[8]/supply["available_core_s"],
                peak_host_load=max(r["peak_cpu_load"] for r in rows),
                assigned_nominal_load=totals["assigned_nominal_core_s"]/supply["available_core_s"],
                outbound_load=totals["outbound_mib"]/supply["outbound_supply_mib"],
                inbound_load=totals["inbound_mib"]/supply["inbound_supply_mib"],
                backbone_load=totals["backbone_mib"]/supply["backbone_supply_mib"])


def account(label, seeds, arms, factory=make):
    """Return a JSON-native report. Reject missing, inconsistent or illegal cells."""
    seeds, arms = [int(s) for s in seeds], list(arms)
    require(seeds and arms and len(set(seeds)) == len(seeds) and
            len(set(arms)) == len(arms), "supply panel must be nonempty and unique")
    require(all(re.fullmatch(r"[A-Za-z0-9_-]+", s) for s in [label, *arms]), "unsafe name")
    directory = ROOT / label
    version = None
    systems, supplies = {}, []
    ledger = {arm: [] for arm in arms}
    for seed in seeds:
        reference = None
        for arm in arms:
            cell, trace, run = read_cell(directory, seed, arm)
            version = version or run
            require(version == run, "different revisions, profiles, binaries or horizons")
            if reference is None:
                reference = trace
                seconds = run["seconds"]
                w = factory(seed, (seconds+86399)//86400)
                supplies.append(_supply(w, seconds, trace[1][-1]))
                systems[str(seed)] = dict(supply=supplies[-1], groups={})
            require(all(np.array_equal(u, v) for u, v in zip(reference, trace)),
                    f"{seed}_{arm}: different external streams")
            r = _ledger(w, directory/f"{seed}_{arm}", seconds, run["cold"])
            ledger[arm].append(r)
            g = _pool_arm([r], supplies[-1]["totals"])
            g.update(stable=cell["stable"], kkt_pass=cell["kkt_pass"])
            systems[str(seed)]["groups"][arm] = g
    supply = _pool_supply(supplies)
    groups = {arm: _pool_arm(rows, supply) for arm, rows in ledger.items()}
    for arm, g in groups.items():
        g.update(stable=all(s["groups"][arm]["stable"] for s in systems.values()),
                 kkt_pass=all(s["groups"][arm]["kkt_pass"] for s in systems.values()))
    return _native(dict(
        label=label, seeds=seeds, arms=arms, version=version, supply=supply, groups=groups,
        systems=systems, all_targets_legal=True, same_external=True, all_drained=True,
        notes=["All requests including final drainage. Supply is integrated only over the arrival horizon.",
               "Loads are work/supply, not measured utilisation. Peak host load uses host horizon totals.",
               "Nominal load uses expected arrivals, reference work and installed cores. Uniform host load uses expected arrivals, mean host work and available cores.",
               "Assigned nominal uses actual visit counts at unmarked stage/host costs. Actual load uses realised core seconds.",
               "Pair conflict denominator counts host and business-pair combinations where each fits alone.",
               "Resource occupancy measures target matrices. It excludes transient protections.",
               "Inbound and backbone include in-run installs. Pre-start installations are excluded.",
               "Contribution divides by all requests. Within divides by business arrivals. Extra CPU and wire are signed differences from start-rate isolation, including capacity changes."]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", required=True)
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument("--arms", nargs="+", required=True)
    print(json.dumps(account(**vars(parser.parse_args())), indent=2, allow_nan=False))
