"""Offline, paired whole-chain versus stage-level accounting for REBUILD200.

Call contention(label, seeds, factory=None) from the repository root. Input is
restricted to completed static chain/coupled cells. No simulator is run.
"""
from __future__ import annotations

import argparse
import json
import re
from itertools import combinations

import numpy as np

from simulation.account200 import BUSINESSES, _cost, _integral
from simulation.audit200 import ROOT, TOL, read_cell, require
from simulation.retention200 import SUBSETS, _static


ARMS = ("chain", "coupled")
CLASSES = ("all_hosts", "not_all_hosts")


def _generator(profile):
    if profile == "system200":
        from simulation.world200 import make
    elif profile == "mixed200":
        from simulation.mixed200 import make
    elif profile == "corpus200":
        from simulation.corpus200 import make
    else:
        raise ValueError("provide the matching factory for this profile")
    return make


def _native(value):
    if isinstance(value, dict):
        return {k: _native(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_native(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def _names(mask):
    return "".join(BUSINESSES[i] for i in np.flatnonzero(mask))


def _masks(w):
    """Relaxing all higher-cardinality constraints leaves only forbidden pairs."""
    add = lambda a: np.add.reduceat(a, w["offset"][:-1], axis=0)
    ram, disk = add(w["r"]), add(w["s"])
    feasible = (((SUBSETS @ ram)[:, None] <= w["ram"] + 1e-9) &
                ((SUBSETS @ disk)[:, None] <= w["ssd"] + 1e-9))
    single = feasible[1 << np.arange(8)]
    pairwise = (SUBSETS @ (~single).astype(int)) == 0
    for i, j in combinations(range(8), 2):
        mask = (SUBSETS[:, i] & SUBSETS[:, j]).astype(bool)
        pairwise[mask] &= feasible[(1 << i) | (1 << j)]
    require((~feasible | pairwise).all(), "pair relaxation")
    return ram, disk, feasible, single, pairwise


def _loss(weight, single, feasible, pairwise):
    """Columns are hosts. First remove intrinsically impossible chains."""
    lost = (1-SUBSETS) @ (weight*single)
    conflict = np.where(feasible, lost, np.inf).min(axis=0)
    pairs = np.where(pairwise, lost, np.inf).min(axis=0)
    return dict(total=weight.sum(axis=0), too_large=(weight*~single).sum(axis=0),
                coexistence=conflict, pairwise_only=pairs, beyond_pairs=conflict-pairs)


def _examples(w, seed, v, x, weights, ram, disk, single, feasible, losses):
    """Give one smallest actually contested subset at each conflicting host."""
    ids = np.arange(len(SUBSETS))
    size = SUBSETS.sum(axis=1)
    examples = []
    for h in np.flatnonzero(losses["visits"]["coexistence"] > 0):
        active = (v[:, h] > 0) & single[:, h]
        candidates = (SUBSETS @ (~active).astype(int) == 0) & ~feasible[:, h]
        mask = int(ids[candidates][size[candidates].argmin()])
        group = SUBSETS[mask].astype(bool)
        require(size[mask] >= 2, "conflict has fewer than two individually fitting chains")
        records = {}
        for i in np.flatnonzero(active):
            sl = slice(w["offset"][i], w["offset"][i+1])
            records[BUSINESSES[i]] = dict(stages=np.flatnonzero(x[sl, h])+sl.start,
                                          visits=int(v[i, h]), nominal_core_s=weights[i, h],
                                          whole_ram_gib=ram[i], whole_ssd_gib=disk[i])
        examples.append(dict(seed=seed, host=int(h), active_fitting=records,
                             smallest_conflict=_names(group), all_active_fit_alone=bool(
                                 (single[:, h] | (v[:, h] == 0)).all()),
                             subset_ram_gib=ram[group].sum(), subset_ssd_gib=disk[group].sum(),
                             ram_gib=w["ram"][h], ssd_gib=w["ssd"][h],
                             actual_ram_gib=w["r"] @ x[:, h], actual_ssd_gib=w["s"] @ x[:, h],
                             displaced_visits=int(losses["visits"]["coexistence"][h]),
                             displaced_nominal_core_s=losses["nominal_core_s"]["coexistence"][h]))
    return examples


def _cell(w, masks, path, seconds, seed):
    ram, disk, feasible, single, pairwise = masks
    with np.load(path, allow_pickle=False) as d:
        x = d["x"][0]
        require((x == d["x"]).all() and d["meta"][-1, 13] == 1 and
                d["meta"][-1, 11] == x.sum(), "static installation required")
        visits = d["visits"][-1].astype(np.int64)
        require(np.array_equal(visits, d["visits"][-1]), "integer visits")
        z, served, sent = d["stats"][-1], d["served"][-1], d["sent"][-1]
    cert = _static(w, x, visits)
    # Warm install is recorded in the cumulative counters on every directed
    # backbone link and destination NIC as well as on the warehouse ingress.
    n = len(w["ram"])
    preload = (w["s"] @ x)*1024.
    app = sent - preload @ w["routes"][-1]
    require((app >= -TOL*np.maximum(1., sent)).all() and
            abs(app[-1]) <= TOL*sent[-1], "pre-install counter")
    app = np.maximum(app, 0.)
    require(np.allclose([app[:n].sum(), app[n:2*n].sum()], z[:, 9].sum(), rtol=TOL)
            and np.isclose(served.sum(), z[:, 8].sum(), rtol=TOL), "service ledger")
    cpu = _integral(w["cpu"], seconds, 300)
    bw = _integral(w["bw"], seconds, 300)
    resources = dict(cpu=(served, cpu), nic_tx=(app[:n], bw[:n]),
                     nic_rx=(app[n:2*n], bw[n:2*n]), directed_link=(app[2*n:-1], bw[2*n:-1]),
                     ram=(w["r"] @ x, w["ram"]), ssd=(w["s"] @ x, w["ssd"]))
    nominal = visits*w["work"]
    add = lambda a: np.add.reduceat(a, w["offset"][:-1], axis=0)
    weights = {"visits": add(visits), "nominal_core_s": add(nominal)}
    losses = {k: _loss(v, single, feasible, pairwise) for k, v in weights.items()}
    for key, values in losses.items():
        require(np.isclose(values["coexistence"].sum(), cert[key]["coexistence_conflict"]),
                "retention conflict bound mismatch")
    cases = _examples(w, seed, weights["visits"], x, weights["nominal_core_s"],
                      ram, disk, single, feasible, losses)
    universal = single.all(axis=1)
    # Remove all other businesses, even when they would fit at this host.
    # The residual bound now pertains solely to globally placeable chains.
    only = {k: _loss(v*universal[:, None], single, feasible, pairwise)
            for k, v in weights.items()}
    universal_cases = _examples(w, seed, weights["visits"]*universal[:, None], x,
                                weights["nominal_core_s"], ram, disk, single, feasible, only)
    return dict(x=x, z=z, visits=visits, nominal=nominal, resources=resources,
                names=_names(universal), universal=universal, conflicts=losses,
                universal_only=only, examples=cases, universal_examples=universal_cases,
                pre_mib=preload.sum(),
                installed_core_s=seconds*w["nominal_cpu"].sum())


def _resource(used, supplied):
    loads = used/supplied
    return dict(count=len(loads), used=used.sum(), supplied=supplied.sum(),
                aggregate=used.sum()/supplied.sum(), median=np.median(loads),
                p95=np.quantile(loads, .95), p99=np.quantile(loads, .99),
                maximum=loads.max(), unused=int((used == 0).sum()))


def _pool(rows):
    z = sum(r["z"] for r in rows)
    all_requests = z.sum(axis=0)
    n, t = all_requests[0], all_requests[2]
    def costs(part):
        rec = _cost(part, n, t)
        rec["core_s_per_request"] = part[8]/part[0] if part[0] else None
        return rec
    groups = {b: costs(z[i]) for i, b in enumerate(BUSINESSES)}
    for name, flag in zip(CLASSES, (True, False)):
        groups[name] = costs(sum(r["z"][r["universal"] == flag].sum(axis=0) for r in rows))
    resources = {key: _resource(*(np.concatenate([r["resources"][key][i] for r in rows])
                                   for i in (0, 1))) for key in rows[0]["resources"]}
    out = dict(**costs(all_requests), classes=groups, resources=resources,
               installed_core_s=sum(r["installed_core_s"] for r in rows),
               preinstall_mib=sum(r["pre_mib"] for r in rows),
               universal_conflict_hosts=sum(len(r["universal_examples"]) for r in rows),
               conflict_hosts=sum(len(r["examples"]) for r in rows),
               smallest_conflict_at_least_three=sum(len(e["smallest_conflict"]) >= 3
                                                    for r in rows for e in r["examples"]),
               all_active_fit_pairwise_but_not_jointly=sum(
                   e["all_active_fit_alone"] and len(e["smallest_conflict"]) >= 3
                   for r in rows for e in r["examples"]))
    for block in ("conflicts", "universal_only"):
        out[block] = {}
        for key in ("visits", "nominal_core_s"):
            part = {k: sum(r[block][key][k].sum() for r in rows) for k in rows[0][block][key]}
            for field in ("too_large", "coexistence", "pairwise_only", "beyond_pairs"):
                part[field+"_share"] = part[field]/part["total"] if part["total"] else None
            out[block][key] = part
    return out


def _difference(a, b):
    """Signed destination-minus-source movement of matched stage marginals."""
    dv = b["visits"]-a["visits"]
    dn = b["nominal"]-a["nominal"]
    require((dv.sum(axis=1) == 0).all(), "demand mismatch")
    return dict(visits_in=np.maximum(dv, 0), visits_out=np.maximum(-dv, 0),
                nominal_core_s_in=np.maximum(dn, 0), nominal_core_s_out=np.maximum(-dn, 0))


def _compare(groups, movements):
    a, b = (groups[k] for k in ARMS)
    move = {k: sum(d[k].sum() for d in movements) for k in movements[0]}
    move["minimum_changed_visit_share"] = move["visits_in"]/a["conflicts"]["visits"]["total"]
    def diff(u, v):
        return {k: v["contribution_ms"][k]-x for k, x in u["contribution_ms"].items()}
    return dict(**move, core_s_per_request=b["core_s_per_request"]-a["core_s_per_request"],
                total_ms=diff(a, b), class_contribution_ms={
                    k: diff(a["classes"][k], b["classes"][k]) for k in a["classes"]})


def contention(label, seeds, factory=None):
    """Return a JSON-native report. No unstable system is filtered."""
    seeds = [int(s) for s in seeds]
    require(re.fullmatch(r"[A-Za-z0-9_-]+", label) and seeds and
            len(seeds) == len(set(seeds)), "invalid panel")
    rows, systems, moves, version = {k: [] for k in ARMS}, {}, [], None
    for seed in seeds:
        ref = None
        nodes, groups, stable = {}, {}, {}
        for arm in ARMS:
            cell, trace, run = read_cell(ROOT/label, seed, arm)
            version = version or run
            require(run == version and not run["cold"] and cell["kkt_pass"],
                    "need matched warm cells with certified allocation")
            if ref is None:
                ref = trace
                generate = factory or _generator(run["profile"])
                w = generate(seed, (run["seconds"]+86399)//86400)
                masks = _masks(w)
            require(all(np.array_equal(u, v) for u, v in zip(ref, trace)), "external mismatch")
            r = _cell(w, masks, ROOT/label/f"{seed}_{arm}.npz", run["seconds"], seed)
            rows[arm].append(r)
            groups[arm] = _pool([r])
            stable[arm] = cell["stable"]
            nodes[arm] = dict(target=r["x"].T, visits=r["visits"].T,
                              nominal_core_s=r["nominal"].T,
                              resources={k: dict(used=u, supplied=c, load=u/c)
                                         for k, (u, c) in r["resources"].items()})
        move = _difference(*(rows[k][-1] for k in ARMS))
        moves.append(move)
        systems[str(seed)] = dict(
            all_hosts=r["names"], not_all_hosts=_names(~r["universal"]), stable=stable,
            groups=groups, coupled_minus_chain=_compare(groups, [move]), by_host=nodes,
            by_host_movement={k: v.T for k, v in move.items()},
            directed_edges=w["edge"], coupled_conflicts=r["examples"],
            coupled_universal_only_conflicts=r["universal_examples"])
    groups = {k: _pool(v) for k, v in rows.items()}
    common = np.logical_and.reduce([r["universal"] for r in rows["chain"]])
    for arm, g in groups.items():
        g["unstable_seeds"] = [s for s in seeds if not systems[str(s)]["stable"][arm]]
        z = sum(r["z"] for r in rows[arm])
        for mask, key in [(common, "all_panel_hosts"), (~common, "not_all_panel_hosts")]:
            part = z[mask].sum(axis=0)
            rec = _cost(part, g["requests"], g["cost_s"])
            rec["core_s_per_request"] = part[8]/part[0] if part[0] else None
            g["classes"][key] = rec
    return _native(dict(label=label, seeds=seeds, version=version, systems=systems, groups=groups,
                        all_panel_hosts=_names(common), not_all_panel_hosts=_names(~common),
                        coupled_minus_chain=_compare(groups, moves),
                        notes=[
        "By-host matrices are host x stage, zero-based. Directed links follow directed_edges.",
        "Observed visits are marginal counts. In/out are positive and negative parts of coupled minus chain, not request matches.",
        "Resources use core seconds, MiB for each NIC or directed link, and GiB for RAM/SSD. Link sums count hops. Wire MiB counts application transfers once.",
        "Each local load divides total work including drain by arrival-window supply. Quantiles pool hosts or directed links equally.",
        "All-host eligibility is per system. All-panel-hosts takes the intersection across systems.",
        "Universal-only bounds and examples remove other businesses before re-optimizing. Actual occupancy still includes all deployments.",
        "Coexistence drops chains too large individually first. Beyond-pairs is the increase over enforcing only single and pair conflicts.",
        "Each example gives one minimum-cardinality conflicting subset, not necessarily the unique cause. Loss is over all competing businesses on the host.",
        "Extra CPU and wire include changes of capacity after service starts. Differences are descriptive, not causal estimates."]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--label", required=True)
    p.add_argument("--seeds", type=int, nargs="+", required=True)
    print(json.dumps(contention(**vars(p.parse_args())), allow_nan=False, indent=2))
