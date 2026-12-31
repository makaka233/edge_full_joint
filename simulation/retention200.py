"""Static whole-chain retention bounds for REBUILD200, without any simulation.

For stage i and host j let v_ij be the actual number of visits. For each
business b let W_bj sum either v_ij or v_ij * work_ij over its stages.
Enumerate every business subset fitting host j's RAM and SSD as whole chains.
The host's maximum retained weight is max_A sum_{b in A} W_bj. Summing these
maxima relaxes global coverage and any constraints on traffic or scheduling.
The complement is therefore a *lower* bound on forced reassignment.

The two objectives have independent optima. Core seconds are valued on the
original host. These bounds measure assignment changes, not extra latency,
extra work, or the number of distinct requests that would change.
"""
from __future__ import annotations

import argparse
import json
import re

import numpy as np

from simulation.audit200 import ROOT, STAGES, read_cell, require
from simulation.world200 import make


MASKS = np.arange(256)
SUBSETS = (MASKS[:, None] >> np.arange(8)) & 1


def _coverage(feasible):
    """Exact feasibility only. The per-host weight bound relaxes this test."""
    reachable = np.zeros(256, dtype=bool)
    reachable[0] = True
    for column in feasible.T:
        choices = MASKS[column]
        if not len(choices):
            return False
        at = np.bitwise_or.outer(MASKS[reachable], choices)
        reachable.fill(False)
        reachable[at.ravel()] = True
    return bool(reachable[-1])


def _measure(weight, full, feasible):
    single_fit = feasible[1 << np.arange(8)]
    eligible = weight*single_fit
    # Minimize displaced weight directly to avoid subtracting nearly equal
    # floating-point totals. The empty set is always available.
    displaced = (1-SUBSETS) @ eligible
    conflict = np.where(feasible, displaced, np.inf).min(axis=0)
    return dict(total=weight.sum().item(),
                already_whole=weight[full].sum().item(),
                partial=weight[~full].sum().item(),
                chain_too_large=weight[~single_fit].sum().item(),
                coexistence_conflict=conflict.sum().item())


def _static(w, x, visits):
    off = w["offset"]
    require(np.array_equal(np.diff(off), STAGES), "stage mapping")
    require(x.shape == visits.shape == w["work"].shape, "stage-host matrix shape")
    require((visits >= 0).all() and (visits == np.floor(visits)).all() and
            (visits[x == 0] == 0).all(), "visits outside static deployment")
    require(np.isfinite(w["work"]).all() and (w["work"] > 0).all(), "nominal work")
    add = lambda a: np.add.reduceat(a, off[:-1], axis=0)
    feasible = np.ones((256, x.shape[1]), dtype=bool)
    for size, capacity in (("r", "ram"), ("s", "ssd")):
        require((w[size] @ x <= w[capacity]+1e-9).all(), f"actual target exceeds {capacity}")
        feasible &= (SUBSETS @ add(w[size]))[:, None] <= w[capacity]+1e-9
    count = add(x)
    full = count == STAGES[:, None]
    partial = (count > 0) & ~full
    weight = add(visits.astype(np.int64))
    required = (1 << np.arange(8)) @ (weight > 0)
    preserved = (MASKS[:, None] & required) == required
    whole_possible = _coverage(feasible)
    replay = _coverage(feasible & preserved)
    return dict(
        counts=dict(hosts=x.shape[1], replicas=int(x.sum()),
                    whole_groups=int(full.sum()), partial_groups=int(partial.sum()),
                    replicas_in_whole_groups=int(count[full].sum()),
                    replicas_in_partial_groups=int(count[partial].sum()),
                    unused_replicas=int(((x > 0) & (visits == 0)).sum()),
                    unused_whole_groups=int((full & (weight == 0)).sum()),
                    unused_partial_groups=int((partial & (weight == 0)).sum()),
                    hosts_forcing_reassignment=int((~(feasible & preserved).any(axis=0)).sum())),
        complete_chains_feasible=whole_possible, full_visit_support_feasible=replay,
        visits=_measure(weight, full, feasible),
        nominal_core_s=_measure(add(visits*w["work"]), full, feasible))


def _pool(rows):
    def combined(field):
        return {k: sum(r[field][k] for r in rows) for k in rows[0][field]}

    result = dict(applicable=True, systems=len(rows), counts=combined("counts"),
                  complete_chains_feasible=all(r["complete_chains_feasible"] for r in rows),
                  full_visit_support_feasible=all(r["full_visit_support_feasible"] for r in rows))
    for key in ("visits", "nominal_core_s"):
        m = combined(key)
        lower = m["chain_too_large"] + m["coexistence_conflict"]
        m.update(forced_lower=lower, retained_upper=m["total"]-lower)
        for part in ("already_whole", "partial", "chain_too_large",
                     "coexistence_conflict", "forced_lower", "retained_upper"):
            m[part+"_share"] = m[part]/m["total"]
        result[key] = m
    return result


def retention(label, seeds, arms, factory=make):
    """Read a complete panel. Never pool a changing arm over its static seeds."""
    seeds, arms = [int(i) for i in seeds], list(arms)
    require(seeds and arms and len(set(seeds)) == len(seeds) and len(set(arms)) == len(arms),
            "empty or duplicate systems/arms")
    require(all(re.fullmatch(r"[A-Za-z0-9_-]+", s) for s in [label, *arms]), "unsafe name")
    directory = ROOT / label
    systems, groups = {}, {}
    rows, changes = ({arm: [] for arm in arms} for _ in range(2))
    version = None
    for seed in seeds:
        cells = systems[str(seed)] = {}
        reference = None
        for arm in arms:
            _, trace, run = read_cell(directory, seed, arm)
            version = version or run
            require(version == run, "different revisions, profiles, binaries or horizons")
            if reference is None:
                reference = trace
                w = factory(seed, (run["seconds"]+86399)//86400)
            require(all(np.array_equal(u, v) for u, v in zip(reference, trace)),
                    f"{seed}_{arm}: different external streams")
            with np.load(directory/f"{seed}_{arm}.npz", allow_pickle=False) as d:
                targets = d["x"]
                if not (targets == targets[0]).all() or d["meta"][-1, 13] != 1:
                    changes[arm].append(seed)
                    cells[arm] = dict(applicable=False, reason="changing deployment")
                    continue
                row = _static(w, targets[0], d["visits"][-1])
            cells[arm] = _pool([row])
            rows[arm].append(row)
    for arm in arms:
        groups[arm] = (dict(applicable=False, changing_seeds=changes[arm])
                       if changes[arm] else _pool(rows[arm]))
    return dict(label=label, seeds=seeds, arms=arms, version=version, groups=groups,
                systems=systems, notes=[
                    "One group is one business at one host. Visits are stage executions.",
                    "Chain too large counts all weight from chains that cannot fit alone.",
                    "Coexistence conflict is the minimum further loss among the remaining chains.",
                    "The 256-subset maxima relax coverage independently for each host and objective.",
                    "If complete_chains_feasible is false, no global whole-chain comparator exists.",
                    "Full visit support feasibility checks coverage and assets, not routing or scheduler replay.",
                    "Nominal core seconds use original host costs. No latency or request-count bound follows."])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--label", required=True)
    p.add_argument("--seeds", nargs="+", type=int, required=True)
    p.add_argument("--arms", nargs="+", required=True)
    print(json.dumps(retention(**vars(p.parse_args())), allow_nan=False, indent=2))
