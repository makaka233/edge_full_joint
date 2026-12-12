"""Independent City F capacity, action-calendar and deployment price audit."""
import math

import numpy as np


def _require(valid, message):
    if not valid:
        raise ValueError(message)


def _resources(hw):
    chains = hw["services"]
    _require(len(chains) == 10 and all(2 <= len(c) <= 3 for c in chains)
             and sorted(k for c in chains for k in c) == list(range(28)), "Stage partition")
    membership = np.zeros((10, 28), dtype=int)
    for i, chain in enumerate(chains):
        membership[i, chain] = 1
    sizes = np.column_stack((hw["stage_ram_GiB"], hw["stage_ssd_GiB"])).astype(float)
    limits = np.column_stack((hw["ram_GiB"], hw["ssd_GiB"])).astype(float)
    _require(sizes.shape == (28, 2) and limits.shape == (32, 2)
             and all(np.isfinite(x).all() and (x > 0).all() for x in (sizes, limits)),
             "Invalid RAM or SSD table")
    return membership, sizes, limits


def _max_distinct(costs, limits):
    """Exact maximum number of distinct items that fit each empty host.

    For each cardinality, discard states dominated on both RAM and SSD.
    Iterating downward avoids reusing an item.
    """
    frontier = [np.zeros((1, 2))]
    bound = limits.max(axis=0)
    for item in costs:
        frontier.append(np.empty((0, 2)))
        for n in range(len(frontier)-1, 0, -1):
            pool = np.vstack((frontier[n], frontier[n-1]+item))
            pool = pool[(pool <= bound).all(axis=1)]
            if len(pool):
                pool = pool[np.lexsort((pool[:, 1], pool[:, 0]))]
                best = np.minimum.accumulate(pool[:, 1])
                pool = pool[np.r_[True, best[1:] < best[:-1]]]
            frontier[n] = pool
    maximum = np.zeros(len(limits), int)
    for n, options in enumerate(frontier):
        maximum[(options[:, None, :] <= limits).all(axis=2).any(axis=0)] = n
    return maximum


def inventory(hw):
    """One row per empty site. Individual fit counts and joint packing differ."""
    membership, sizes, limits = _resources(hw)
    full = membership @ sizes
    fit = (full[:, None, :] <= limits).all(axis=2)
    stages = (sizes[:, None, :] <= limits).all(axis=2)
    service_max = _max_distinct(full, limits)
    stage_max = _max_distinct(sizes, limits)
    _require(len(hw["roles"]) == len(hw["cpu_CU_s"]) == 32 and len(hw["regions"]) == 4,
             "Invalid city site metadata")
    return [dict(host=i, region=hw["regions"][i//8], role=hw["roles"][i],
                 cpu_CU_s=float(hw["cpu_CU_s"][i]), ram_GiB=float(cap[0]), ssd_GiB=float(cap[1]),
                 fit_services=int(fit[:, i].sum()), fit_stages=int(stages[:, i].sum()),
                 max_services=int(service_max[i]), max_stages=int(stage_max[i]))
            for i, cap in enumerate(limits)]


def _calendar(plans):
    _require(set(plans) == set("ABCD"), "Expected arms A B C D")
    for arm, x in plans.items():
        _require(isinstance(x, np.ndarray) and x.shape == (12, 28, 32) and x.dtype == bool,
                 f"{arm} needs twelve 28x32 Boolean matrices")
        changes = set((np.flatnonzero((x[1:] != x[:-1]).any(axis=(1, 2)))+2).tolist())
        _require(changes <= (set() if arm in "AB" else {5, 9}), f"{arm} switch calendar")
    for fixed, dynamic in (("A", "C"), ("B", "D")):
        _require(np.array_equal(plans[fixed][:4], plans[dynamic][:4]),
                 f"{dynamic} initial path must match {fixed}")


def audit(hw, plans):
    """Validate four actual matrix paths, returning 48 one-based period rows."""
    _calendar(plans)
    membership, sizes, limits = _resources(hw)
    owner = membership.argmax(axis=0)
    lengths = membership.sum(axis=1)
    # Price per bit is derived from its stage reservation and host capacities.
    weight = (2/32)*(sizes[:, None, :]/limits).sum(axis=2)
    rows = []
    for arm in "ABCD":
        previous = plans[arm][0]  # initial placement has no switch bill
        for gs, x in enumerate(plans[arm], 1):
            label = f"{arm} GS {gs}"
            copies = x.sum(axis=1)
            _require((copies > 0).all(), label+" missing stage coverage")
            used = x.T @ sizes
            remaining = limits-used
            _require((remaining >= 0).all(), label+" RAM/SSD capacity exceeded")
            count = membership @ x
            whole = count == lengths[:, None]
            partial = (count > 0) & ~whole
            _require(arm not in "AC" or not partial.any(), label+" incomplete co-location")
            # Each option is checked against the same remaining capacity.
            # For an incomplete host only the missing stages consume extra space.
            missing = np.stack([membership @ (~x * col[:, None]) for col in sizes.T], axis=2)
            can_finish = (missing <= remaining).all(axis=2) & ~whole
            can_add = (sizes[:, None, :] <= remaining).all(axis=2) & ~x
            new_whole = can_finish & (count == 0)
            added = x & ~previous
            removed = previous & ~x
            moves = int(np.minimum(added.sum(axis=1), removed.sum(axis=1)).sum())
            plus, minus = int(added.sum()), int(removed.sum())
            billed_add = .04*math.fsum(weight[added])
            billed_remove = .04*.25*math.fsum(weight[removed])
            rows.append(dict(arm=arm, gs=gs, replicas=int(x.sum()), redundancy=int(x.sum())-28,
                             min_copies=int(copies.min()), max_copies=int(copies.max()),
                             nonuniform=int(np.ptp(copies) > 0), single_copy_stages=int((copies == 1).sum()),
                             nonuniform_services=sum(int(np.ptp(copies[np.asarray(chain)]) > 0)
                                                     for chain in hw["services"]),
                             split_services=int(partial.any(axis=1).sum()),
                             full_hosts=int(whole.sum()), partial_hosts=int(partial.sum()),
                             fragment_replicas=int(count[partial].sum()),
                             addable_full=int(new_whole.sum()),
                             completable_full=int((can_finish & partial).sum()),
                             addable_stages=int(can_add.sum()),
                             addable_fragments=int((can_add & ~can_finish[owner]).sum()),
                             fragment_only_sites=int((can_add.any(axis=0) & ~can_finish.any(axis=0)).sum()),
                             used_sites=int(x.any(axis=0).sum()),
                             ram_GiB=float(used[:, 0].sum()), ssd_GiB=float(used[:, 1].sum()),
                             free_ram_GiB=float(remaining[:, 0].sum()),
                             free_ssd_GiB=float(remaining[:, 1].sum()),
                             changed_bits=plus+minus, added=plus, removed=minus, moved=moves,
                             increased=plus-moves, decreased=minus-moves,
                             holding=.08*math.fsum(weight[x]), switch=billed_add+billed_remove,
                             switch_add=billed_add, switch_remove=billed_remove))
            previous = x
    return rows
