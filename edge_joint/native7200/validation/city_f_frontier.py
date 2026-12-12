"""Exact capacity breakpoints and independent integer packing certificates (zero GS)."""
from fractions import Fraction

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import eye, kron

from .city_f_packing import _local, _tables


def _scaled(cap, alpha):
    return cap * alpha.numerator // alpha.denominator


def _excluded(items, cap, r, patterns):
    """Return an integer impossibility certificate or None (still unknown)."""
    need = r * items.sum(axis=0)
    for label, value, target in zip(("ram", "ssd"), cap.sum(axis=0), need):
        if value < target:
            return dict(reason=label, available=int(value), required=int(target))
    if patterns is None:
        local = _local(items, cap)
        for label, value, target in zip(("local_ram", "local_ssd", "local_count"),
                                        local.sum(axis=0), [*need, r * len(items)]):
            if value < target:
                return dict(reason=label, available=int(value), required=int(target))
        return None

    # For every vector of weights in {1, 2}, maximize each host's
    # weighted number of distinct chains independently over all 2^10 subsets.
    weights = patterns + 1
    available = np.zeros(len(weights), dtype=np.int64)
    use = patterns @ items
    distinct, counts = np.unique(cap, axis=0, return_counts=True)
    for size, count in zip(distinct, counts):
        feasible = patterns[(use <= size).all(axis=1)]
        available += count * (weights @ feasible.T).max(axis=1)
    required = weights.sum(axis=1) * r
    if (available < required).any():
        i = (required - available).argmax()
        return dict(reason="weighted_host_subsets", weights=weights[i].tolist(),
                    available=int(available[i]), required=int(required[i]))
    return None


def _place(items, cap, r, patterns):
    """One fixed-r binary feasibility problem, capped at 2.7 solver seconds."""
    n, m = len(cap), len(items)
    if patterns is None:
        usage = kron(eye(n), items.T, format="csc")
        copies = kron(np.ones((1, n)), eye(m), format="csc")
        per_node = LinearConstraint(usage, 0, cap.ravel())
    else:
        # One feasible subset per node, including the empty subset.
        host, subset = np.nonzero(((patterns @ items)[None, :, :] <= cap[:, None, :]).all(axis=2))
        copies = patterns[subset].T
        per_node = LinearConstraint(np.eye(n)[host].T, 1, 1)
    result = milp(np.zeros(copies.shape[1]), integrality=1, bounds=Bounds(0, 1),
                  constraints=[per_node, LinearConstraint(copies, r, r)],
                  options={"time_limit": 2.7})
    if result.x is None:
        return int(result.status), None
    bits = np.rint(result.x)
    if not np.isin(bits, [0, 1]).all():
        raise ValueError("Invalid assignment")
    if patterns is None:
        return int(result.status), bits.reshape(n, m).T.astype(bool)
    selected = bits.astype(bool)
    if not np.array_equal(host[selected], np.arange(n)):
        raise ValueError("Exactly one subset required per node")
    return int(result.status), copies[:, selected].astype(bool)


def _row(kind, groups, sizes, cap, grid, r):
    items = groups @ sizes
    patterns = None
    if kind == "full":
        patterns = (np.arange(1024)[:, None] >> np.arange(10)) & 1
    # All necessary bounds are monotone. Find their first unexcluded grid point.
    lo, hi = -1, len(grid)
    proof = None
    while hi - lo > 1:
        mid = (lo + hi) // 2
        test = _excluded(items, _scaled(cap, grid[mid]), r, patterns)
        if test is None:
            hi = mid
        else:
            lo, proof = mid, dict(alpha=str(grid[mid]), **test)
    row = dict(kind=kind, r=r, excluded=proof, lower=None, upper=None, matrix=None,
               exact=False, attempts=[], breakpoints=len(grid))
    if hi == len(grid):
        return dict(row, status="impossible")
    threshold = grid[hi]
    row.update(lower=float(threshold), lower_fraction=str(threshold))
    # If the tight point has no witness, try unscaled hardware. Never tighten
    # the analytical bound from a solver failure, numerical status or timeout.
    for a in dict.fromkeys((threshold, grid[-1])):
        capacity = _scaled(cap, a)
        solver_status, allocation = _place(items, capacity, r, patterns)
        row["attempts"].append(dict(alpha=str(a), solver_status=solver_status))
        if allocation is None:
            continue
        x = allocation[groups.argmax(axis=0)]
        if (x.shape != (28, 32) or x.dtype != bool or
                not (x.sum(axis=1) == r).all() or not (x.T @ sizes <= capacity).all()):
            raise ValueError("Invalid threshold assignment")
        return dict(row, upper=float(a), upper_fraction=str(a), exact=a == threshold,
                    matrix=np.packbits(x).tobytes().hex(),
                    status="exact" if a == threshold else "bounded")
    return dict(row, status="unknown")


def frontier(hw):
    """Uniform RAM and SSD fractions of the supplied unscaled city E hardware."""
    whole, sizes, cap = _tables(hw)
    grid = sorted({Fraction(i, int(v)) for v in np.unique(cap) for i in range(int(v)+1)})
    return [_row(kind, groups, sizes, cap, grid, r)
            for kind, groups in (("full", whole), ("stage", np.eye(28, dtype=int)))
            for r in (4, 5, 6)]
