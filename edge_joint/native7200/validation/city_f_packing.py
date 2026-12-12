"""Zero-GS packing certificates. Never supply these diagnostic layouts to a policy."""
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import eye, hstack, kron


TIME_LIMIT = 8.0


def _tables(hw):
    chains = hw["services"]
    if (len(chains) != 10 or any(len(c) not in (2, 3) for c in chains)
            or sorted(k for c in chains for k in c) != list(range(28))):
        raise ValueError("Expected a partition of 28 stages into ten chains")
    group = np.zeros((10, 28), dtype=int)
    for i, chain in enumerate(chains):
        group[i, chain] = 1
    tables = []
    for prefix, rows in (("stage_", 28), ("", 32)):
        a = np.column_stack([hw[prefix+key+"_GiB"] for key in ("ram", "ssd")])
        units = a * np.array([4., 1.])
        if (units.shape != (rows, 2) or not np.isfinite(units).all() or
                not (units > 0).all() or not np.array_equal(units, np.rint(units))):
            raise ValueError("Expected positive quarter-GiB RAM and integer-GiB SSD")
        tables.append(units.astype(np.int64))
    return group, *tables


def _local(items, cap):
    """Independent per-host maxima over all distinct subsets in both dimensions."""
    limit = np.minimum(cap.max(axis=0), items.sum(axis=0))
    best = np.full(limit+1, -1, dtype=int)
    best[0, 0] = 0
    for r, s in items:
        old = best[:-r, :-s]
        best[r:, s:] = np.maximum(best[r:, s:], np.where(old >= 0, old+1, -1))
    maxima = []
    for r, s in cap:
        valid = best[:r+1, :s+1]
        used_r, used_s = np.nonzero(valid >= 0)
        maxima.append((used_r.max(), used_s.max(), valid.max()))
    return np.asarray(maxima)


def _witness(items, cap, upper):
    """Binary item placement on 32 hosts and an integer shared replication level."""
    hosts, n = len(cap), len(items)
    host_use = hstack([kron(eye(hosts), items.T), np.zeros((2*hosts, 1))])
    copies = hstack([kron(np.ones((1, hosts)), eye(n)), -np.ones((n, 1))])
    result = milp(np.r_[np.zeros(hosts*n), -1.], integrality=1,
                  bounds=Bounds(0, np.r_[np.ones(hosts*n), upper]),
                  constraints=[LinearConstraint(host_use, 0, cap.ravel()),
                               LinearConstraint(copies, 0, 0)],
                  options={"time_limit": TIME_LIMIT, "mip_rel_gap": 0.})
    if result.x is None:
        return np.zeros((n, hosts), dtype=bool), int(result.status)
    values = np.rint(result.x[:-1]).reshape(hosts, n)
    if not np.isin(values, [0, 1]).all():
        raise ValueError("Non-binary solver witness")
    return values.T.astype(bool), int(result.status)


def _diagnose(sizes, cap, groups):
    items = groups @ sizes
    unit = items.sum(axis=0)
    raw = cap.sum(axis=0)//unit
    local = _local(items, cap)
    usable = local[:, :2].sum(axis=0)//unit
    fits = (items[:, None, :] <= cap).all(axis=2).sum(axis=1)
    bounds = dict(ram=int(raw[0]), ssd=int(raw[1]), host_fit=int(fits.min()),
                  local_ram=int(usable[0]), local_ssd=int(usable[1]),
                  local_items=int(local[:, 2].sum()//len(items)))
    upper = min(bounds.values())
    allocation, status = _witness(items, cap, upper)
    # Validate the decoded matrix in exact integer arithmetic. Neither a
    # solver status nor its dual bound is used as an impossibility proof.
    x = allocation[groups.argmax(axis=0)]
    lower = int(x[0].sum())
    if (x.shape != (28, 32) or x.dtype != bool or lower > upper or
            not np.all(x.sum(axis=1) == lower) or not np.all(x.T @ sizes <= cap)):
        raise ValueError("Invalid packing certificate")
    return dict(lower=lower, upper=upper, optimal=lower == upper,
                covered=lower > 0, matrix=np.packbits(x).tobytes().hex(),
                bounds=bounds, eligible_hosts=fits.tolist(), solver_status=status)


def diagnose(hw):
    """Return checkable bounds and row-major big-bit-order matrix witnesses."""
    whole, sizes, cap = _tables(hw)
    return dict(full=_diagnose(sizes, cap, whole),
                stage=_diagnose(sizes, cap, np.eye(28, dtype=int)))
