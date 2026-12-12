"""Single-host relaxation of a static shared placement. No simulated traffic."""
import numpy as np

from .city_f_packing import _tables
from .city_f_paths import _feasible
from .environment_b_build import routes


def _pack(limit, options):
    """Multiple-choice 2D knapsack, one local subset per service."""
    best = np.full(limit + 1, np.inf)
    best[0, 0] = 0.
    for sizes, penalties in options:
        updated = np.full_like(best, np.inf)
        for (ram, ssd), penalty in zip(sizes, penalties):
            if penalty == np.inf or ram > limit[0] or ssd > limit[1]:
                continue
            view = updated[ram:, ssd:]
            np.minimum(view, best[:view.shape[0], :view.shape[1]] + penalty, out=view)
        best = updated
    return float(best.min())


def _penalties(chain, sites, times, amounts, ideal, kind):
    """Each AP/service can lose time only on hosts in a selected minimizing path."""
    powers = 1 << np.arange(len(chain))
    masks = np.arange(1 << len(chain))
    choices = masks if kind == "stage" else masks[[0, -1]]
    available = (masks[None, :] & choices[:, None]) == masks[None, :]
    losses = np.zeros((32, len(choices)))
    touched = np.zeros(32, dtype=np.int64)
    for ap, count in enumerate(amounts):
        if not count:
            continue
        costs = times[ap]
        i = int(costs.argmin())
        if not np.isclose(costs[i], ideal[ap], rtol=1e-12, atol=1e-10):
            raise ValueError("Idle minima do not match the hardware")
        for host in np.unique(sites[i]):
            touched[host] += count
            # A path can return to the same site. Combine all of its stage bits.
            used = (sites == host) @ powers
            least = np.full(len(masks), np.inf)
            np.minimum.at(least, used, costs)
            constrained = np.where(available, least, np.inf).min(axis=1)
            losses[host] += count * np.maximum(0., constrained - ideal[ap])
    return (choices[:, None] & powers) != 0, losses, touched


def bounds(hw, paths, amounts):
    """Global mean delay *loss* lower bounds. Take the maximum within kind, never sum."""
    counts = np.asarray(amounts)
    if (counts.shape != (12, 32, 10) or not np.isfinite(counts).all()
            or not (counts >= 0).all() or not (counts == np.floor(counts)).all()
            or counts.sum() == 0):
        raise ValueError("Expected nonempty twelve-period AP/service counts")
    counts = counts.astype(np.int64).sum(axis=0)
    total = int(counts.sum())
    lookup = {(p["ap"], p["service"]): p for p in paths}
    if len(paths) != 320 or set(lookup) != set(np.ndindex(32, 10)):
        raise ValueError("Expected each of the 320 AP/service pairs once")
    _, sizes, caps = _tables(hw)
    transit = routes(hw)[2]
    payload = np.asarray(hw["input_Mbit"])
    work = (np.asarray(hw["work_by_host_CU"]) if "work_by_host_CU" in hw
            else np.repeat(np.asarray(hw["work_CU"])[:, None], 32, axis=1))
    cpu = np.asarray(hw["cpu_CU_s"])
    kinds = ("full", "stage")
    options = {k: [[] for _ in range(32)] for k in kinds}
    touched = {k: np.zeros(32, dtype=np.int64) for k in kinds}
    baseline = dict.fromkeys(kinds, 0.)
    for sid, chain in enumerate(hw["services"]):
        stages = np.array(chain)
        sites = np.indices((32,)*len(chain), dtype=np.int16).reshape(len(chain), -1).T
        feasible = _feasible(sites, sizes[stages], caps)
        wireless = payload[stages[0]] / hw["ap_Mbps"]
        access = transit[:, sites[:, 0]] * payload[stages[0]]
        compute = (work[stages, sites] / cpu[sites]).sum(axis=1)
        inter = (transit[sites[:, :-1], sites[:, 1:]] * payload[stages[1:]]).sum(axis=1)
        times = (wireless + access + compute + inter) * 1000
        for kind in kinds:
            valid = feasible[kind]
            ideal = np.array([lookup[a, sid][kind+"_ms"] for a in range(32)], dtype=float)
            if not len(valid) or not np.isfinite(ideal).all():
                raise ValueError("No finite feasible idle baseline")
            baseline[kind] += float(ideal @ counts[:, sid])
            choices, losses, hits = _penalties(chain, sites[valid], times[:, valid],
                                                counts[:, sid], ideal, kind)
            touched[kind] += hits
            resources = choices @ sizes[stages]
            for host in range(32):
                options[kind][host].append((resources, losses[host]))
    result = []
    for kind in kinds:
        ideal_ms = baseline[kind] / total
        for host in range(32):
            loss = _pack(caps[host], options[kind][host]) / total
            if not np.isfinite(loss):
                raise ValueError("Even relaxed shared placement is infeasible")
            result.append(dict(kind=kind, host=host, requests=total,
                               ideal_path_requests=int(touched[kind][host]),
                               ideal_ms=ideal_ms, lower_ms=loss, shared_floor_ms=ideal_ms+loss))
    return result
