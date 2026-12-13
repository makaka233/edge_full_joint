"""Offered load under CPU-proportional routing, without queues, drops or S."""
from functools import lru_cache

import numpy as np

from .native.configuration import _cpp_array
from .native.inputs import ENVIRONMENT, SERVICES
from .native.paths import NATIVE
from .reward import RAM_NODE, RAM_STAGE, SSD_NODE, SSD_STAGE, legal


def feasibility():
    """Node indices that can accommodate one copy on an otherwise empty node."""
    def fits(stages):
        return ((RAM_STAGE[stages].sum() <= RAM_NODE + 1e-6) &
                (SSD_STAGE[stages].sum() <= SSD_NODE + 1e-5))

    chains = SERVICES["services"]
    stage = np.array([fits([k]) for k in range(28)])
    whole = np.array([fits(chain) for chain in chains])
    partial = np.array([stage[chain].any(axis=0) for chain in chains]) & ~whole
    return {key: [np.flatnonzero(row).tolist() for row in table]
            for key, table in (("whole_nodes", whole), ("stage_nodes", stage),
                               ("partial_nodes", partial))}


@lru_cache(maxsize=1)
def _routes():
    """One (source, destination, directed resource) record per actual hop."""
    text = (NATIVE / "scenario.hpp").read_text(encoding="utf-8")
    routes = np.asarray(_cpp_array(text, "ROUTE"))
    lengths = np.asarray(_cpp_array(text, "ROUTE_L"))
    src, dst, hop = np.nonzero(np.arange(routes.shape[2]) < lengths[:, :, None])
    return src, dst, routes[src, dst, hop]


def path_time(profile):
    """Seconds per Mbit along each registered path at the usable directed rates."""
    rates = np.asarray(profile['directed_bandwidth_mbps'], dtype=float)
    if rates.shape != (104,) or not np.isfinite(rates).all() or (rates <= 0).any():
        raise ValueError('Expected 104 positive finite directed link rates')
    src, dst, link = _routes()
    seconds = np.zeros((32, 32))
    np.add.at(seconds, (src, dst), 1. / rates[link])
    return seconds


def _metrics(rps, seconds, colocated, boundaries):
    # Weight co-location by transitions, and delay by requests.
    names = ("wireless", "first_wired", "interstage", "cpu")
    ms = {name: float(v * 1000 / rps) if rps else None
          for name, v in zip(names, seconds)}
    total = seconds.sum()
    ms["total"] = float(total * 1000 / rps) if rps else None
    return dict(rps=float(rps), isolated_ms=ms,
                interstage_fraction=float(seconds[2] / total) if total else None,
                colocation_rate=float(colocated / boundaries) if boundaries else None)


def budget(matrix, rates, whole=False):
    """Static demand per second, with independent stage choices unless whole.

    rates[access, service] is in requests/s. Directed link indices follow
    scenario.hpp. Isolated times include every offered request, with no return
    transmission after the last stage. They do not predict the completed cohort.
    """
    x = np.asarray(matrix)
    rates = np.asarray(rates, dtype=float)
    if x.shape != (28, 32) or x.dtype != bool or not x.any(axis=1).all():
        raise ValueError("Expected a boolean 28x32 layout covering all stages")
    if rates.shape != (32, 10) or not np.isfinite(rates).all() or (rates < 0).any():
        raise ValueError("Expected finite nonnegative 32x10 rates")

    cpu = np.asarray(ENVIRONMENT["cpu"], dtype=float)
    bw = np.asarray(ENVIRONMENT["directed_bandwidth_mbps"], dtype=float)
    wireless = ENVIRONMENT["ap_mbps"]
    work = np.asarray(SERVICES["work"], dtype=float)
    size = np.asarray(SERVICES["input"], dtype=float)
    chains = SERVICES["services"]
    weights = x * cpu
    p = weights / weights.sum(axis=1, keepdims=True)
    src, dst, link = _routes()

    def traffic(flow):
        return np.bincount(link, flow[src, dst], minlength=len(bw))

    first = np.zeros_like(bw)
    between = np.zeros_like(bw)
    assigned = np.zeros_like(cpu)
    ap = rates @ size[[chain[0] for chain in chains]]
    seconds = np.zeros(4)
    colocated = boundaries = 0.
    by_service = []
    for j, chain in enumerate(chains):
        k = chain[0]
        if whole and not (x[chain] == x[k]).all():
            raise ValueError(f"Whole-chain layout has inconsistent hosts for service {j}")
        rps = rates[:, j].sum()
        node_work = rps * (work[chain] @ p[chain])
        access_flow = traffic(size[k] * np.outer(rates[:, j], p[k]))
        transitions = rps * (len(chain) - 1)
        same = transitions if whole else 0.
        inter_flow = np.zeros_like(bw)
        if not whole:
            for a, b in zip(chain, chain[1:]):
                same += rps * (p[a] @ p[b])
                inter_flow += traffic(rps * size[b] * np.outer(p[a], p[b]))
        times = np.array([rps * size[k] / wireless, (access_flow / bw).sum(),
                          (inter_flow / bw).sum(), (node_work / cpu).sum()])
        by_service.append(_metrics(rps, times, same, transitions))
        seconds += times
        assigned += node_work
        first += access_flow
        between += inter_flow
        colocated += same
        boundaries += transitions

    region_rates = rates.reshape(4, 8, 10).sum(axis=1)
    origin = region_rates @ np.array([work[chain].sum() for chain in chains])
    ram, ssd = x.T @ RAM_STAGE, x.T @ SSD_STAGE
    peak = dict(cpu=float(max(assigned / cpu)), ram=float(max(ram / RAM_NODE)),
                ssd=float(max(ssd / SSD_NODE)), ap=float(max(ap / wireless)),
                link=float(max((first + between) / bw)))
    return dict(
        whole=bool(whole), layout_legal=bool(legal(x)),
        load_below_capacity=max(peak["cpu"], peak["link"], peak["ap"]) < 1.,
        region_rps_by_service=region_rates.tolist(), region_origin_cu_s=origin.tolist(),
        region_assigned_cu_s=assigned.reshape(4, 8).sum(axis=1).tolist(),
        region_capacity_cu_s=cpu.reshape(4, 8).sum(axis=1).tolist(),
        node_cu_s=assigned.tolist(), ram_gib=ram.tolist(), ssd_gib=ssd.tolist(),
        ap_mbps=ap.tolist(), first_link_mbps=first.tolist(),
        interstage_link_mbps=between.tolist(), link_mbps=(first + between).tolist(),
        peak_utilization=peak, by_service=by_service,
        **_metrics(rates.sum(), seconds, colocated, boundaries))
