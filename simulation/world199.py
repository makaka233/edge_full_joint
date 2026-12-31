"""Online generator for the REBUILD199 physical comparison.

All streams start afresh for an independent system. A longer observation
horizon appends frames without drawing new static capacities or modifying
the earlier frames. Future frames are simulator inputs, not policy inputs.
"""
from __future__ import annotations

import numpy as np
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import Delaunay
from scipy.spatial.distance import cdist
from scipy.special import ndtr, softmax


# Reference transactions, in stage order. The table specifies distribution
# centres, not pre-generated environments or measurements of a specific SKU.
# (core-ms, parallelism, RAM GiB, private SSD GiB, compute fraction centre)
_OPERATIONS = (
    (420, 3, 3, 2, .75), (80, 2, 12, 16, .25),                        # A
    (260, 2, .5, .25, .75), (720, 4, 1, .5, .75), (160, 2, 2, 1.5, .75),  # B
    (400, 4, 1, .5, .75), (64, 2, 20, 148, .25), (176, 2, 16, 112, .5),  # C
    (56, 2, 1, .5, .75), (20, 2, 16, 48, .25), (100, 2, 20, 160, .5),    # D
    (80, 2, 16, 164, .25), (424, 4, 12, 12, .5), (100, 2, 10, 72, .25),  # E
    (60, 2, 18, 152, .25), (320, 4, 20, 20, .75),                   # F
    (110, 2, 6, 176, .25), (832, 4, 2, 1, .75), (170, 2, 3, 12, .5),     # G
    (80, 2, 8, 160, .25), (200, 2, 2, 1, .75), (400, 4, 4, 3, .75),     # H
)


def _stream(seed, key):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(seed, spawn_key=(key,))))


def _ou(rng, steps, tau, dt, width):
    """Stationary unit-variance Gaussian process, even on the first frame."""
    a = np.exp(-dt / tau)
    z = rng.standard_normal((steps, width))
    z[1:] *= np.sqrt(1.0 - a * a)
    for k in range(1, steps):
        z[k] += a * z[k - 1]
    return z


def _demand(seed, days, xy, span):
    n = len(xy)
    r = _stream(seed, 40)
    sources = r.integers(320, 641, n)
    base = r.uniform(.008, .012)
    day_amp, week_amp = r.uniform(.1, .3), r.uniform(.03, .12)
    day_phase, week_phase = r.uniform(0., 2 * np.pi, 2)
    bias = r.normal(0., .5, 8)
    sigma = r.uniform(.3, .8)
    tau = r.uniform(2., 36.)  # hours
    ell = span * r.uniform(.05, .30)  # km
    spatial = np.linalg.cholesky(np.exp(-cdist(xy, xy) / ell))
    frames = 96 * days
    hours = (np.arange(frames) + .5) / 4
    cycle = ((1. + day_amp * np.cos(2 * np.pi * hours / 24 + day_phase))
             * (1. + week_amp * np.cos(2 * np.pi * hours / 168 + week_phase)))
    # The nine independent Gaussian innovations share the same covariance
    # model. Fixed-size matrix operations make results horizon independent.
    z = _ou(_stream(seed, 41), frames, tau, .25, 9 * n).reshape(frames, 9, n)
    z = z @ spatial.T
    totals = base * cycle[:, None] * sources * (1. + .25 * np.tanh(z[:, 0]))
    share = softmax(bias + sigma * z[:, 1:].transpose(0, 2, 1), axis=2)
    rates = np.ascontiguousarray(totals[:, :, None] * share)
    return dict(demand=rates, sources=sources, base=base, regional_activity=totals/(base*sources),
                demand_hours=tau, demand_km=ell,
                day_amp=day_amp, week_amp=week_amp, day_phase=day_phase, week_phase=week_phase,
                bias=bias, demand_sd=sigma)


def _network(seed, q, xy, nic):
    """Rows 0:n = outbound NICs, n:2n = inbound NICs, then directed
    links in edge order, and finally the single external ingress.
    Each row of routes is a resource incidence vector, not a hop counter.
    """
    n = len(xy)
    rng = _stream(seed, 20)
    triangles = Delaunay(xy).simplices
    adjacent = np.stack([triangles, np.roll(triangles, 1, axis=1)], axis=2)
    edges = np.unique(np.sort(adjacent.reshape(-1, 2), axis=1), axis=0)
    a, b = edges.T
    km = np.linalg.norm(xy[a] - xy[b], axis=1) * rng.uniform(1.1, 1.5, len(edges))
    backbone = np.where(rng.random(len(edges)) < (q[a] + q[b]) / 2, 10., 2.5)
    # Paired directions have the same nominal capacity but their own
    # time-varying background traffic. GB/s and GiB/s are never conflated.
    gbps = np.r_[nic, nic, backbone, backbone, 25.]
    edge = np.vstack([edges, edges[:, ::-1]])
    link = np.full((n, n), -1, dtype=np.int32)
    link[tuple(edge.T)] = 2 * n + np.arange(len(edge))
    length = np.zeros((n, n))
    length[a, b] = length[b, a] = km
    dist, prev = dijkstra(length, directed=True, return_predecessors=True)
    if not np.isfinite(dist).all():
        raise ValueError("Delaunay graph disconnected")
    gw = int(np.argmin(xy[:, 0]))
    routes = np.zeros((n + 1, n, len(gbps)), dtype=np.int32)
    for src in range(n + 1):
        start = src if src < n else gw
        for dst in range(n):
            if src == dst:
                continue
            routes[src, dst, src if src < n else -1] = 1
            routes[src, dst, n + dst] = 1
            j = dst
            while j != start:
                k = prev[start, j]
                if k < 0 or link[k, j] < 0:
                    raise ValueError("invalid shortest path")
                routes[src, dst, link[k, j]] = 1
                j = k
    prop = np.vstack([dist, dist[gw]]) * (1000. / 2.0e8)
    return dict(edge=edge, edge_km=np.r_[km, km], nominal_bw=gbps * (1.e9 / (8 * 2**20)),
                routes=routes, prop=prop, gateway=gw)


def _catalogue(seed, v_cpu, v_mem):
    rng = _stream(seed, 30)
    offset = np.array([0, 2, 5, 8, 11, 14, 16, 19, 22], dtype=np.int32)
    biz = np.repeat(np.arange(8), np.diff(offset))
    scale = rng.uniform(.8, 1.2, 8)
    l = scale[biz]
    w, p, r, s, center = np.asarray(_OPERATIONS).T
    alpha = center + rng.uniform(-.1, .1, len(w))
    demand = .001 * w * (1. + (1. - alpha) * (l - 1.))
    inverse = alpha[:, None] / v_cpu + (1. - alpha[:, None]) / v_mem
    outputs = np.array([.5, 2/1024, 4, .0625, 8/1024, 2, 8, 8/1024,
                        4/1024, 16/1024, 16/1024, 16, 2, 32/1024, 1, 4/1024,
                        24, 6, 64/1024, 8, 1, 8/1024])
    inputs = np.array([48, 256, 320, 4, 8, 8, 8, 32]) / 1024.
    return dict(offset=offset, biz=biz, alpha=alpha, scale=scale, p=p, r=l*r, s=l*s,
                ref_r=r, ref_s=s, ref_work=w*.001, work=demand[:, None] * inverse,
                inputs=inputs, data=outputs)


def make(seed: int, days: int = 14) -> dict:
    """Generate a system. Units: seconds, core-seconds, GiB of installed
    data, MiB of traffic, MiB/s, km and requests/s. nominal_cpu is cores,
    physical_ram GiB and disk_gb decimal GB. Scalars are length-one arrays.
    The external arrival clock uses 900 s frames. Resource frames last 300 s.
    """
    if not isinstance(days, (int, np.integer)) or days <= 0:
        raise ValueError("days must be a positive integer")
    rng = _stream(seed, 10)
    n = int(rng.integers(22, 43))
    density = rng.uniform(.04, .25)
    span = np.sqrt(n / density)
    xy = rng.uniform(0., span, (n, 2))
    q = rng.uniform(.25, .75, n)
    cores = (4 + 2 * rng.binomial(4, q)).astype(float)
    memory = 16. * (2 + rng.binomial(4, q))
    disk = 240. * 2**rng.binomial(3, q)
    nic = np.array([1., 2.5, 10.])[rng.binomial(2, q)]
    ram_fraction = rng.uniform(.8, .9, n)
    v_cpu, v_mem = rng.uniform(.8, 1.2, (2, n))
    w = dict(q=q, density=density, xy=xy, span=span, nominal_cpu=cores,
             physical_ram=memory, ram_fraction=ram_fraction, ram=ram_fraction*memory,
             disk_gb=disk, ssd=disk * (1.e9 / 2**30), nic_gbps=nic,
             v_cpu=v_cpu, v_mem=v_mem)
    w.update(_network(seed, q, xy, nic))
    w.update(_catalogue(seed, v_cpu, v_mem))
    w.update(_demand(seed, days, xy, span))
    cpu_tau = rng.uniform(30., 180., n)
    bw_tau = rng.uniform(15., 120., len(w["nominal_bw"]))
    frames = 288 * days
    w.update(cpu_minutes=cpu_tau, bw_minutes=bw_tau,
             cpu=cores * (.7 + .2 * ndtr(_ou(_stream(seed, 51), frames, cpu_tau, 5., n))),
             bw=w["nominal_bw"] * (.6 + .4 * ndtr(
                 _ou(_stream(seed, 52), frames, bw_tau, 5., len(bw_tau)))))
    return {key: np.ascontiguousarray(value, dtype=np.int32 if np.asarray(value).dtype.kind in "iu"
                                      else np.float64) for key, value in w.items()}
