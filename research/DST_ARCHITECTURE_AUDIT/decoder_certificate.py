"""Conservative minimum mandatory support for an exact target in the native decoder.

Even granting each stage a free locality slope and intercept, a final absent
host with enough remaining RAM/SSD cannot have positive optional priority.
Each present host never explained at a common slope must instead be mandatory.
"""

import numpy as np


def geometry(env, decoder_seed):
    world = env.w
    d = world.node_demand()[:, world.stage_service].T
    raw_locality = -(d @ world.path_seconds_per_mbit) / np.maximum(d.sum(1, keepdims=True), 1e-9)
    locality = (raw_locality - raw_locality.mean()) / max(raw_locality.std(), 1e-8)
    rng = np.random.default_rng(decoder_seed)
    rng.standard_normal((env.K, env.N))
    noise = rng.logistic(size=(env.K, env.N))
    return {
        "locality": locality.tolist(),
        "logistic_field": noise.tolist(),
        "sizes": env.spec.tolist(),
        "capacities": env.capacity.tolist(),
    }


def support_lower_bound(matrix, features):
    x = np.asarray(features["locality"])
    y = np.asarray(features["logistic_field"])
    sizes = np.asarray(features["sizes"])
    cap = np.asarray(features["capacities"])
    room = cap - matrix.T @ sizes
    # Requiring an extra margin for omitted-host slack only weakens the bound.
    # The native greedy allocation allows capacity tolerances of 1e-9.
    assured_free = (room[None, :, :] >= sizes[:, None, :] + 1e-8).all(axis=2)
    required = []
    for k, active in enumerate(matrix):
        hosts = np.flatnonzero(active)
        absent = np.flatnonzero((~active) & assured_free[k])
        if len(absent) == 0:
            required.append(0)
            continue
        # An optional present host p must outrank *every* assured-free absent
        # host n. Relax strict inequalities by 1e-8 and ignore stage/global
        # bounds. Its admissible slopes form one interval, possibly empty.
        dx = x[k, hosts, None] - x[k, absent][None, :]
        rhs = y[k, absent][None, :] - y[k, hosts, None] - 1e-8
        allowed = ~np.any((dx == 0) & (rhs > 0), axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratios = rhs / dx
        lo = np.where(dx > 0, ratios, -np.inf).max(1)
        hi = np.where(dx < 0, ratios, np.inf).min(1)
        allowed &= lo <= hi
        lo, hi = lo[allowed], hi[allowed]
        # At a common slope, at most this many present hosts can pass the
        # boundary. Include endpoints for a conservative closed-interval bound.
        if len(lo):
            points = np.r_[lo, hi]
            max_optional = int(((lo[:, None] <= points) & (points <= hi[:, None])).sum(0).max())
        else:
            max_optional = 0
        required.append(len(hosts) - max_optional)
    bound = sum(required)
    # A positive support cycle permits a flow-preserving perturbation in both
    # directions. No such cycle occurs in a basic transportation solution. An
    # upper-bound arc carries a whole row's work and cannot belong to a cycle.
    # The coverage fallback uses exactly one host per stage.
    limit = matrix.shape[0] + matrix.shape[1] - 1
    return {
        "mandatory_by_stage": required,
        "minimum_mandatory": bound,
        "basic_transport_limit": limit,
        "excludes_native_decoder": bound > limit,
    }
