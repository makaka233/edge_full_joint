"""Offline static-target diagnostics. Never dispatch, deploy, or train with this LP.

One unit of flow is one unit of expected request size per second. Integrating
each demand/scale cell before aggregation preserves their correlation. Stage
multipliers have mean one in the fluid model. Assignment in the actual engine
can correlate with those multipliers, and time ordering matters. Neither LP
feasibility nor infeasibility alone certifies a stochastic stability result.
"""
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csc_matrix, csr_matrix, hstack, vstack

from simulation.control203 import verify


def _seconds(length, step, end):
    return np.clip(end - step*np.arange(length), 0., step)


def _solve(a, e, rhs, total, cost=None):
    """Minimize peak pressure or minimize solo time subject to pressure <= 1."""
    peak = cost is None
    if peak:
        upper = hstack([a, -np.ones((a.shape[0], 1))], format='csc')
        equal = hstack([e, csc_matrix((e.shape[0], 1))], format='csc')
        objective = np.r_[np.zeros(a.shape[1]), 1.]
        limit = np.zeros(a.shape[0])
    else:
        upper, equal, objective, limit = a, e, cost, np.ones(a.shape[0])
    opt = linprog(objective, A_ub=upper, b_ub=limit, A_eq=equal, b_eq=rhs,
                  bounds=(0., None), method='highs',
                  options={'primal_feasibility_tolerance': 1e-8,
                           'dual_feasibility_tolerance': 1e-8})
    if not opt.success:
        raise RuntimeError(f'fluid LP failure: {opt.message}')
    flow = opt.x[:a.shape[1]]
    pressure = a @ flow
    error = max(float(np.abs(e @ flow-rhs).max()), float(-flow.min()),
                float(pressure.max() - (opt.fun if peak else 1.)))
    # Check a dual lower estimate. Each layer carries its entire service's
    # flow, so sum(flow) = total for *every* feasible solution. This bounds
    # the effect of a small reduced-cost violation on any candidate optimum.
    z = np.minimum(opt.ineqlin.marginals, 0.)
    if peak:
        z /= max(1., -z.sum())
    y = opt.eqlin.marginals
    defect = np.maximum(0., (a.T @ z + e.T @ y - objective[:a.shape[1]]).max())
    bound = float(rhs @ y + limit @ z - total*defect)
    if (not np.isfinite([error, bound, opt.fun]).all() or error > 1e-7
            or abs(opt.fun-bound) > 2e-6*max(1., opt.fun)):
        raise RuntimeError(f'fluid LP residual: {error}, primal {opt.fun}, dual {bound}')
    return float(opt.fun), bound, error, pressure


def capacity(w, x, end, whole=False):
    """Analyze [0, end) with one static legal deployment.

    peak_ratio is the minimum maximum expected work / integrated supply.
    solo_ms uses the same flow constraints and a unit pressure ceiling.
    safe_solo_ms relaxes capacity, permits the smallest stage multipliers,
    and prices all paths and hosts at their peak supplies. Both omit upload,
    propagation, waiting and competition, and average over expected arrivals.
    They are not lower bounds on a particular random finite sample.
    """
    verify(w, x)
    offsets = w['offset']
    if whole and not np.array_equal(x, np.repeat(x[offsets[:-1]], np.diff(offsets), axis=0)):
        raise ValueError('whole-service target must include each full chain')
    if not 0 < end <= min(300.*len(w['cpu']), 300.*len(w['bw']), 900.*len(w['demand'])):
        raise ValueError('invalid analysis interval')
    dt = _seconds(len(w['demand']), 900., end)
    requests = float(dt @ w['demand'].sum((1, 2)))
    if not np.isfinite(requests) or requests <= 0:
        raise ValueError('zero or invalid expected demand')
    mass = np.einsum('t,tnb,tnb->nb', dt/end, w['demand'], w['scale'])
    if not np.isfinite(mass).all() or (mass < 0).any() or mass.sum() <= 0:
        raise ValueError('invalid expected size')
    def supply(values):
        duration = _seconds(len(values), 300., end)
        return (duration/end) @ values, values[:np.count_nonzero(duration)].max(axis=0)
    cpu, fast = supply(w['cpu'])
    bw, wide = supply(w['bw'])
    n, m = len(cpu), len(bw)
    routes = csr_matrix(w['routes'].reshape(n*n, m), dtype=float)
    inverse = (w['routes'] / wide).max(axis=2)

    # Variables are arcs between successive layers, never complete chains.
    # A row per source imposes its demand. At each intermediate execution
    # site an outgoing row shares the same index as the preceding inflow.
    blocks = []
    rhs = []
    total = relaxed = 0.
    for b, (left, right) in enumerate(zip(offsets, offsets[1:])):
        src = np.flatnonzero(mass[:, b])
        if not src.size:
            continue
        injected = mass[src, b]
        row = len(rhs)
        rhs.extend(injected)
        paths = []
        stop = left+1 if whole else right
        total += (stop-left)*injected.sum()
        for i in range(left, stop):
            dst = np.flatnonzero(x[i])
            count = len(src)*len(dst)
            si, di = np.repeat(src, len(dst)), np.tile(dst, len(src))
            stage = w['work'][left:right].sum(0) if whole else w['work'][i]
            work = stage[di]
            size = w['inputs'][b] if i == left else w['data'][i-1]
            processor = work / fast[di]
            wire = size * inverse[si, di]
            start = row + np.repeat(np.arange(len(src)), len(dst))
            row = len(rhs)
            if i+1 < stop:
                arrive = row + np.tile(np.arange(len(dst)), len(src))
                rhs.extend(np.zeros(len(dst)))
            else:
                arrive = np.full(count, -1)
            blocks.append((start, arrive, si*n+di, di, work, np.full(count, size),
                           processor+wire))
            # The physical engine samples eps in [.85, 1.15] and intermediate
            # factors in [.8, 1.2]. Initial ingress has no such multiplier.
            paths.append((.85*processor + (1. if i == left else .8)*wire)
                         .reshape(len(src), len(dst)))
            src = dst
        tail = 0.
        for arc in reversed(paths):
            tail = np.min(arc + tail, axis=1)
        relaxed += float(injected @ tail)
    start, arrive, pair, dst, work, size, cost = map(np.concatenate, zip(*blocks))
    k = np.arange(len(start))
    internal = arrive >= 0
    eq = csc_matrix((np.r_[np.ones(len(k)), -np.ones(internal.sum())],
                     (np.r_[start, arrive[internal]], np.r_[k, k[internal]])),
                    shape=(len(rhs), len(k)))
    rhs = np.asarray(rhs)
    host = csc_matrix((work / cpu[dst], (dst, k)), shape=(n, len(k)))
    network = routes[pair].T.multiply(size).multiply(1. / bw[:, None])
    a = vstack([host, network], format='csc')
    ratio, lower, error, pressures = _solve(a, eq, rhs, total)
    scale = 1000.*end/requests
    report = dict(whole=bool(whole), expected_requests=requests,
                  expected_mass=float(mass.sum()*end), arcs=int(len(k)),
                  conservation_rows=int(len(rhs)), resource_rows=int(n+m),
                  peak_ratio=ratio, peak_dual=lower, peak_residual=error,
                  cpu_peak=float(pressures[:n].max()),
                  network_peak=float(pressures[n:].max(initial=0.)),
                  safe_solo_ms=float(relaxed*scale), solo_ms=None,
                  solo_dual_ms=None, solo_residual=None)
    if ratio <= 1.:
        solo, dual, error, _ = _solve(a, eq, rhs, total, cost=cost)
        report.update(solo_ms=float(solo*scale), solo_dual_ms=float(dual*scale),
                      solo_residual=error)
    return report
