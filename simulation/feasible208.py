"""Fluid pressure audit for one *fixed* legal deployment. No policy or placement search.

For each service and source, send its expected size per second along the
deployed layers. Minimize the largest resource work / mean supply ratio.
Whole-service flow has just one decision arc, with all stage work charged to
its destination. A layered flow has conservation at each intermediate site.
All services share the same CPU, port and directed link constraints.

This is a mean-flow model. It ignores time order and treats stage and payload
noise as mean-one conditional on routing. Actual adaptive routing can correlate
with realized sizes. Neither result establishes stochastic stability or delay.
"""
import numpy as np
from scipy.sparse import csc_matrix, csr_matrix, vstack
from scipy.special import ndtr

from simulation.capacity207 import _solve
from simulation.control203 import verify


def _rates(w, n, window):
    if window:
        if len(w['cpu']) < 3 or len(w['bw']) < 3:
            raise ValueError('three supply frames required')
        rate = w['demand'][0]
        return rate, rate*w['scale'][0], w['cpu'][:3].mean(0), w['bw'][:3].mean(0)
    # Exponential tilting of the shared N(0,1) local factor by .30 shifts
    # the scale probit by .28*.30. The daily cosine averages to zero.
    scale = .70 + .60*ndtr(.28*.30/np.sqrt(2.))
    return w['base'], w['base']*scale, np.full(n, .775), .775*w['nominal_bw']


def _arcs(w, x, whole, mass):
    """Sparse blocks for demand injection, layer conservation and resource incidence."""
    n = x.shape[1]
    rhs, blocks = [], []
    total = 0.
    for b, (first, end) in enumerate(zip(w['offset'], w['offset'][1:])):
        src = np.flatnonzero(mass[:, b])
        if not len(src):
            continue
        row = len(rhs)
        rhs.extend(mass[src, b])
        stop = first+1 if whole else end
        total += (stop-first)*mass[src, b].sum()
        for stage in range(first, stop):
            dst = np.flatnonzero(x[stage])
            i, j = np.repeat(src, len(dst)), np.tile(dst, len(src))
            outgoing = row + np.repeat(np.arange(len(src)), len(dst))
            row = len(rhs)
            if stage+1 == stop:
                incoming = np.full(len(i), -1)
            else:
                incoming = row + np.tile(np.arange(len(dst)), len(src))
                rhs.extend(np.zeros(len(dst)))
            work = w['work'][first:end].sum(0) if whole else w['work'][stage]
            size = w['inputs'][b] if stage == first else w['data'][stage-1]
            blocks.append((outgoing, incoming, i*n+j, j, work[j], np.full(len(i), size)))
            src = dst
    return np.asarray(rhs), total, map(np.concatenate, zip(*blocks))


def check(w, x, whole, window=False):
    """Return the bottleneck load ratios and primal/dual checks, using no future policy actions.

    window=False uses stationary mean demand and availability. window=True
    is retrospective and uses the first 900 s only. Indices are zero-based.
    Network indices refer to physical bandwidth columns, including the 2*n
    NIC rows preceding the directed links. Ties report the first maximum.
    """
    x = np.asarray(x)
    verify(w, x)
    n = x.shape[1]
    offsets = w['offset']
    if (not n or offsets[0] != 0 or offsets[-1] != len(x) or np.any(np.diff(offsets) <= 0)):
        raise ValueError('invalid stage offsets')
    if whole and not np.array_equal(x, np.repeat(x[offsets[:-1]], np.diff(offsets), axis=0)):
        raise ValueError('incomplete whole-service copy')
    rate, mass, cpu, bw = _rates(w, n, window)
    m = len(bw)
    if (rate.shape != (n, len(offsets)-1) or mass.shape != rate.shape or cpu.shape != (n,)
            or m < 2*n or w['routes'].shape != (n, n, m)
            or w['inputs'].shape != (len(offsets)-1,) or w['data'].shape != (len(x),)):
        raise ValueError('inconsistent physical dimensions')
    if any(not np.isfinite(a).all() or np.any(a < 0) for a in
           (w['inputs'], w['data'], rate, mass)) or any(
            not np.isfinite(a).all() or np.any(a <= 0) for a in (w['work'], cpu, bw)):
        raise ValueError('invalid rates or work')
    local = np.eye(n, dtype=bool)
    routes = w['routes']
    if (not np.array_equal(routes[:, :, :n], (~local)[:, :, None] & local[:, None, :])
            or not np.array_equal(routes[:, :, n:2*n], (~local)[:, :, None] & local[None, :, :])
            or not np.array_equal(routes[:, :, 2*n:].any(2), ~local)
            or not np.isin(routes[:, :, 2*n:], [0, 1]).all()):
        raise ValueError('missing or inconsistent physical route')

    pressure = dual = error = 0.
    loads = np.zeros(n+m)
    rhs, total, columns = _arcs(w, x, whole, mass)
    count = 0
    if total > 0:
        start, arrive, pair, dst, work, size = columns
        count = len(start)
        col = np.arange(count)
        inward = arrive >= 0
        incidence = csc_matrix((np.r_[np.ones(count), -np.ones(inward.sum())],
                                (np.r_[start, arrive[inward]], np.r_[col, col[inward]])),
                               shape=(len(rhs), count))
        host = csc_matrix((work/cpu[dst], (dst, col)), shape=(n, count))
        paths = csr_matrix(routes.reshape(n*n, m), dtype=float)
        wire = paths[pair].T.multiply(size).multiply(1./bw[:, None])
        usage = vstack([host, wire], format='csc')
        _, dual, error, loads = _solve(usage, incidence, rhs, total)
        pressure = float(loads.max())
    out = dict(whole=bool(whole), window=bool(window), expected_hz=float(rate.sum()),
               mass_hz=float(mass.sum()), arcs=count, conservation_rows=len(rhs),
               pressure=pressure, dual=dual, residual=error, fits=pressure <= 1.,
               overload_certified=dual > 1.+1e-7)
    for name, start, stop in (('cpu', 0, n), ('network', n, n+m),
                              ('nic', n, 3*n), ('link', 3*n, n+m)):
        values = loads[start:stop]
        peak = float(values.max(initial=0.))
        index = None if peak == 0. else int(values.argmax())+max(start-n, 0)
        out[name+'_peak'] = peak
        out['cpu_node' if name == 'cpu' else name+'_index'] = index
    return out
