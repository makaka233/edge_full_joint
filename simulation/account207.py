"""Offline checks on a fully drained trajectory. Never enter policy state."""
from hashlib import sha256

import numpy as np

from simulation.control203 import verify
from simulation.physical205 import META, REQUEST_COLUMNS, STATS


_BLOCK = 32768
_TAPE = 'arrival_id service arrival_s upload_s access size'.split()
_FIELDS = [REQUEST_COLUMNS.index(k) for k in _TAPE]


def _require(ok, label):
    if not ok:
        raise ValueError('trajectory audit: ' + label)


def _same(x, y, label):
    _require(np.allclose(x, y, rtol=2e-8, atol=2e-8), label)


def _in_range(value, base, spread, label):
    # The native request trace stores realized delays and size, but not each
    # stage's independent multiplier. These are support checks, not replay.
    tolerance = 2e-8 * np.maximum(1., base)
    _require(np.all(np.abs(value - base) <= spread * base + tolerance), label)


def _ratio(x, y):
    return float(x / y) if y > 0 else None


def _addresses(raw):
    """Exactly one row for each ID. One integer per request, no full sort."""
    q = len(raw)
    addr = np.full(q, -1, dtype=np.int32 if q < 2**31 else np.int64)
    for k in range(0, q, _BLOCK):
        chunk = raw[k:k+_BLOCK]
        _require(np.isfinite(chunk).all(), 'nonfinite record')
        ids = chunk[:, 0]
        _require(((ids >= 0) & (ids < q) & (ids == np.floor(ids))).all(), 'arrival ID')
        addr[ids.astype(np.intp)] = np.arange(k, k+len(chunk))
    _require(addr.min() >= 0, 'duplicate or missing arrival ID')
    return addr


def _check_routes(w):
    n = len(w['ram'])
    routes = w['routes']
    remote = ~np.eye(n, dtype=bool)
    # Native resource order is n egress NICs, n ingress NICs, then directed
    # links. NIC use is checked here but excluded from physical hop counts.
    eye = np.eye(n, dtype=bool)
    _require(np.array_equal(routes[:, :, :n], remote[:, :, None] & eye[:, None, :])
             and np.array_equal(routes[:, :, n:2*n], remote[:, :, None] & eye[None, :, :]),
             'path endpoints')
    trunk = routes[:, :, 2*n:]
    _require(np.isin(trunk, [0, 1]).all() and np.array_equal(trunk.any(2), remote),
             'path incidence')
    if 'edge' in w:
        # A directed source-to-destination walk with no branches or cycles.
        edge = w['edge']
        _require(edge.shape == (trunk.shape[2], 2), 'directed link count')
        nxt = np.full((n, n, n), -1, dtype=int)
        i, j, e = np.nonzero(trunk)
        nxt[i, j, edge[e, 0]] = edge[e, 1]
        i, j = np.nonzero(remote)
        hops = trunk.sum(2)[i, j]
        v = i.copy()
        for step in range(int(hops.max(initial=0))):
            use = step < hops
            v[use] = nxt[i[use], j[use], v[use]]
            _require((v[use] >= 0).all() and not np.any((v == j) & (step+1 < hops)),
                     'disconnected path')
        _require(np.array_equal(v, j), 'wrong path destination')


def _totals(w, rec, raw, end, whole):
    addr = _addresses(raw)
    _check_routes(w)
    q, n, b = len(raw), len(w['ram']), len(w['inputs'])
    offset = w['offset']
    lengths = np.diff(offset)
    fit = ((w['r'][:, None] <= w['ram'] + 1e-9) &
           (w['s'][:, None] <= w['ssd'] + 1e-9))
    fastest = np.min(np.where(fit, w['work'] / w['cpu'].max(0), np.inf), axis=1)
    solo = np.add.reduceat(fastest, offset[:-1])
    tape, floors = sha256(), sha256()
    seen = np.zeros((n, b))
    visits = np.zeros_like(w['work'], dtype=float)
    by_service = np.zeros_like(rec['stats'], dtype=float)
    ingress = np.zeros((n, n))
    base_middle = np.zeros_like(ingress)
    offered = np.zeros(n)
    peak_inv = (w['routes'] / w['bw'].max(0)).max(2)
    lower = 0.
    last = 0.
    max_error = 0.
    for k in range(0, q, _BLOCK):
        z = raw[addr[k:k+_BLOCK]]
        tape.update(np.ascontiguousarray(z[:, _FIELDS], dtype='<f8'))
        floors.update(np.ascontiguousarray(z[:, 8], dtype='<f8'))
        _, service, arrival, upload, wired, cpu, middle, finish, floor = z[:, :9].T
        access, size = z[:, 14:16].T
        _require((service == np.floor(service)).all() and service.min() >= 0
                 and service.max() < b and (access == np.floor(access)).all()
                 and access.min() >= 0 and access.max() < n, 'service or access')
        biz, src = service.astype(int), access.astype(int)
        _require(arrival[0] >= last and (np.diff(arrival) >= 0).all() and arrival[-1] < end,
                 'arrival order or horizon')
        last = arrival[-1]
        elapsed = finish - arrival
        tolerance = 2e-9 + 32 * np.spacing(np.maximum(finish, 1.))
        err = np.abs(elapsed - (upload + wired + cpu + middle))
        _require(((err <= tolerance) & (size > 0) & (upload > 0) & (cpu > 0)
                  & (wired >= 0) & (middle >= 0) & (floor >= upload)
                  & (floor <= upload + cpu + tolerance)).all(), 'latency decomposition')
        _in_range(floor - upload, solo[biz] * size, .15, 'optimistic compute floor')
        lower += floor.sum()
        max_error = max(max_error, float(err.max()))
        seen += np.bincount(src*b+biz, minlength=n*b).reshape(n, b)

        def add(name, values, group=biz):
            by_service[:, STATS.index(name)] += np.bincount(group, values, minlength=b)

        for name, values in zip(('time', 'upload', 'ingress', 'cpu', 'middle', 'uplink_mib'),
                                (elapsed, upload, wired, cpu, middle, w['inputs'][biz]*size)):
            add(name, values)
        nodes = z[:, 9:14]
        _require((nodes == np.floor(nodes)).all(), 'non-integer execution site')
        previous = src.copy()
        crossed = np.zeros(len(z), dtype=bool)
        min_middle = np.zeros(len(z))
        for pos in range(5):
            active = lengths[biz] > pos
            _require((nodes[~active, pos] == -1).all(), 'padding')
            if not active.any():
                continue
            group = biz[active]
            stage = offset[group] + pos
            dest = nodes[active, pos].astype(int)
            _require(((dest >= 0) & (dest < n)).all() and fit[stage, dest].all(),
                     'invalid execution site')
            visits += np.bincount(stage*n+dest, minlength=visits.size).reshape(visits.shape)
            work = w['work'][stage, dest] * size[active]
            offered += np.bincount(dest, work, minlength=n)
            add('work', work, group)
            source = previous[active]
            remote = source != dest
            add('transfers', remote.astype(float), group)
            if pos == 0:
                amount = w['inputs'][group] * size
                _require(np.array_equal(remote, wired > 0), 'ingress path')
                _require((wired + tolerance >= amount * peak_inv[source, dest]
                          + w['prop'][source, dest]).all(), 'ingress below path floor')
                add('ingress_mib', amount * remote, group)
                ingress += np.bincount(source*n+dest, amount*remote, minlength=n*n).reshape(n, n)
            else:
                amount = w['data'][stage-1] * size[active]
                add('logical_mib', amount, group)
                add('remote_mib', amount * remote, group)
                add('remote_count', remote.astype(float), group)
                crossed[active] |= remote
                min_middle[active] += .8 * amount * peak_inv[source, dest] + w['prop'][source, dest]
                base_middle += np.bincount(source*n+dest, amount*remote,
                                           minlength=n*n).reshape(n, n)
            previous[active] = dest
        _require(np.array_equal(crossed, middle > 0) and (middle + tolerance >= min_middle).all(),
                 'interstage path')
        _require(not whole or not crossed.any(), 'whole-service request changed site')
    _require(np.array_equal(seen, rec['seen']) and np.array_equal(visits, rec['visits']),
             'request or execution census')
    stats = rec['stats']
    for name in ('time', 'upload', 'ingress', 'cpu', 'middle', 'uplink_mib', 'ingress_mib',
                 'transfers', 'remote_count'):
        j = STATS.index(name)
        _same(by_service[:, j], stats[:, j], name)
    for name, spread in [('logical_mib', .2), ('remote_mib', .2), ('work', .15)]:
        j = STATS.index(name)
        _in_range(stats[:, j], by_service[:, j], spread, name)
    _in_range(rec['offered'], offered, .15, 'CPU demand by node')
    ing = np.einsum('ij,ije->e', ingress, w['routes'])
    mid = rec['traffic'] - ing
    _in_range(mid, np.einsum('ij,ije->e', base_middle, w['routes']), .2, 'per-link traffic')
    remote = stats[:, STATS.index('remote_mib')].sum()
    _same(mid[:n].sum(), remote, 'remote egress')
    _same(mid[n:2*n].sum(), remote, 'remote ingress')
    logical = stats[:, STATS.index('logical_mib')].sum()
    flow = dict(logical_mib=float(logical), remote_mib=float(remote),
                ingress_mib=float(ing[:n].sum()), remote_share=_ratio(remote, logical),
                ingress_mib_hops=float(ing[2*n:].sum()),
                remote_mib_hops=float(np.maximum(mid[2*n:], 0.).sum()) if remote else 0.,
                mib_hops=float(rec['traffic'][2*n:].sum()))
    return dict(tape=tape.hexdigest(), floor_ms=float(1000*lower/q),
                request_audit=dict(tape_fields=_TAPE, floor_sha256=floors.hexdigest(),
                                   floor_sum_s=float(lower), max_clock_error_s=max_error,
                                   multiplier_check='range only, per-stage draws absent'),
                flow=flow)


def _resources(w, x, stats):
    """Post-hoc diagnostics on the last target. Do not infer replay exposure."""
    off, r, s = w['offset'], w['r'], w['s']
    ram, disk = w['ram'], w['ssd']
    lengths = np.diff(off)
    mem, store = [np.add.reduceat(v, off[:-1]) for v in (r, s)]
    def fits(m, d):
        return (m[..., None] <= ram + 1e-9) & (d[..., None] <= disk + 1e-9)
    possible = fits(mem, store)
    individual = fits(r, s)
    all_parts = np.logical_and.reduceat(individual, off[:-1], axis=0)
    some_parts = np.logical_or.reduceat(individual, off[:-1], axis=0)
    a, b = np.triu_indices(len(mem), 1)
    separate = possible[a] & possible[b]
    together = fits(mem[a]+mem[b], store[a]+store[b])
    # Four footprints is a scale test, not an allowance for duplicate copies
    # of a single stage on the same node.
    light = fits(4*mem, 4*store).mean(1) >= .5
    copies = x.sum(1)
    full = np.logical_and.reduceat(x, off[:-1], axis=0).sum(1)
    requests = stats[:, STATS.index('arrivals')]
    demand = np.repeat(requests, lengths)
    shares = dict(services=np.ones(len(mem)), stages=lengths, requests=requests,
                  node_work=stats[:, STATS.index('work')], ram=mem, ssd=store,
                  logical=stats[:, STATS.index('logical_mib')], delay=stats[:, STATS.index('time')],
                  remote=stats[:, STATS.index('remote_mib')],
                  last_ram=np.add.reduceat(r*copies, off[:-1]),
                  last_ssd=np.add.reduceat(s*copies, off[:-1]))
    group = dict(definition='At least half the nodes individually fit 4 full RAM and SSD footprints',
                 services=[str(w['names'][i]) for i in np.flatnonzero(light)],
                 share={k: _ratio(v[light].sum(), v.sum()) for k, v in shares.items()})
    static = dict(service_sites=int(possible.size), whole_fit=int(possible.sum()),
                  some_stage_but_not_whole=int((some_parts & ~possible).sum()),
                  each_stage_but_not_whole=int((all_parts & ~possible).sum()),
                  no_whole_nodes=int((~possible.any(0)).sum()),
                  only_ssd_excludes=int(((mem[:, None] <= ram+1e-9) & ~possible).sum()),
                  only_ram_excludes=int(((store[:, None] <= disk+1e-9) & ~possible).sum()),
                  service_pairs_fit_separately=int(separate.sum()),
                  conflict_pairs=int((separate & ~together).sum()))
    # A proximity diagnostic for compute alone. Ignores paths, simultaneous
    # work and temporal variation and is not evidence of true equivalence.
    t = np.where(x, w['work'] / w['cpu'].mean(0), np.inf)
    near = (t <= 1.10*t.min(1)[:, None]).sum(1)
    target = dict(ram_share=(r@x / ram).tolist(), ssd_share=(s@x / disk).tolist(),
                  stage_copies=copies.tolist(), complete_sites=full.tolist(),
                  request_weighted_complete_sites=float(np.average(full, weights=requests)),
                  request_share_with_full_site=float(np.average(full > 0, weights=requests)),
                  visit_weighted_options=float(np.average(copies, weights=demand)),
                  visit_weighted_within_10pct_solo=float(np.average(near, weights=demand)))
    return dict(light=group, scarcity=static, last_deployment=target)


def _load(w, rec, end):
    """All work due to arrivals divided by integrated supply. Include partial
    frames. During drain the engine holds the last executed frame constant."""
    duration = np.clip(end - 300.*np.arange(len(w['cpu'])), 0., 300.)
    tail = max(0., rec['meta'][META.index('time')] - end)
    last = np.flatnonzero(duration)[-1]
    def pressure(supply, quantity):
        window = duration @ supply
        rho = quantity / window
        busy = quantity / (window + tail*supply[last])
        _require((busy <= 1.+1e-7).all(), 'integrated supply exceeded')
        return dict(arrival_pressure=rho.tolist(), including_drain=busy.tolist(),
                    max_pressure=float(rho.max()), max_busy=float(busy.max()),
                    over_one=int((rho > 1).sum()))
    return dict(cpu=pressure(w['cpu'], rec['offered']), link=pressure(w['bw'], rec['traffic']),
                total_cpu_pressure=float(rec['offered'].sum() / (duration @ w['cpu']).sum()))


def audit(w, x, rec, raw, end, whole=False):
    """Audit one drained, nonempty system. Additional memory is one row
    address per request plus fixed-size blocks and node/route tables."""
    _require(0 < end <= len(w['cpu'])*300., 'horizon')
    _require(raw.ndim == 2 and raw.shape[1] == len(REQUEST_COLUMNS) and len(raw), 'raw shape')
    _require(not rec['meta'][META.index('open')] and not rec['refs'].any()
             and rec['meta'][META.index('time')] >= end, 'trajectory not drained')
    _require(len(raw) == rec['stats'][:, STATS.index('done')].sum(), 'request count')
    verify(w, x)
    _require(np.array_equal(rec['target'], x), 'last target')
    if whole:
        _require(np.array_equal(x, x[w['offset'][w['biz']]]), 'whole-service target')
    if rec['meta'][META.index('deployments')] == 1:
        _require(not np.any((rec['visits'] > 0) & (x == 0)), 'execution outside static target')
    return {**_totals(w, rec, raw, end, whole), **_resources(w, x, rec['stats']),
            'load': _load(w, rec, end)}
