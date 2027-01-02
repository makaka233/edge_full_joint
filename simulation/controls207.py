"""Non-learning controls. No calls to the event engine or future traffic.

All internal scores are proposal heuristics. Only the caller may score full
actions through the physical simulator. Nothing here masks actions for D or S.
"""

from operator import index

import numpy as np

from simulation.control203 import _pack, verify


DIRECT = ('demand', 'speed', 'balance', 'cut', 'cutbalance', 'uniform',
          'alternate', 'fit', 'path', 'resource', 'colocate')
_PORTFOLIO = ('resource', 'cutbalance', 'balance', 'path', 'fit', 'demand',
              'speed', 'uniform', 'alternate', 'cut', 'colocate')


def _groups(o, rule, rng):
    """Block grouping is a deployment preference only. S still sees all copies."""
    starts = []
    for a, b in zip(o['offset'], o['offset'][1:]):
        starts.append(a)
        if b - a < 2 or rule == 'whole':
            continue
        if rule in ('cut', 'cutbalance'):
            starts.append(a + 1 + np.argmin(o['data'][a:b-1]))
        elif rule == 'mixed':
            # Random threshold on the *relative* cost of a cut in this chain.
            sizes = o['data'][a:b-1]
            starts.extend(a + 1 + np.flatnonzero(sizes <= np.quantile(sizes, rng.random())))
        else:
            starts.extend(range(a+1, b))
    return np.asarray(starts, dtype=int)


def _shadow(o, x, whole):
    """Estimate shared loads without sample paths, trials or dispatch labels.

    Backward suffix costs on the current proposal, then forward expected
    flows. The inverse-square split is a smooth proxy, never used for actual
    routing. A whole-service request incurs just one destination decision.
    """
    tau = o['work'] / o['cpu']
    inv = (o['routes'] / o['bw']).max(axis=2)
    origin = o['forecast']
    node = np.zeros_like(o['cpu'], dtype=float)
    pair = np.zeros_like(inv)
    for k, (a, b) in enumerate(zip(o['offset'], o['offset'][1:])):
        choices = []
        tail = 0.
        for i in (range(a, a+1) if whole else reversed(range(a, b))):
            size = o['inputs'][k] if i == a else o['data'][i-1]
            work = tau[a:b].sum(0) if whole else tau[i]
            cost = np.where(x[i], size * inv + o['prop'] + work + tail, np.inf)
            tail = cost.min(1)
            weight = (tail[:, None] / cost) ** 2
            choices.append((size, work, weight / weight.sum(1, keepdims=True)))
        arriving = origin[:, k]
        for size, work, conditional in reversed(choices):
            flow = arriving[:, None] * conditional
            pair += size * flow
            arriving = flow.sum(0)
            node += arriving * work
    return node, np.einsum('ij,ije->e', pair, o['routes'])


def _prices(o, shadow):
    """Estimate per-path seconds and per-MiB costs, counting shared links.

    Outstanding work and recent *offered rates* have different units.
    A congested shared hop charges all routes using that hop, including
    routes whose isolated bottleneck lies somewhere else.
    """
    routes, bw = o['routes'], o['bw']
    prev = o.get('link_rate', np.zeros_like(bw))
    predicted = prev if shadow is None else .5 * (prev + shadow[1])
    slope = (routes / bw).max(axis=2)
    slope += np.einsum('ije,e->ij', routes, predicted / bw**2)
    delay = o['prop'] + (routes * (o.get('traffic', 0.) / bw)).max(axis=2)
    return delay, slope


def _layout(o, rule, rng, *, shadow=None, weight=1., perturb=0., cover=None):
    """Allocate grouped replicas jointly against residual RAM and SSD.

    The predicted CPU share assumes assignment proportional to each replica's
    service rate. Adding one copy therefore changes the load of every host
    already serving that group. The heuristic never caps replica counts.
    """
    if rule == 'colocate':
        rule = 'whole'  # Placement only. Requests retain stage-by-stage choices.
    start = _groups(o, rule, rng)
    sizes = np.diff(np.r_[start, len(o['r'])])
    biz = o['biz'][start]
    demand = o['forecast'].sum(0)[biz]
    pin = o['pinned'].astype(bool, copy=False)
    r = np.add.reduceat(o['r'][:, None] * ~pin, start, axis=0)
    s = np.add.reduceat(o['s'][:, None] * ~pin, start, axis=0)
    time = np.add.reduceat(o['work'], start, axis=0) / o['cpu']
    speed = 1. / time
    medians = np.median(time, axis=1)
    if rule == 'fit':
        normal = np.median(time / medians[:, None], axis=0)
    m, n = time.shape
    y = np.zeros_like(time, dtype=bool) if cover is None else cover[start].copy()
    ram = o['ram'] - o['r'] @ pin - (r * y).sum(0)
    disk = o['ssd'] - o['s'] @ pin - (s * y).sum(0)
    pressure = r / o['ram'] + s / o['ssd']
    capacity = (speed * y).sum(1)
    count = y.sum(1)
    load = (demand / np.where(capacity > 0, capacity, 1.)) @ y
    if shadow is not None:
        load += shadow[0]
    queue = o.get('backlog', np.zeros(n)) / o['cpu']
    rank = rng.permutation(n)
    jitter = rng.lognormal(0., perturb, size=time.shape) if perturb else None
    protected = rule in ('resource', 'mixed', 'whole')
    network = protected or rule == 'path'
    if network:
        delay, slope = _prices(o, shadow)
        src = o['forecast'].T[biz] / np.maximum(demand[:, None], 1e-12)
        ingress = src @ delay + o['inputs'][biz, None] * (src @ slope)

    while True:
        ok = ~y & (r <= ram + 1e-10) & (s <= disk + 1e-10)
        live = ok.any(1)
        if not live.any():
            break
        if not count.all():
            if np.any((count == 0) & ~live):
                return None
            # Place the most constrained uncovered group first.
            score = pressure.mean(1) / ok.sum(1).clip(1)
            k = np.argmax(np.where(count == 0, score, -1.))
        else:
            if rule in ('uniform', 'alternate'):
                priority = -count
            elif rule in ('demand', 'cut'):
                priority = demand / count
            else:
                priority = demand / capacity
            k = np.argmax(np.where(live, priority, -np.inf))

        projected = demand[k] / (capacity[k] + speed[k])
        t = time[k]
        scale = medians[k]
        if rule == 'alternate':
            cost = (rank - k - count[k]) % n
        elif rule == 'uniform':
            cost = y.sum(0) + load / (1. + load)
        elif rule == 'speed':
            cost = t
        elif rule == 'fit':
            # Compare this group's speedup to the host's typical speedup.
            cost = t / normal + t * (load + projected) + queue
        elif rule in ('balance', 'cutbalance'):
            cost = load + projected + (t + queue) / scale
        else:
            cost = t * (1. + load + projected) + queue
        if network:
            path = np.zeros(n)
            if start[k] == o['offset'][biz[k]]:
                path += ingress[k]
            if k and biz[k-1] == biz[k] and count[k-1]:
                edge = delay + o['data'][start[k]-1] * slope
                path += edge[y[k-1], :].min(0)
            if k+1 < m and biz[k+1] == biz[k] and count[k+1]:
                edge = delay + o['data'][start[k+1]-1] * slope
                path += edge[:, y[k+1]].min(1)
            cost += weight * path
            if protected:
                # Opportunity cost of blocking another group's remaining sites.
                excluded = ok & ((r + r[k] > ram + 1e-10) |
                                 (s + s[k] > disk + 1e-10))
                excluded[k] = False
                possible = capacity + (speed * ok).sum(1)
                loss = demand / np.maximum(possible, 1e-12)
                cost += scale * (loss @ excluded + pressure[k])
        if jitter is not None:
            cost = cost * jitter[k]
        j = np.argmin(np.where(ok[k], cost, np.inf))
        if count[k]:
            load[y[k]] -= demand[k] / capacity[k]
        ram[j] -= r[k, j]
        disk[j] -= s[k, j]
        y[k, j] = True
        count[k] += 1
        capacity[k] += speed[k, j]
        load[y[k]] += demand[k] / capacity[k]

    if not count.all():
        return None
    x = np.repeat(y, sizes, axis=0)
    verify(o, x)
    verify(o, x | pin)
    return x


def choose(o, method, key):
    """One direct action, without comparison trials or a silent fallback."""
    if method not in DIRECT + ('whole',):
        raise ValueError(method)
    x = _layout(o, method, np.random.default_rng(key))
    if x is None:
        raise ValueError(f'{method}: greedy cover failed')
    return x


def proposals(o, method, key, budget):
    """Yield exactly budget trials or report failure. Count duplicates too.

    The joint and whole heuristics estimate shared loads from the previous
    proposal, never from its simulated outcome. The caller accounts separately
    for wall time, physical trial volume and realized score.
    """
    if method not in ('portfolio', 'joint', 'whole') or index(budget) < 1:
        raise ValueError((method, budget))
    rng = np.random.default_rng(key)
    prior = None
    seen = {}
    for i in range(budget):
        if method == 'portfolio':
            rule = _PORTFOLIO[i % len(_PORTFOLIO)]
        elif method == 'whole':
            rule = 'whole'
        else:
            rule = ('resource', 'mixed', 'resource', 'cutbalance')[i % 4]
        tag = rule
        shadow = None
        if i and method != 'portfolio':
            shadow = _shadow(o, prior, method == 'whole')
            tag += ':shadow'
        vary = i >= len(_PORTFOLIO) if method == 'portfolio' else i > 0
        options = dict(shadow=shadow, weight=2.**rng.uniform(-1., 1.) if vary else 1.,
                       perturb=.15 if vary else 0.)
        x = _layout(o, rule, rng, **options)
        if x is None:
            prev = o.get('prev')
            if prev is not None:
                x = np.asarray(prev, dtype=bool).copy()
                tag += ':hold'
            elif not o['pinned'].any():
                cover = _pack(o, method == 'whole')
                if cover is not None:
                    x = _layout(o, 'whole' if method == 'whole' else 'resource',
                                rng, cover=cover, **options)
                    tag += ':cover'
            if x is None:
                raise ValueError(f'{tag}: no feasible proposal')
        verify(o, x)
        verify(o, x | o['pinned'])
        if method == 'whole' and not np.array_equal(x, x[o['offset'][o['biz']]]):
            raise ValueError('incomplete whole-service proposal')
        signature = x.tobytes()
        if signature in seen:
            tag += f':duplicate-{seen[signature]}'
        else:
            seen[signature] = i
        prior = x.copy()
        yield tag, x
