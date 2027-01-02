"""Non-learning deployment controls only. No event trials, policy or future state.

The in-memory flow is a placement heuristic, not a scheduler. It assigns
fractions of observed forecast volume to price opening and sharing resources.
All real stage decisions and resource allocations remain in the common engine.
"""
from operator import index

import numpy as np

from simulation.control203 import _pack, verify
from simulation.controls207 import DIRECT, _layout, proposals as legacy


def _pressure(load):
    """Smooth price for simultaneous work. Defined even above saturation."""
    return 1. + load + load**2 + load**4


class _Plan:
    def __init__(self, o, whole, wire, opening):
        self.o, self.whole = o, whole
        self.wire, self.opening = wire, opening
        self.t = o['work'] / o['cpu']
        self.m, self.n = self.t.shape
        self.off = o['offset']
        self.slices = list(zip(self.off, self.off[1:]))
        self.forecast = o['forecast']
        self.rate = self.forecast.sum(0)
        self.scale = np.median(np.add.reduceat(self.t, self.off[:-1], axis=0), axis=1)
        self.pin = o['pinned'].astype(bool, copy=False)
        self.backlog = o.get('backlog', np.zeros(self.n)) / o['cpu']
        self.load = np.zeros(self.n)
        self.routes = o['routes']
        self.bw = o['bw']
        self.traffic = np.zeros_like(self.bw, dtype=float)
        self.delay = o['prop'] + (self.routes * (o.get('traffic', 0.) / self.bw)).max(2)
        self.history = o.get('link_rate', np.zeros_like(self.bw)) / self.bw
        i, j, e = np.nonzero(self.routes)
        degree = self.routes.sum(2).astype(int)
        self.hops = np.full((self.n, self.n, max(1, degree.max())), -1, dtype=int)
        starts = degree.cumsum()-degree.ravel()
        self.hops[i, j, np.arange(len(e))-np.repeat(starts, degree.ravel())] = e
        # Every contiguous interval is eligible, including single stages
        # and entire chains. A new interval may reuse resident stage copies.
        pairs = [(i, j) for l, u in self.slices for i in range(l, u)
                 for j in range(i+1, u+1) if not whole or (i == l and j == u)]
        self.left, self.right = np.asarray(pairs).T
        ids = np.arange(self.m)
        self.member = ((self.left[:, None] <= ids) & (ids < self.right[:, None])).astype(float)
        self.time = self.member @ self.t
        self.groups = [np.flatnonzero((self.left >= l) & (self.right <= u))
                       for l, u in self.slices]
        self.block = {(a, b): i for i, (a, b) in enumerate(pairs)}

    def _slope(self):
        price = _pressure(self.traffic / self.bw + self.history)
        # All traversed directed resources, including both ports, participate.
        # A precomputed ragged index avoids a dense (n*n*links) copy per step.
        cost = np.r_[price / self.bw, 0.][self.hops]
        premium = np.r_[(price - 1.) / self.bw, 0.][self.hops]
        return self.wire * (cost.max(2) + .25 * premium.sum(2))

    def _path(self, b, volume, origin, full):
        """Shortest suffix over contiguous intervals, priced at projected load."""
        o = self.o
        lo, hi = self.slices[b]
        group = self.groups[b]
        if full:
            group = np.array([self.block[lo, hi]])
        first, last = self.left[group], self.right[group]
        block = self.member[group, lo:hi]
        missing = ~self.resident[lo:hi]
        mr = block @ (missing * o['r'][lo:hi, None])
        ms = block @ (missing * o['s'][lo:hi, None])
        ok = (mr <= self.free_r + 1e-10) & (ms <= self.free_s + 1e-10)
        if not ok.any():
            return None
        t = self.time[group]
        # Price incremental footprint against residual capacity. Reserve
        # scarce sites by charging the loss of other services' options.
        room = mr / self.free_r.clip(1e-10) + ms / self.free_s.clip(1e-10)
        other = ~self.resident
        ar, ass = other * o['r'][:, None], other * o['s'][:, None]
        possible = (ar <= self.free_r+1e-10) & (ass <= self.free_s+1e-10)
        pressure = self.rate[o['biz']] / (possible / self.t).sum(1).clip(1e-12)
        loss = ((ar[None] + mr[:, None] > self.free_r + 1e-10) |
                (ass[None] + ms[:, None] > self.free_s + 1e-10))
        pressure[o['biz'] == b] = 0.
        excluded = np.einsum('kin,in,i->kn', loss, possible, pressure)
        base = t * _pressure(self.load + volume*t) + self.backlog
        base += self.opening * self.scale[b] * (.25*room + excluded)
        base[~ok] = np.inf
        slope = self._slope()
        ingress = origin @ (self.delay + o['inputs'][b]*slope)
        boundaries = {}
        if not full:
            for i in range(lo+1, hi):
                link = self.delay + o['data'][i-1] * slope
                np.fill_diagonal(link, np.inf)  # A local continuation is one longer block.
                boundaries[i] = link
        # A path that revisits a host may overcommit combined RAM or SSD.
        # Resolve by excluding an actual new opening at that host and reprice
        # the full path. Existing feasible continuations remain available.
        while True:
            tail, selected, onward = {}, {}, {}
            for i in range(hi-1, lo-1, -1):
                indices = np.flatnonzero(first == i)
                if not len(indices):
                    continue
                costs = base[indices].copy()
                for row, k in enumerate(indices):
                    if last[k] < hi:
                        costs[row] += tail[last[k]]
                selected[i] = indices[costs.argmin(0)]
                best = costs.min(0)
                if i > lo:
                    transition = boundaries[i] + best
                    tail[i] = transition.min(1)
                    onward[i] = transition.argmin(1)
            value = ingress + best
            if not np.isfinite(value).any():
                return None
            j = int(value.argmin())
            path = []
            i = lo
            while i < hi:
                k = selected[i][j]
                path.append((k, j))
                i = last[k]
                if i < hi:
                    j = onward[i][j]
            conflict = False
            for j in {site for _, site in path}:
                ids = [k for k, site in path if site == j]
                if (mr[ids, j].sum() > self.free_r[j]+1e-10
                        or ms[ids, j].sum() > self.free_s[j]+1e-10):
                    k = max(ids, key=lambda h: room[h, j])
                    base[k, j] = np.inf
                    conflict = True
                    break
            if not conflict:
                return [(first[k], last[k], j) for k, j in path]

    def _reserve(self, path, b, volume, origin):
        prev = None
        o = self.o
        for i, k, j in path:
            if prev is None:
                ingress = np.einsum('i,ie->e', origin, self.routes[:, j])
                self.traffic += volume * o['inputs'][b] * ingress
            else:
                self.traffic += volume * o['data'][i-1] * self.routes[prev, j]
            self.load[j] += volume * self.t[i:k, j].sum()
            new = ~self.resident[i:k, j]
            self.free_r[j] -= o['r'][i:k] @ new
            self.free_s[j] -= o['s'][i:k] @ new
            self.x[i:k, j] = self.resident[i:k, j] = True
            prev = j

    def anchors(self, x):
        """Keep a cover of the seed's contiguous groups, releasing the rest
        for complete reallocation. All released sites can be opened again."""
        y = np.zeros_like(x)
        busy = (self.rate[self.o['biz']] / (x/self.t).sum(1)) @ x
        for a, z in self.slices:
            i = a
            while i < z:
                k = i+1
                while k < z and np.array_equal(x[i], x[k]):
                    k += 1
                cost = self.t[i:k].sum(0) * _pressure(busy) + self.backlog
                j = np.argmin(np.where(x[i], cost, np.inf))
                y[i:k, j] = True
                i = k
        return y

    def build(self, seed=None, anchor=False, step=.14, grouped=False):
        o = self.o
        self.x = np.zeros_like(self.pin) if seed is None else seed.copy()
        self.resident = self.x | self.pin
        self.free_r = o['ram'] - o['r'] @ self.resident
        self.free_s = o['ssd'] - o['s'] @ self.resident
        busy = self.rate * self.scale
        # Numerical resolution of forecast volume, not a replica constraint.
        # Even services with zero demand receive a legal first placement.
        chunks = np.maximum(1, np.ceil(busy / max(step, busy.sum()/(8*self.n))).astype(int))
        urgency = busy / np.array([max(1, ((o['ram'] >= o['r'][a:z].sum()) &
                                           (o['ssd'] >= o['s'][a:z].sum())).sum())
                                   for a, z in self.slices])
        order = sorted((k/chunks[b], -urgency[b], b, k)
                       for b, count in enumerate(chunks) for k in range(count))
        for _, _, b, k in order:
            volume = self.rate[b] / chunks[b]
            origin = self.forecast[:, b] / max(self.rate[b], 1e-14)
            if grouped and volume > 0:
                # Contiguous quantiles in origin space preserve every source's
                # mass. No sampled demand or synthetic requests are generated.
                cumulative = np.r_[0., origin.cumsum()] * chunks[b]
                origin = np.diff(np.clip(cumulative - k, 0., 1.))
            full = self.whole or (anchor and k == 0)
            path = self._path(b, volume, origin, full)
            if path is None and full and not self.whole:
                path = self._path(b, volume, origin, False)
            if path is None:
                return None
            self._reserve(path, b, volume, origin)
        self._fill()
        return self.x

    def _fill(self):
        """Bid for remaining RAM and SSD with all contiguous additions.

        Value additional service rate most at high forecast pressure, including
        the capacity of adjacent stages sharing the same site. Discount blocks
        with distant incoming or outgoing neighbors. No fixed replica ceiling.
        """
        o, x = self.o, self.x
        g = self.member
        first, last = self.left, self.right
        lengths = last-first
        slope = self._slope()
        rate = self.rate[o['biz']]
        speed = 1. / (self.time * _pressure(self.load))
        left = np.zeros_like(self.t)
        right = np.zeros_like(self.t)
        for b, (a, z) in enumerate(self.slices):
            left[a] = (self.forecast[:, b] @ (self.delay + o['inputs'][b]*slope)
                       / max(self.rate[b], 1e-14))
            for i in range(a, z-1):
                link = self.delay + o['data'][i]*slope
                right[i] = link[:, x[i+1]].min(1)
                left[i+1] = link[x[i]].min(0)
        while True:
            remaining = ~(x | self.pin)
            mr = g @ (remaining * o['r'][:, None])
            ms = g @ (remaining * o['s'][:, None])
            have = g @ x == lengths[:, None]
            ok = ~have & (mr <= self.free_r+1e-10) & (ms <= self.free_s+1e-10)
            if not ok.any():
                return
            cap = (speed * have).sum(1)
            # Empty block intersections get finite value via the slowest
            # individual stage. They are opportunities, not required sites.
            solo = (x / (self.t * _pressure(self.load))).sum(1)
            substitute = 1. / (g @ (1. / solo))
            pressure = rate[first] / np.where(cap > 0, cap, substitute)
            price = mr/o['ram'] + ms/o['ssd']
            network = left[first] + right[last-1]
            gain = (pressure[:, None] * speed / (cap[:, None]+speed)
                    / (1. + network/self.time) / np.sqrt(1. + price))
            if not self.whole:
                singles = [self.block[i, i+1] for i in range(self.m)]
                gain += g @ (gain[singles] * ~x)
            k, j = np.unravel_index(np.where(ok, gain, -np.inf).argmax(), gain.shape)
            self.free_r[j] -= mr[k, j]
            self.free_s[j] -= ms[k, j]
            for i in range(first[k], last[k]):
                if x[i, j]:
                    continue
                x[i, j] = True
                if i and o['biz'][i-1] == o['biz'][i]:
                    right[i-1] = np.minimum(right[i-1], self.delay[:, j] + o['data'][i-1]*slope[:, j])
                if i+1 < self.m and o['biz'][i+1] == o['biz'][i]:
                    left[i+1] = np.minimum(left[i+1], self.delay[j] + o['data'][i]*slope[j])


def _recover(o, whole, rng):
    """Only used if the proposed heuristic found no complete cover."""
    prev = o.get('prev')
    if prev is not None:
        return ':hold', np.asarray(prev, dtype=bool).copy()
    y = _layout(o, 'whole' if whole else 'resource', rng)
    if y is None and not o['pinned'].any():
        cover = _pack(o, whole)
        if cover is not None:
            y = _layout(o, 'whole' if whole else 'resource', rng, cover=cover)
    if y is None:
        raise ValueError('no feasible proposal')
    return ':cover', y


def proposals(o, method, key, budget):
    """Exactly budget labeled actions, including duplicates and explicit fallback."""
    if method not in ('portfolio', 'whole', 'joint') or index(budget) < 1:
        raise ValueError((method, budget))
    whole = method == 'whole'
    previous = legacy(o, 'whole', key, budget+1)
    rng = np.random.default_rng(key)
    portfolio = ('colocate', 'cut', 'whole-shadow') + tuple(
        k for k in DIRECT if k not in ('colocate', 'cut'))
    saved, seen = {}, {}
    for i in range(budget):
        if whole and (i == 0 or i % 2):
            tag, x = next(previous)
            tag = '207-' + tag.split(':duplicate')[0]
        elif not whole and (i < 2 or method == 'portfolio'):
            tag = portfolio[i % len(portfolio)]
            if tag == 'whole-shadow':
                try:
                    if i == 2:
                        next(previous)
                    _, x = next(previous)
                except (ValueError, StopIteration):
                    x = None
            else:
                x = _layout(o, tag, rng, perturb=.15 if i >= len(portfolio) else 0.)
        else:
            variant = (i//2-1 if whole else i-2) % 5
            anchor = variant == 2
            add = ('colocate', 'cut')[variant] if variant < 2 and not whole else None
            tag = ('whole-flow' if whole else f'{add}-fill' if add else
                   'full-first' if anchor else 'joint-flow')
            wire, opening, step = [(1., .35, .12), (.65, .2, .14), (1., .2, .12),
                                   (.5, .1, .10), (1.5, .45, .18)][variant]
            if (not whole and i >= 7) or (whole and i >= 12):
                wire *= rng.uniform(.6, 1.6)
                opening *= rng.uniform(.4, 1.8)
                step *= rng.uniform(.8, 1.3)
            tag += f'-{i}'
            planner = _Plan(o, whole, wire, opening)
            seed = saved.get(add)
            if seed is not None and i >= 7:
                tag = f'{add}-reallocate-{i}'
                seed = planner.anchors(seed)
            x = planner.build(seed, anchor, step, grouped=i % 3 == 0)
        if x is None:
            suffix, x = _recover(o, whole, rng)
            tag += suffix
        verify(o, x)
        verify(o, x | o['pinned'])
        if whole and not np.array_equal(x, x[o['offset'][o['biz']]]):
            raise ValueError('incomplete whole-service proposal')
        if not whole and i < 2:
            saved[portfolio[i]] = x.copy()
        signature = x.tobytes()
        if signature in seen:
            tag += f':duplicate-{seen[signature]}'
        else:
            seen[signature] = i
        yield tag, x
