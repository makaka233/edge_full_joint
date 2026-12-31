"""Non-learning deployment comparator using only the current observation.

Demand is spread over feasible chain paths using a soft minimum. All paths
share host and directed-link load estimates. These estimates rank placements
only. The real S and continuous allocator remain unchanged.
"""
import numpy as np

from simulation.capacity199 import balanced
from simulation.control199 import choose as reference, verify, _Planner


class WholeInfeasible(ValueError):
    """No packing of one complete copy of each business exists."""


def _whole(x, offsets):
    return np.array_equal(np.minimum.reduceat(x, offsets[:-1], axis=0),
                          np.maximum.reduceat(x, offsets[:-1], axis=0))


def _whole_start(w):
    """Exact eight-item cover, only if greedy whole-chain starts all failed.

    A legal whole-chain layout implies a packing of one copy per business
    by discarding surplus copies. The reverse implication is immediate.
    """
    lo = w["offset"][:-1]
    need = np.stack([np.add.reduceat(w[k], lo) for k in ("r", "s")], 1)
    room = np.stack([w["ram"], w["ssd"]], 1)
    x = np.zeros((len(lo), len(room)), dtype=np.int32)

    def pack(left):
        if not left:
            return True
        fit = (need[:, None] <= room+1.e-10).all(2)
        b = min(left, key=lambda i: fit[i].sum())
        seen = set()
        for j in np.flatnonzero(fit[b]):
            key = tuple(room[j])
            if key in seen:
                continue
            seen.add(key)
            room[j] -= need[b]
            if pack([i for i in left if i != b]):
                x[b,j] = 1
                return True
            room[j] = key
        return False

    if not pack(list(range(len(lo)))):
        raise WholeInfeasible("No complete-chain cover fits the RAM and SSD budgets")
    plan = _Planner("topo", w)
    plan.x[:] = np.repeat(x, np.diff(w["offset"]), axis=0)
    plan.fill()
    return plan.x.astype(np.int32)


class _Network:
    def __init__(self, w, whole=False):
        self.w = w
        self.whole = whole
        self.n = len(w["ram"])
        self.ix = np.arange(self.n)
        self.paths = w["routes"][:self.n]
        self.rows, self.links = np.nonzero(self.paths.reshape(self.n**2, -1))
        self.speed = w["bw"]
        self.work = w["work"]
        self.share = self.work / w["cpu"]
        self.solo = self.work / np.minimum(w["cpu"], w["p"][:, None])
        self.background = w["backlog"] / (14400. * w["cpu"])
        self.prop = w["prop"][:self.n]
        self.parts = []
        self.masks = []
        self.groups = []
        for b, (lo, hi) in enumerate(zip(w["offset"][:-1], w["offset"][1:])):
            sl = slice(lo, hi)
            # The simulator's unobserved per-stage work mark is U(.85,1.15).
            # Its root sum of variances gives the path smoothing scale.
            tau = .15 / np.sqrt(3) * np.linalg.norm(self.solo[sl].mean(1))
            self.parts.append((sl, w["demand"][:, b], tau,
                               np.r_[w["inputs"][b], w["data"][sl]]))
            mask = np.zeros((2**(hi-lo), len(self.work)), bool)
            mask[:, sl] = np.arange(len(mask))[:, None] >> np.arange(hi-lo) & 1
            self.masks.extend(mask)
            self.groups.extend([b]*len(mask))
        self.masks = np.array(self.masks)
        self.groups = np.array(self.groups)
        self.lo = w["offset"][:-1]
        self.lengths = np.diff(w["offset"])
        self.rate = w["demand"].sum(0)
        self.service = w["cpu"] / self.work
        # For each business, give its stages nonnegative reference weights
        # summing to one. Any host can earn at most max_i q_i C_j / W_ij
        # units of this weighted work per second, even with perfect S.
        q = self.work.mean(1)
        self.q = q / np.repeat(np.add.reduceat(q, self.lo), self.lengths)

    def lower(self, x):
        """Mean outstanding requests over 300 s under frozen mean inputs.

        A single request contributes at most 1.5*1.15 reference units
        to each cut. Within a business use the strongest cut only. This
        is a forecast, never an added placement constraint.
        """
        service = self.service*x
        single = np.minimum.reduceat(service.sum(1), self.lo)
        chain = np.maximum.reduceat(service*self.q[:,None], self.lo, axis=0).sum(1)
        return (300./(2.*1.5*1.15))*np.maximum(0., self.rate-np.minimum(single, chain))

    def rates(self, load, usage):
        # A finite approximation to 1/(1-rho) for scoring, continued above
        # saturation without imposing a forbidden utilisation threshold.
        def busy(r):
            return r + r*r
        times = self.solo + self.share*busy(load)
        per_mib = (1 + busy(usage))/self.speed
        tx = np.zeros(self.n**2)
        np.maximum.at(tx, self.rows, per_mib[self.links])
        return times, tx.reshape(self.n, self.n)

    def flows(self, x, load, usage, moves=False):
        times, tx = self.rates(load, usage)
        if moves and hasattr(self, 'marginal'):
            traffic = self.flows(x,load,usage)[3].sum(0)
            times,tx = self.marginal(load,usage,traffic)
        visits = np.empty_like(times)
        volumes = np.zeros((len(self.parts), self.n, self.n))
        propagation = np.zeros(len(self.parts))
        gains = []
        for b, (sl, demand, tau, sizes) in enumerate(self.parts):
            traffic = volumes[b]
            a = times[sl]
            # Removing a common constant in each layer preserves all odds.
            weight = np.exp(np.maximum((a.min(1, keepdims=True)-a)/tau, -75.))
            z = weight*x[sl]
            net = np.exp(np.maximum(-(sizes[:, None, None]*tx+self.prop)/tau, -75.))
            left, right = [net[0]], [net[-1].T]
            for i in range(len(a)-1):
                left.append((left[-1]*z[i]) @ net[i+1])
            for i in range(len(a)-1, 0, -1):
                right.append((right[-1]*z[i]) @ net[i].T)
            right.reverse()
            normal = (left[0]*z[0]*right[0]).sum(1)
            factor = demand/normal
            for i in range(len(a)):
                v = (left[i]*z[i])*right[i]*factor[:, None]
                visits[sl.start+i] = v.sum(0)
                if i == 0:
                    traffic += sizes[0]*v
                    propagation[b] += (v*self.prop).sum()
                if i+1 == len(a):
                    traffic += sizes[-1]*v.T
                    propagation[b] += (v.T*self.prop).sum()
                else:
                    # Sum over origins before routing each hop, retaining
                    # the dependency between the two consecutive stages.
                    f = ((left[i]*z[i]*factor[:,None]).T @
                         (right[i+1]*z[i+1])) * net[i+1]
                    traffic += sizes[i+1]*f
                    propagation[b] += (f*self.prop).sum()
            if moves:
                gains.extend(self.gains(sl, left, right, weight, z, net,
                                        x[sl], demand, normal, tau))
        if moves:
            return np.asarray(gains)
        cpu = self.background + np.sum(visits*self.share, axis=0)
        link = np.bincount(self.links, weights=volumes.sum(0).ravel()[self.rows],
                           minlength=len(self.speed))/self.speed
        return cpu, link, visits, volumes, propagation

    def gains(self, sl, left, right, weight, z, net, x, demand, normal, tau):
        """Exact change in path log mass at fixed prices for each host mask.

        The partition function is multilinear in the binary placements.
        Its cross terms include joint opens, closes and within-chain swaps.
        """
        deriv = [l*r*a for l,r,a in zip(left, right, weight)]
        adj = [left[i]*right[i+1]*weight[i]*weight[i+1] for i in range(len(x)-1)]
        if len(x)==3:
            edge = left[0]*right[2]*weight[0]*weight[2]
            bridge = edge * (net[1]*z[1]*net[2].T).sum(1)
            triple = edge * weight[1]
        for mask in range(2**len(x)):
            d = ((mask >> np.arange(len(x))) & 1)[:,None]-x
            change = sum(u*v for u,v in zip(deriv,d))
            change += sum(u*d[i]*d[i+1] for i,u in enumerate(adj))
            if len(x)==3:
                change += d[0]*d[2]*(bridge + d[1]*triple)
            # Removing the only replica is excluded by the candidate mask.
            ratio = np.maximum(1.+change/normal[:,None], 1.e-15)
            yield tau * (demand @ np.log(ratio))

    def cost(self, x, steps=8):
        # Method of successive averages over complete flow assignments.
        cpu = self.background.copy()
        link = np.zeros_like(self.speed)
        v, f, prop = 0., 0., 0.
        for k in range(1, steps+1):
            u, h, a, b, c = self.flows(x, cpu, link)
            cpu += (u-cpu)/k
            link += (h-link)/k
            v += (a-v)/k
            f += (b-f)/k
            prop += (c-prop)/k
        times, tx = self.rates(cpu, link)
        cost = np.add.reduceat((times*v).sum(1), self.lo) + (tx*f).sum((1,2)) + prop
        score = np.maximum(cost, self.lower(x)).sum()
        return float(score), cpu, link

    def proposals(self, x, cpu, link):
        """Rank all replacements of one or two service masks on one host."""
        gain = self.flows(x, cpu, link, True)
        delta = self.masks.astype(int)[:,:,None] - x[None,:,:]
        stage = np.repeat(np.arange(len(self.parts)), np.diff(self.w["offset"]))
        delta *= (self.groups[:,None] == stage)[:,:,None]
        coverage = (delta + x.sum(1)[None,:,None] > 0).all(1)
        if self.whole:
            counts = self.masks.sum(1)
            coverage &= ((counts == 0) | (counts == self.lengths[self.groups]))[:,None]
        # One unchanged second mask also admits every single-service edit.
        ok = coverage[:,None] & coverage[None,:]
        ok &= (self.groups[:,None] != self.groups)[:,:,None]
        for key, cap in (("r","ram"), ("s","ssd")):
            need = self.w[key] @ delta
            ok &= need[:,None] + need[None,:] <= self.w[cap] - self.w[key] @ x + 1.e-10
        score = np.where(ok, gain[:,None] + gain[None,:], -np.inf)
        idx = score.reshape(-1,self.n).argmax(0)
        p, q = np.divmod(idx, len(gain))
        val = score[p,q,self.ix]
        order = np.argsort(-val)
        return [(j, delta[p[j],:,j]+delta[q[j],:,j]) for j in order if val[j]>1.e-10]


def choose(w, prev=None, whole=False, common=False):
    """Return the legal target directly. No event rollout or future frame."""
    model = _Network(w, whole)
    if common:
        from simulation.social200 import Shared
        model=Shared(w,whole)
    if prev is None:
        starts = [balanced(w), reference("topo", w)]
        if whole or common:
            starts.extend([reference("demand", w), reference("speed", w)])
            starts = [a for a in starts if _whole(a, w["offset"])]
            if not starts:
                starts = [_whole_start(w)]
        else:
            starts.extend([balanced(w,True), reference("joint",w)])
    else:
        verify(w, prev)
        if whole and not _whole(prev, w["offset"]):
            raise ValueError("Previous placement was not a whole-chain layout")
        starts = [prev]
    def assess(x):
        cost, cpu, link = model.cost(x)
        if prev is not None:
            # Price changed artifacts on every traversed directed resource.
            volume = (w["s"] @ ((x != 0) & (prev == 0)))*1024.
            load = volume @ w["routes"][-1] / (14400.*w["bw"])
            cost += ((link+load)**2 - link**2).sum()
        return cost, cpu, link
    x, state = min(((a, assess(a)) for a in starts), key=lambda pair:pair[1][0])
    for _ in range(6):
        options = model.proposals(x, *state[1:])
        if not options:
            break
        best, candidate = state, x
        # Test simultaneous edits as well as single-host exchanges. The
        # budget limits search work, never the physical action constraints.
        for size in (len(options), (len(options)+1)//2):
            y = x.copy()
            for j,d in options[:size]:
                if (y.sum(1)+d > 0).all():
                    y[:,j] += d
            s = assess(y)
            if s[0] < best[0]:
                best, candidate = s, y
        for j,d in options[:6]:
            y = x.copy()
            y[:,j] += d
            s = assess(y)
            if s[0] < best[0]:
                best, candidate = s, y
        if best[0]>=state[0]:
            break
        state, x = best, candidate
    out = np.ascontiguousarray(x, np.int32)
    verify(w,out)
    if whole and not _whole(out, w["offset"]):
        raise RuntimeError("Internal error: split chain in whole control")
    return out
