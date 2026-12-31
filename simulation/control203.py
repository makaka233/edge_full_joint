"""Causal, non-learning physical comparisons. No restrictions on the dispatcher.

All scores below are deployment heuristics. Real cost comes only from the
event engine. No future traffic or fitted parameters enter these functions.
"""
import numpy as np


POLICIES = ("speed", "demand", "topo", "split", "joint", "dynamic")


def _pack(w, whole):
    """Find a one-copy cover, or prove that no such packing exists.

    Discarding extra copies preserves feasibility. Hosts with identical
    residual RAM and SSD are interchangeable for this existence check.
    """
    lo = w["offset"][:-1]
    need = np.stack([w["r"], w["s"]], axis=1)
    if whole:
        need = np.add.reduceat(need, lo, axis=0)
    room = np.stack([w["ram"], w["ssd"]], axis=1).astype(float)
    x = np.zeros((len(need), len(room)), dtype=bool)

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
                x[b, j] = True
                return True
            room[j] = key
        return False

    if (need.sum(0) > room.sum(0)+1.e-9).any() or not pack(list(range(len(need)))):
        return None
    return np.repeat(x, np.diff(w["offset"]), axis=0) if whole else x


def verify(w, x):
    """Reject illegal requests, never change the chosen matrix."""
    if x.shape != w["work"].shape or not np.all((x == 0) | (x == 1)):
        raise ValueError("Bad deployment matrix")
    if not x.any(1).all():
        raise ValueError("Missing stage")
    if ((w["r"] @ x > w["ram"] + 1e-9).any() or
            (w["s"] @ x > w["ssd"] + 1e-9).any()):
        raise ValueError("Deployment exceeds physical budget")


class _Planner:
    def __init__(self, mode, w):
        self.mode = mode
        self.w = w
        self.cpu, self.work = w["cpu"], w["work"]
        self.m, self.n = self.work.shape
        self.r, self.s, self.R, self.S = w["r"], w["s"], w["ram"], w["ssd"]
        self.parts = [slice(int(i), int(j))
                      for i, j in zip(w["offset"][:-1], w["offset"][1:])]
        self.b = np.repeat(np.arange(len(self.parts)), np.diff(w["offset"]))
        self.d = w["demand"].copy()
        # Even CPU-only competitors see the true volume of each business.
        self.rate = self.d.sum(0)[self.b]
        self.mu = self.cpu[None, :] / self.work
        self.time = self.work / np.minimum(w["p"][:, None], self.cpu)
        self.path = mode not in ("speed", "demand")
        self.chain = mode in ("speed", "demand", "topo")
        self.delay = w["prop"][:self.n]
        self.wire = (w["routes"] / w["bw"]).max(-1)
        self.x = np.zeros_like(self.work, dtype=bool)
        self.p = np.average(w["p"], weights=self.rate * self.work.mean(1))
        self.groups = []
        self.indices = []
        for part in self.parts:
            k = part.stop - part.start
            subset = np.arange(1, 2**k) if not self.chain else np.array([2**k-1])
            g = np.zeros((len(subset), self.m), dtype=bool)
            g[:, part] = (subset[:, None] & (1 << np.arange(k))) != 0
            self.indices.append(slice(len(self.groups), len(self.groups)+len(g)))
            self.groups.extend(g)
        self.groups = np.array(self.groups)
        self.which = self.b[self.groups.argmax(1)]
        self.g = self.groups.astype(float)
        self.benefit = np.zeros((len(self.g), self.n))

    def room(self):
        return self.R - self.r @ self.x, self.S - self.s @ self.x

    def cover(self):
        # Reserve an empty host per uncovered stage only when that
        # certificate applies. Otherwise a greedy dead end requires an
        # independent packing check before declaring infeasibility.
        reserve = (self.m <= self.n and self.r.max() <= self.R.min()
                   and self.s.max() <= self.S.min())
        def prior(i):
            sl = self.parts[i]
            k = np.count_nonzero((self.R >= sum(self.r[sl])) &
                                 (self.S >= sum(self.s[sl])))
            return k, -self.d[:, i].sum() * self.work[sl].sum(0).mean()
        load = np.zeros(self.n)
        for i in sorted(range(len(self.parts)), key=prior):
            sl = self.parts[i]
            start = sl.start
            while start < sl.stop:
                R, S = self.room()
                free = ~self.x.any(0)
                for end in range(sl.stop, start, -1):
                    v = slice(start, end)
                    allowed = (R >= self.r[v].sum()) & (S >= self.s[v].sum())
                    unplaced = (~self.x.any(1)).sum() - (end - start)
                    if reserve and free.sum() <= unplaced:
                        allowed &= ~free
                    if not allowed.any():
                        continue
                    new = self.work[v].sum(0) * self.rate[start]
                    obj = self.time[v].sum(0) * self.rate[start]
                    obj += (2*load + new) * new / self.cpu / self.p
                    if self.path:
                        link = self.wire
                        obj += self.d[:, i] @ (self.delay + link*self.w["inputs"][i])
                    j = np.where(allowed, obj, np.inf).argmin()
                    self.x[v, j] = True
                    load[j] += new[j]
                    start = end
                    break
                else:
                    cover = _pack(self.w, whole=True)
                    if cover is None:
                        cover = _pack(self.w, whole=False)
                    if cover is None:
                        raise ValueError("No stage cover fits the RAM and SSD budgets")
                    self.x[:] = cover
                    break
            if self.x.any(1).all():
                break
        if not reserve and self.chain and any(
                not self.x[sl].all(0).any() for sl in self.parts):
            # A split greedy start is not proof that whole placement fails.
            cover = _pack(self.w, whole=True)
            if cover is not None:
                self.x[:] = cover

    def paths(self, b, nodes):
        """All legal inter-stage paths, using isolated work and link times.

        Evaluate the cost reduction for any subset opened on a candidate
        node. A route can also return to it after a remote middle stage.
        """
        sl = self.parts[b]
        gi = self.indices[b]
        route = self.wire
        tx = [self.delay + route*d for d in
              [self.w["inputs"][b], *self.w["data"][sl][:-1]]]
        c = np.where(self.x[sl], self.time[sl], np.inf)
        nstage = len(c)
        left, right = [tx[0]], [None]*nstage
        right[-1] = np.zeros_like(route)
        for i in range(nstage-1):
            # Extend only through deployed replicas.
            use = self.x[sl][i]
            h = left[i][:, use] + c[i, use]
            left.append((h[:, :, None] + tx[i+1][use]).min(axis=1))
        for i in range(nstage-1, 0, -1):
            use = self.x[sl][i]
            h = right[i][:, use] + c[i, use]
            right[i-1] = (h[:, :, None] + tx[i].T[use]).min(axis=1)
        current = (left[-1] + c[-1] + right[-1]).min(axis=1)
        bits = self.groups[gi, sl, None] | self.x[sl, nodes][None, :, :]
        best = np.broadcast_to(current[None, :, None],
                               (len(bits), self.n, bits.shape[-1])).copy()
        for i in range(nstage):
            inner = 0.
            for k in range(i, nstage):
                inner = inner + self.time[sl][k, nodes]
                v = left[i][:, nodes] + inner + right[k][:, nodes]
                if i == 0 and k == 2:
                    # First and last local, middle possibly remote.
                    bridge = (tx[1][nodes] + c[1] + tx[2].T[nodes]).min(axis=1)
                    alt = (v - self.time[sl][1, nodes] + bridge)
                    np.minimum(best, alt, out=best, where=(bits[:, 0] & bits[:, 2])[:, None])
                np.minimum(best, v, out=best, where=bits[:, i:k+1].all(1)[:, None])
        gain = np.einsum("z,gzj->gj", self.d[:, b], current[None, :, None]-best)
        self.benefit[gi, nodes] = gain

    def refresh(self, nodes, businesses):
        if self.path:
            for b in businesses:
                self.paths(b, nodes)

    def evaluate(self, nodes):
        # A replica gets a fraction of stage traffic proportional to its
        # effective capacity. Reprice every host affected by a new copy.
        x = self.x
        inc = (self.mu*x).sum(1)
        old = self.rate / inc
        new = self.rate[:, None] / (inc[:, None] + self.mu[:, nodes])
        added = (~x[:, nodes])
        M = self.g
        dr, ds = M @ (added*self.r[:, None]), M @ (added*self.s[:, None])
        R, S = self.room()
        allowed = (dr > 0) & (dr <= R[nodes]) & (ds <= S[nodes])
        delta = (old[:, None] - new) * added
        drop = (M[:, None, :] * delta.T) @ x.astype(float)
        ix = np.arange(self.n)[nodes]
        drop[:, np.arange(len(ix)), ix] -= M @ (new*added)
        # A low aggregate CPU variance can conceal a stage with no spare
        # service capacity. Price its business's dispersion separately.
        by_b = np.add.reduceat(old[:, None] * x, self.w["offset"][:-1], axis=0)
        load = by_b[self.which, None, :]
        def cost(r):
            return np.einsum("...j,j->...", r*r*(1+r), self.cpu/self.p)
        savings = cost(load) - cost(load-drop)
        if self.mode not in ("speed", "split"):
            shared = old @ x + self.w.get("backlog", 0.) / (14400*self.cpu)
            # Whole-chain opening moves an entire business at a time, so
            # compare to shared pressure on a per-business basis. Split
            # openings leave partial replicas on existing shared hosts.
            divisor = len(self.parts) if self.chain else 1
            savings += (cost(shared) - cost(shared-drop)) / divisor
        if self.path:
            savings += self.benefit[:, nodes]
        else:
            avg = (self.time*self.mu*x).sum(1) / inc
            savings += M @ ((avg[:, None]-self.time[:, nodes])*new*self.mu[:, nodes]*added)
        size = np.maximum(dr / self.R[nodes], ds / self.S[nodes])
        return np.where(allowed, savings / np.maximum(size, 1e-14), -np.inf), savings

    def fill(self):
        self.refresh(slice(None), range(len(self.parts)))
        while True:
            score, _ = self.evaluate(slice(None))
            g, j = np.unravel_index(score.argmax(), score.shape)
            if not np.isfinite(score[g, j]):
                break
            self.x[:, j] |= self.groups[g]
            self.refresh(slice(None), [self.which[g]])

    def exchange(self):
        # Simultaneously compare all removable business packs on a host
        # against every alternative subset. Keep one copy of each stage.
        for j in range(self.n):
            original = self.x[:, j].copy()
            essential = original & (self.x.sum(1) == 1)
            self.x[:, j] = essential
            nodes = slice(j, j+1)
            self.refresh(nodes, range(len(self.parts)))
            score, _ = self.evaluate(nodes)
            # Exact proxy for combinations on a single host. Per-business
            # isolated path improvements add, CPU congestion is recomputed.
            X = self.x
            old = self.rate / (self.mu*X).sum(1)
            new = self.rate / ((self.mu*X).sum(1)+self.mu[:, j])
            rho = old @ X + self.w.get("backlog", 0.)/(14400*self.cpu)
            own = np.add.reduceat(old[:, None]*X,self.w["offset"][:-1],axis=0)
            change = X * (new-old)[:, None]
            change[:, j] = new
            gain = np.zeros((len(self.parts), 8))
            for b, gi in enumerate(self.indices):
                gain[b, 1:gi.stop-gi.start+1] = self.benefit[gi, j]
            def value(y):
                d = y & ~essential
                r = rho + d @ change
                path = 0.
                for b, part in enumerate(self.parts):
                    mask = y[part]
                    idx = int(mask[0])+2*int(mask[1])+(4*int(mask[2]) if len(mask)==3 else 0)
                    path += gain[b, idx]
                own_new = own + np.add.reduceat(d[:,None]*change,self.w["offset"][:-1],axis=0)
                cost = r*r*(1+r)+(own_new*own_new*(1+own_new)).sum(0)
                return path - cost @ self.cpu/self.p
            total = value(original)
            best, keep = total, original
            # Evaluate full replacement and removal of one group at a time.
            for b in [-1, *np.unique(self.b[original & ~essential])]:
                y = original.copy() if b != -1 else essential.copy()
                if b != -1:
                    y[self.parts[b]] = essential[self.parts[b]]
                transient = value(y)
                for g in np.argsort(-score[:, 0]):
                    if not np.isfinite(score[g, 0]):
                        break
                    vy = y | self.groups[g]
                    if np.array_equal(vy,y) or self.r @ vy > self.R[j] or self.s @ vy > self.S[j]:
                        continue
                    post = value(vy)
                    if post > transient:
                        y = vy
                        transient = post
                val = transient
                if val > best + 1e-10:
                    best, keep = val, y
            self.x[:, j] = keep


def choose(name, w, prev=None):
    """One D decision. Static baselines hold, dynamic reconsiders every 4h."""
    if name not in POLICIES:
        raise ValueError(name)
    if prev is not None:
        verify(w, prev)
        if name != "dynamic":
            return prev.astype(np.int32, order="C", copy=True)
    plan = _Planner(name, w)
    if prev is None:
        plan.cover()
        plan.fill()
    else:
        plan.x[:] = prev
    if name in ("joint", "dynamic"):
        plan.exchange()
    result = plan.x.astype(np.int32, order="C")
    verify(w, result)
    return result


def balanced(w,split=False):
    # Full-chain placement, reusing the same initial legal coverage as topo.
    # Approximate a host's available shares by the first-frame CPU and
    # request RX pressure resident there. This is a score, never a constraint.
    plan=_Planner('topo',w)
    plan.cover()
    rate=plan.d.sum(0)
    lo=w['offset'][:-1]
    n=plan.n
    jobs=np.add.reduceat(plan.work,lo,axis=0)
    tx=w['inputs']
    t=np.add.reduceat(plan.time,lo,axis=0)
    inv=plan.wire
    weight=np.divide(plan.d.T,rate[:,None],out=np.zeros_like(plan.d.T,dtype=float),
                     where=rate[:,None]>0)
    tx_time=(weight@inv)*tx[:,None]
    burden=np.maximum(jobs/plan.cpu,tx[:,None]/w['bw'][n:2*n])
    speed=1./burden
    whole=np.minimum.reduceat(plan.x,lo,axis=0)
    # Split coverage can be unavoidable. A partially resident chain
    # requires only its missing stages to open a whole copy here.
    rm=np.add.reduceat(plan.r[:,None]*(~plan.x),lo,axis=0)
    sm=np.add.reduceat(plan.s[:,None]*(~plan.x),lo,axis=0)
    while True:
        r,s=plan.room()
        feasible=(~whole)&(rm<=r)&(sm<=s)
        if not feasible.any():break
        # Load under capacity-proportional whole-chain assignment.
        den=np.maximum((whole*speed).sum(1),1.e-12)
        rho=rate/den
        b=int(np.argmax(np.where(feasible.any(1),rho,-np.inf)))
        load=(rho[:,None]*whole).sum(0)-rho[b]*whole[b]
        # Minimise completion proxy for this chain. Congested hosts and
        # contended result ports have lower effective service capacity.
        eta=(t[b]+tx_time[b])*(1+load)**2
        objective=speed[b]/eta
        j=int(np.argmax(np.where(feasible[b],objective,-np.inf)))
        plan.x[plan.parts[b],j]=True
        whole[b,j]=True
    if split:
        # The identical chain coverage and all residual opportunities.
        # Individual and multi-stage additions are scored on the full network.
        partial=_Planner('joint',w)
        partial.x[:]=plan.x
        partial.fill()
        plan=partial
    x=plan.x.astype(np.int32)
    verify(w,x)
    return x
