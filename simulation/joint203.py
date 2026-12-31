"""Non-learning deployment comparator using only the current observation.

Demand is spread over feasible chain paths using a soft minimum. All paths
share host and directed-link load estimates. These estimates rank placements
only. The real S and continuous allocator remain unchanged.
"""
import numpy as np

from simulation.control203 import balanced, choose as reference, verify, _Planner, _pack


class WholeInfeasible(ValueError):
    """No packing of one complete copy of each business exists."""


def _whole(x, offsets):
    return np.array_equal(np.minimum.reduceat(x, offsets[:-1], axis=0),
                          np.maximum.reduceat(x, offsets[:-1], axis=0))


def _whole_start(w):
    """Exact business cover, only if greedy whole-chain starts all failed.

    A legal whole-chain layout implies a packing of one copy per business
    by discarding surplus copies. The reverse implication is immediate.
    """
    x = _pack(w, whole=True)
    if x is None:
        raise WholeInfeasible("No complete-chain cover fits the RAM and SSD budgets")
    plan = _Planner("topo", w)
    plan.x[:] = x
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
                               np.r_[w["inputs"][b], w["data"][sl][:-1]]))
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
            left, right = [net[0]], [np.ones_like(net[0])]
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
                if i+1 < len(a):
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
        model=Shared(w,whole)
    if prev is None:
        starts = [balanced(w), reference("topo", w)]
        if whole or common:
            starts.extend([reference("demand", w), reference("speed", w)])
            complete = [a for a in starts if _whole(a, w["offset"])]
            if not complete:
                try:
                    complete = [_whole_start(w)]
                except WholeInfeasible:
                    if whole:
                        raise
                    # Only when a common whole start provably does not
                    # exist may the unrestricted comparator start split.
                    complete = starts
            starts = complete
        else:
            starts.extend([balanced(w,True), reference("joint",w)])
    else:
        verify(w, prev)
        if whole and not _whole(prev, w["offset"]):
            raise ValueError("Previous placement was not a whole-chain layout")
        starts = [prev]
    def assess(x):
        cost, cpu, link = model.cost(x)
        return cost, cpu, link
    x, state = min(((a, assess(a)) for a in starts), key=lambda pair:pair[1][0])
    pinned=w.get("pinned",np.zeros_like(x))>0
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
            if any((w[k]@np.maximum(y,pinned) > w[c]+1.e-9).any() for k,c in (("r","ram"),("s","ssd"))):continue
            s = assess(y)
            if s[0] < best[0]:
                best, candidate = s, y
        for j,d in options[:6]:
            y = x.copy()
            y[:,j] += d
            if any((w[k]@np.maximum(y,pinned) > w[c]+1.e-9).any() for k,c in (("r","ram"),("s","ssd"))):continue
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



def distribute(w, whole, route_cost=True):
    """Independent group placement. No physical state mutation.

    Assign the next replica of the group with the largest nominal pressure.
    Estimate host work from its share of group capacity. Price transmission
    to deployed neighbours only. No preallocation of chain locations.
    """
    n=len(w['cpu'])
    off=w['offset']
    lo=off[:-1] if whole else np.arange(len(w['work']))
    high=off[1:] if whole else lo+1
    family=np.searchsorted(off[1:],lo,side='right')
    rate=w['demand'].sum(0)[family]
    r,s,work=[np.add.reduceat(w[k],lo,axis=0) for k in ('r','s','work')]
    t=np.add.reduceat(w['work']/np.minimum(w['p'][:,None],w['cpu']),lo,axis=0)
    service=w['cpu']/work
    x=np.zeros_like(work,dtype=bool)
    per=(w['routes']/w['bw']).max(-1)
    raw=w['inputs'][family,None]*((w['demand'].T@per)[family]/np.maximum(rate[:,None],1e-12))
    while True:
        can=(~x)&(r[:,None]<=w['ram']-r@x)&(s[:,None]<=w['ssd']-s@x)
        if not can.any(): break
        supply=(service*x).sum(1)
        pressure=rate/np.maximum(supply,1.e-12)
        missing=supply==0
        if missing.any():
            if (missing&~can.any(1)).any():
                return _pack(w,whole)
            i=min(np.flatnonzero(missing),key=lambda a:(can[a].sum(),-rate[a]*work[a].mean()))
        else:
            i=int(np.argmax(np.where(can.any(1),pressure,-np.inf)))
        other=pressure@x-pressure[i]*x[i]
        rho=other+rate[i]/(supply[i]+service[i])
        cost=t[i]+work[i]/w['cpu']*(rho+rho*rho)
        if route_cost:
            if lo[i]==off[family[i]]:
                cost+=raw[i]
            elif x[i-1].any():
                cost+=w['data'][lo[i]-1]*per[x[i-1]].min(0)
            if high[i]!=off[family[i]+1] and x[i+1].any():
                cost+=w['data'][lo[i]]*per[:,x[i+1]].min(1)
        x[i,np.where(can[i],cost,np.inf).argmin()]=True
    out=np.repeat(x,high-lo,axis=0).astype(np.int32)
    verify(w,out)
    return out


def independent(w,whole):
    model=Shared(w,whole)
    options=[distribute(w,whole,net) for net in (True,False)]
    if whole:
        options.extend((balanced(w),reference('topo',w)))
    else:
        options.extend((balanced(w,True),reference('joint',w)))
    options=[a for a in options if a is not None and (not whole or _whole(a,w['offset']))]
    if not options: raise WholeInfeasible()
    start=min(options,key=lambda a:model.cost(a)[0])
    return choose(w,start,whole,True)


class Shared(_Network):
    def cut_floor(self,x):
        # Host sets equal to actual stage supports, no fixed neighbourhood.
        # Only work whose every replica is inside a set is indispensable.
        forced=(x@(1-x).T==0).T
        need=np.where(x,self.work,np.inf).min(1)
        cpu=np.add.reduceat(forced*need,self.lo,axis=1)
        demand=cpu@self.rate
        unmet=np.maximum(demand-x@self.w['cpu'],0.)
        cpu_floor=unmet/(1.725*cpu.max(1))
        return 150.*cpu_floor.max()

    def cost(self,x,steps=8):
        score,load,traffic=super().cost(x,steps)
        return max(score,self.cut_floor(x)),load,traffic

    def marginal(self,load,usage,volumes):
        times,tx=super().rates(load,usage)
        times+=self.share*((load-self.background)*(1.+2.*load))
        # A new MiB influences all the flows whose bottleneck is on this
        # route, even when their endpoints and their business differ.
        # Match rates() operation order exactly, including the inner sum.
        rate=(1.+(usage+usage*usage))/self.speed
        mask=rate[self.links]==tx.ravel()[self.rows]
        rows,links=self.rows[mask],self.links[mask]
        ties=np.bincount(rows,minlength=self.n**2)
        weights=volumes.ravel()[rows]/ties[rows]
        burden=np.bincount(links,weights=weights,minlength=len(usage))
        surcharge=burden*(1.+2.*usage)/self.speed**2
        np.add.at(tx.ravel(),self.rows,surcharge[self.links])
        return times,tx


class RoutedLoad:
    """One forecast per full placement, using only pre-decision information.

    Vectorised forward/backward sums over the actual source -> stage paths.
    Each row is [solo residence rate, CPU shares, directed bandwidth shares].
    Used only in a non-learning physical comparator, never to allocate rates.
    """
    def __init__(self,w):
        from scipy.sparse import csr_matrix
        self.n=len(w['cpu'])
        self.w=w
        self.incidence=csr_matrix(w['routes'].reshape(self.n**2,-1).T,dtype=float)
        self.parts=[]
        self.offset=w['offset']
        serial=(w['routes']/w['bw']).max(2)
        solo=w['work']/np.minimum(w['p'][:,None],w['cpu'])
        cpu=w['work']/w['cpu']
        for b,(l,r) in enumerate(zip(self.offset,self.offset[1:])):
            # Same stage uncertainty scale as the reference flow model.
            tau=.15/np.sqrt(3)*np.linalg.norm(solo[l:r].mean(1))
            weights=np.exp(np.maximum(-75.,(solo[l:r].min(1)[:,None]-solo[l:r])/tau))
            sizes=np.r_[w['inputs'][b],w['data'][l:r-1]]
            wire=sizes[:,None,None]*serial+w['prop']
            self.parts.append((slice(l,r),weights,np.exp(np.maximum(-75.,-wire/tau)),
                               w['demand'][:,b],sizes,solo[l:r],cpu[l:r],wire))

    def contribution(self,b,layouts):
        _,weight,kernel,demand,sizes,solo,cpu,wire=self.parts[b]
        m=len(weight)
        # Matrix columns index layout alternatives. The backward messages
        # condition even the first-hop split on ALL later stage locations.
        z=weight[:,:,None]*layouts.transpose(1,2,0)
        right=[None]*m
        right[-1]=z[-1]
        for j in range(m-2,-1,-1):
            right[j]=z[j]*(kernel[j+1]@right[j+1])
        left=demand[:,None]/(kernel[0]@right[0])
        v=np.zeros((len(layouts),self.n))
        t=np.zeros(len(layouts))
        traffic=np.zeros((len(layouts),self.n,self.n))
        for j in range(m):
            flow=(left.T[:,:,None]*kernel[j])*right[j].T[:,None,:]
            traffic+=sizes[j]*flow
            visits=flow.sum(1)
            v+=visits*cpu[j]
            t+=visits@solo[j]+np.einsum('kij,ij->k',flow,wire[j])
            left=z[j]*(kernel[j].T@left)
        usage=(self.incidence@traffic.reshape(len(traffic),-1).T).T/self.w['bw']
        return np.column_stack((t,v,usage))

    @staticmethod
    def rank(total):
        # Third-order expansion of the excess occupancy u^2/(1-u).
        # Additive across resources as a congestion ranking, not a delay
        # identity. The simulator always charges the end-to-end flow once.
        u=total[...,1:]
        return total[...,0]+np.sum(u*u*(1.+u),axis=-1)

    def state(self,x):
        return np.vstack([self.contribution(b,x[None,part[0]])[0]
                          for b,part in enumerate(self.parts)])

    def score(self,x):
        return self.rank(self.state(x).sum(0))

    def alternatives(self,x,a,b,round_id):
        # All individual insertions/removals, plus paired host exchanges of
        # whole business masks and pairs of individual stage placements.
        ia,ib=self.parts[a][0],self.parts[b][0]
        stages=np.r_[np.arange(ia.start,ia.stop),np.arange(ib.start,ib.stop)]
        split=ia.stop-ia.start
        k=len(stages)
        n=self.n
        orig=x[stages]
        flip=np.tile(orig,(k*n,1,1))
        flip[np.arange(k*n),np.repeat(np.arange(k),n),np.tile(np.arange(n),k)]^=1
        # Rotate host partners systematically, without reference to any seed
        # used by the environment. Each feasible joint move is rescored whole.
        i,j=np.where(orig)
        left,right=np.where((i[:,None]<split)&(i[None,:]>=split)&(j[:,None]!=j[None,:]))
        swap=np.tile(orig,(len(left),1,1))
        rows=np.arange(len(left))
        for origin,dest in ((left,right),(right,left)):
            src,other=j[origin],j[dest]
            stage=i[origin]
            swap[rows,stage,src]=orig[stage,other]
            swap[rows,stage,other]=1
        src,dst=np.triu_indices(n,1)
        # Include moves to empty hosts. Bounded chunk of the complete
        # cyclic list per sweep to keep the non-learning benchmark tractable.
        order=(np.arange(min(len(src),2*n))+round_id*2*n)%len(src)
        src,dst=src[order],dst[order]
        moves=np.tile(orig,(len(src),1,1))
        moves[np.arange(len(src)),:,src]=orig[:,dst].T
        moves[np.arange(len(src)),:,dst]=orig[:,src].T
        # Move an existing stage to another host, or open two neighbouring
        # stages together when their simultaneous opening fits.
        u,d=np.where(orig[i]==0)
        relocate=np.tile(orig,(len(u),1,1))
        relocate[np.arange(len(u)),i[u],j[u]]=0
        relocate[np.arange(len(u)),i[u],d]=1
        pairs=np.setdiff1d(np.arange(k-1),split-1)
        double=np.tile(orig,(len(pairs)*n,1,1))
        for step in (0,1):
            double[np.arange(len(double)),np.repeat(pairs+step,n),np.tile(np.arange(n),len(pairs))]=1
        y=np.concatenate([flip,swap,moves,relocate,double])
        ok=(y.sum(2)>0).all(1)&(y!=orig).any((1,2))
        for key,cap in [('r','ram'),('s','ssd')]:
            remaining=self.w[cap]-self.w[key]@x
            ok&=(np.einsum('i,kij->kj',self.w[key][stages],y-orig)<=remaining+1.e-9).all(1)
        return y[ok],stages,split

    def improve(self,initial,sweeps=4):
        x=np.array(initial,dtype=np.int32,copy=True)
        state=self.state(x)
        start=self.rank(state.sum(0))
        for rnd in range(sweeps):
            changed=False
            order=np.argsort(-np.linalg.norm(state[:,1:],axis=1))
            remaining=set(map(int,order))
            for idx in order:
                a=int(idx)
                if a not in remaining:continue
                remaining.remove(a)
                # Pair by shared compute and path pressure; rotate to avoid
                # examining only the most heavily competing two businesses.
                candidates=sorted(remaining or (set(range(len(state)))-{a}))
                common=state[candidates,1:]@state[a,1:]
                b=candidates[np.argsort(-common)[rnd%len(candidates)]]
                remaining.discard(b)
                y,stages,split=self.alternatives(x,a,b,rnd)
                other=state.sum(0)-state[a]-state[b]
                best=self.rank(state.sum(0))
                move=None
                for first in range(0,len(y),48):
                    batch=y[first:first+48]
                    sa=self.contribution(a,batch[:,:split])
                    sb=self.contribution(b,batch[:,split:])
                    cost=self.rank(other+sa+sb)
                    q=int(np.argmin(cost))
                    if cost[q]<best-1.e-9:
                        best=cost[q]
                        move=(batch[q],sa[q],sb[q])
                if move is not None:
                    x[stages],state[a],state[b]=move
                    changed=True
            if not changed:break
        verify(self.w,x)
        if not np.isfinite(start) or not self.score(x)<=start+1e-6:
            raise ArithmeticError('invalid joint cost recomputation')
        return x
