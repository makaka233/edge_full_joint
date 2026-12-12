"""City F offline controls. Only reference-day counts enter the layout search."""
from hashlib import sha256

import numpy as np

from .city_value import encode
from .environment_b_build import routes
from .environment_b_design import legal, resources
from .environment_b_pair import require, H
from .prototype_demand import PrototypeDemand


def counts(city,day,key):
    gen=PrototypeDemand(city,key)
    result=[]
    hashes=[]
    for i in range(12):
        b=gen.requests(day*12+i)
        # Use the same canonical structure as City D's pre-existing tape.
        hashes.append(sha256(b).hexdigest())
        index=10*b["ap"].astype(int)+b["service"]
        result.append(np.bincount(index,minlength=320).reshape(32,10))
    return np.stack(result),hashes


def seed_full(hw, amount):
    """Fill a shared initial layout with feasible complete copies, then unlock all moves."""
    sizes,space=resources(hw)
    space=space.astype(float,copy=True)
    chains=hw["services"]
    size=np.array([sizes[c].sum(0) for c in chains])
    cpu=np.asarray(hw["cpu_CU_s"])
    load=amount.sum(0)*np.array([sum(hw["work_CU"][k] for k in c) for c in chains])
    choice=np.zeros((len(chains),32),bool)
    while True:
        valid=(size[:,None,:]<=space).all(2)&~choice
        if not valid.any():
            break
        priority=load/np.maximum(choice@cpu,1)
        if (~choice.any(1) & valid.any(1)).any():
            priority[choice.any(1)]=-1.
        i=int(np.argmax(np.where(valid.any(1),priority,-1)))
        n=int(np.argmax(np.where(valid[i],cpu/(1+choice.sum(0)),-1)))
        choice[i,n]=True
        space[n]-=size[i]
    x=np.repeat(choice,list(map(len,chains)),axis=0)
    require(legal(x,hw),"Infeasible common starting layout")
    return x


class Planner:
    def __init__(self,hw,options):
        self.hw=hw
        self.options=options
        self.chains=hw["services"]
        self.size,self.cap=resources(hw)
        self.prices=(self.size[:,None,:]/self.cap).sum(2)*(2/32)
        self.cpu=np.array(hw["work_by_host_CU"])/np.asarray(hw["cpu_CU_s"])
        self.wire=np.array(hw["input_Mbit"])[:,None,None]*routes(hw)[2]
        self.up=np.array([hw["input_Mbit"][c[0]]/hw["ap_Mbps"] for c in self.chains])

    def score(self,x,amount,horizon,old):
        """Consistent proxy for both placement sets. No physical rollout selection."""
        n=len(x)
        require(np.all(x.any(2)) and np.all(x.transpose(0,2,1)@self.size<=self.cap),
                "Invalid search candidate")
        rounds=self.options["flow_increments"]
        rate=amount/(horizon*H)
        require(rate.sum()>0,"Empty reference")
        batch=np.arange(n)[:,None]
        origin=np.broadcast_to(np.arange(32),(n,32))
        busy=np.zeros((n,32))
        network=np.full(n,rate.sum(0)@self.up)
        for _ in range(rounds):
            # Add equal flow slices on the shortest service path at current
            # marginal CPU cost. All services see the same load in a slice.
            marginal=1+2*busy+3*busy**2
            for s,chain in enumerate(self.chains):
                tail=0.
                paths=[]
                for k in reversed(chain):
                    end=np.where(x[:,k],self.cpu[k]*marginal+tail,np.inf)
                    cost=self.wire[k]+end[:,None,:]
                    dest=cost.argmin(axis=2)
                    tail=cost[batch,np.arange(32),dest]
                    paths.append(dest)
                loc=origin
                for k,dest in zip(chain,reversed(paths)):
                    nxt=dest[batch,loc]
                    flow=rate[:,s]/rounds
                    network+=(self.wire[k][loc,nxt]*flow).sum(1)
                    np.add.at(busy,(batch,nxt),self.cpu[k,nxt]*flow)
                    loc=nxt
        service=(network+(busy+busy**2+busy**3).sum(1))/rate.sum()
        holding=.08*(x*self.prices).sum((1,2))
        switches=np.zeros(n)
        if old is not None:
            delta=(x&~old)+.25*(old&~x)
            switches=.04*(delta*self.prices).sum((1,2))
        return 10*service+holding+switches/horizon

    def neighbors(self,x,split,rng):
        """Enumerate legal local edits. A move can release and occupy space atomically."""
        groups=[[k] for k in range(28)] if split else self.chains
        here=np.array([x[c].all(0) for c in groups])
        absent=np.array([~x[c].any(0) for c in groups])
        sizes=np.array([self.size[c].sum(0) for c in groups])
        free=self.cap-x.T@self.size
        fit=absent & (sizes[:,None,:]<=free).all(2)
        edits=[]
        for a,c in enumerate(groups):
            src,targets=map(np.flatnonzero,(here[a],fit[a]))
            if all(x[k].sum()>1 for k in c):
                edits.extend([(c,u)] for u in src)
            edits.extend([(c,v)] for v in targets)
            edits.extend([(c,u),(c,v)] for u in src for v in targets)
        rows,nodes=np.nonzero(here)
        i,j=np.triu_indices(len(rows),1)
        a,b,u,v=rows[i],rows[j],nodes[i],nodes[j]
        ok=(absent[a,v]&absent[b,u]&(free[u]+sizes[a]>=sizes[b]).all(1)&
            (free[v]+sizes[b]>=sizes[a]).all(1))
        for z in np.flatnonzero(ok):
            ca,cb=groups[a[z]],groups[b[z]]
            edits.append([(ca,u[z]),(ca,v[z]),(cb,u[z]),(cb,v[z])])
        for index in rng.permutation(len(edits)):
            y=x.copy()
            for c,node in edits[index]:
                y[c,node]=~y[c,node]
            yield y

    def search(self,start,amount,horizon,old,rng,arm,anchor=None):
        """Identical evaluation count, including the unchanged solution."""
        rounds=self.options["static_rounds" if old is None else "adjustment_rounds"]
        budget=self.options["candidates_per_round"]
        incumbent=start.copy()
        history=[]
        for i in range(rounds):
            candidates=[incumbent]
            if anchor is not None and not np.array_equal(incumbent,anchor):
                candidates.append(anchor)
            whole=self.neighbors(incumbent,False,rng)
            single=self.neighbors(incumbent,True,rng) if arm in ("B","D") else None
            seen={m.tobytes() for m in candidates}
            while len(candidates)<budget:
                stream=single if single is not None and len(candidates)%2 else whole
                y=next(stream,None)
                if y is None and single is not None:
                    y=next(whole if stream is single else single,None)
                require(y is not None,"Insufficient distinct local actions")
                if y.tobytes() not in seen:
                    seen.add(y.tobytes())
                    candidates.append(y)
            xs=np.stack(candidates)
            scores=self.score(xs,amount,horizon,old)
            require(np.isfinite(scores).all(),"Proxy score")
            best=int(scores.argmin())
            incumbent=xs[best]
            history.append(dict(iteration=i+1,scored=len(xs),base=float(scores[0]),
                                best=float(scores[best]),matrix=encode(incumbent),
                                input_sha256=sha256(xs).hexdigest(),scores_sha256=sha256(scores).hexdigest()))
        return incumbent,history

    def plans(self,reference,hardware,key):
        first=seed_full(self.hw,reference.sum(0))
        result={}
        history=[]
        for step,arms in ((0,"AB"),(4,"CD"),(8,"CD")):
            horizon=12 if step==0 else 4
            amount=reference[step:step+horizon].sum(0)
            for pos,name in enumerate(arms):
                seed=[self.options["key"],hardware,key,step]
                rng=np.random.Generator(np.random.PCG64(seed))
                old=None if step==0 else result[name][step-1]
                anchor=result[arms[0]][step] if pos else None
                x,steps=self.search(first if old is None else old,amount,horizon,old,rng,name,anchor)
                if not step:
                    result[name]=np.repeat(x[None],12,axis=0)
                    result["CD"[pos]]=result[name].copy()
                else:
                    result[name][step:]=x
                history.append(dict(arm=name,from_gs=step+1,seed=seed,reference_periods=horizon,
                                    initial=encode(first if old is None else old),rounds=steps))
        return result,history
