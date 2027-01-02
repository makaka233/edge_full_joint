"""Capacity witness, direct policies and autonomous joint placement search."""
import numpy as np
from simulation.env228 import check


def witness(w):
    """Reference packing for controls only. No restriction on the D callback."""
    from scipy.optimize import milp,Bounds,LinearConstraint
    from scipy.sparse import csr_matrix,eye,vstack,hstack
    size=np.add.reduceat(w.size,w.off[:-1])
    load=w.work*w.calls
    supply=.9*w.rated
    a,b=np.where((size[:,None,:]<=w.capacity).all(2))
    k=len(a)
    demand=csr_matrix((np.ones(k),(a,np.arange(k))),shape=(w.s,k))
    host=csr_matrix((np.ones(k),(b,np.arange(k))),shape=(w.n,k))
    limit=np.minimum(load[a],supply[b])
    # Fast feasible primal solution via per-site water filling. Smallest residual
    # goes first on wide hosts, preventing needless fragmentation.
    for margin in (.96,.985,.999999):
        target=load.sum()/supply.sum()
        if target>=margin:continue
        for style in range(6):
            left=w.capacity.copy()
            remain=load.copy()
            f=np.zeros((w.s,w.n))
            order=np.argsort((w.capacity[:,0]/2**30+w.capacity[:,1]/1e10)*
                             (supply/125)**([0.,1.,-1.][style%3]))
            for p,j in enumerate(order):
                room=min(margin,remain.sum()/supply[order[p:]].sum()+
                         (.05 if style>=3 else .005))*supply[j]
                while room>1e-8:
                    fit=(size<=left[j]).all(1)&(remain>1.e-8)
                    if not fit.any():break
                    weight=remain if style%3!=1 else remain*(1+size[:,0]/1e10)
                    i=np.argmax(np.where(fit,weight,-1))
                    take=min(remain[i],room)
                    f[i,j]+=take
                    remain[i]-=take;room-=take;left[j]-=size[i]
            if remain.sum()<1e-7:
                x=(f[w.stage]>0).astype(np.int8)
                check(w,x,True)
                return x,f/load[:,None]
    # Exact feasibility fallback for difficult multi-resource packings.
    C=vstack([host.multiply((size[a,h]/w.capacity[b,h])[None,:]) for h in range(2)])
    A=vstack([hstack([demand,csr_matrix((w.s,k))]),
              hstack([host,csr_matrix((w.n,k))]),
              hstack([csr_matrix(C.shape),C]),
              hstack([eye(k),-eye(k).multiply(limit)])])
    for margin in (.965,.999999):
        u=np.r_[load,supply*margin,np.ones(2*w.n),np.zeros(k)]
        sol=milp(np.zeros(2*k),integrality=np.repeat([0,1],k),
                 bounds=Bounds(0,np.r_[limit,np.ones(k)]),
                 constraints=LinearConstraint(A,np.r_[load,np.full(len(u)-w.s,-np.inf)],u),
                 options=dict(time_limit=10.))
        if sol.x is not None:
            f=np.zeros((w.s,w.n))
            f[a,b]=np.where(sol.x[k:]>.5,np.maximum(0,sol.x[:k]),0)
            x=(f[w.stage]>0).astype(np.int8)
            check(w,x,True)
            if not np.allclose(f.sum(1),load) or (f.sum(0)>=supply).any():raise ArithmeticError('flow')
            return x,f/f.sum(1)[:,None]
    raise ArithmeticError(('whole capacity',w.seed,load.sum()/supply.sum(),sol.message))


def expand(w,x,whole=True,kind='balance',pinned=None,weights=None):
    """Fill genuine residual capacities, reprice marginal benefits at each step."""
    x=x.copy()
    left=check(w,x,whole,pinned)
    occ=(x>0) if pinned is None else ((x>0)|(pinned>0))
    blocks=w.off[:-1] if whole else np.arange(w.k)
    size=np.add.reduceat(w.size,blocks)
    svc=w.stage[blocks]
    act=x[blocks].copy()
    costs=w.size[:,None,:]*(~occ)[:,:,None]
    add=np.add.reduceat(costs,blocks,axis=0)
    dem=w.calls*w.work
    need=dem[svc]*(1 if whole else w.spec[:,0])
    if weights is not None:need=need*weights
    net=(w.ap_calls.sum(2)/w.calls.sum()).T@(1/w.port[w.n:])/w.pop[:,None]
    quality=w.rated/140
    price=(size[:,0]/2**30/16+size[:,1]/1e9/128)
    nn=np.arange(w.n)
    for iteration in range(w.k*w.n):
        valid=(act==0)&(add[:,:,0]<=left[:,0])&(add[:,:,1]<=left[:,1])
        if not valid.any():break
        count=act.sum(1)[:,None]
        supply=act@quality
        load=(act.T@(need/supply))/126
        score=(need/(supply*(supply+1)))[:,None]*quality/(.35+load)
        if kind=='pop':score=w.pop[svc,None]/count/(1+load)
        elif kind=='fast':score=quality[None,:]**3*need[:,None]/count
        elif kind=='spread':score=1/count/(1+act.sum(0))
        elif kind=='stripe':score=1/count/(1+(nn[None,:]-blocks[:,None])%w.n)
        elif kind=='fit':score=need[:,None]*quality**2/count**2/(.5+load)
        elif kind=='network':score=score/(.05+net[svc])
        elif kind=='joint':score=score/np.sqrt(price[:,None]*(.1+net[svc]))
        if not whole and kind in ('cut','cutbalance','network','joint'):
            gain=np.ones_like(score)
            same=svc[1:]==svc[:-1]
            links=w.out_mb[:-1,None]/(w.base[svc[:-1],None]*.000768)*same[:,None]
            gain[1:]+=links*act[:-1]
            gain[:-1]+=links*act[1:]
            score*=gain**(4 if kind=='cut' else 1.4)
        i,j=np.unravel_index(np.argmax(np.where(valid,score,-1)),valid.shape)
        left[j]-=add[i,j];act[i,j]=1
    y=act[w.stage] if whole else act
    check(w,y,whole,pinned)
    return y


def direct(w,name):
    base,flow=witness(w)
    if name=='witness':return base,True,flow
    whole=name.startswith('whole')
    kind=name[5:] if whole else name
    if name.startswith('fill'):
        base=expand(w,base,True,kind[4:])
        kind='balance'
    if kind not in ('pop','fast','spread','stripe','fit','balance','network','joint','cut','cutbalance'):
        raise ValueError(name)
    return expand(w,base,whole,kind),whole,None
