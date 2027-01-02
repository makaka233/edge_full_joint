"""Capacity witness, direct policies and autonomous joint placement search."""
import numpy as np
from simulation.env228 import check


def witness(w):
    f=np.zeros((w.s,w.n))
    for ref,idx,m,b,bound in w.bands:
        demand={int(i):w.calls[i]*w.work[i] for i in np.flatnonzero(w.ref==ref)}
        if sum(demand.values())>bound+1.e-8:raise ArithmeticError('offered load')
        order=np.r_[idx[m:],idx[:m]]
        for pos,j in enumerate(order):
            if not demand:break
            big=max(demand,key=demand.get)
            if demand[big]<=103:
                if len(demand)>len(order)-pos:raise ArithmeticError('not enough sites')
                for i,t in zip(demand,order[pos:]):f[i,t]=demand[i]
                demand.clear();break
            double=j in idx[:b]
            cap=min(125,.90*w.rated[j]-1) if double and b<m-1 else 103.
            little=min(demand,key=demand.get)
            if double and little!=big and demand[little]<=cap:
                f[little,j]=demand.pop(little)
                cap-=f[little,j]
            f[big,j]=min(cap,demand[big])
            demand[big]-=f[big,j]
            if demand[big]<1.e-9:del demand[big]
        if demand:raise ArithmeticError('residual work')
    assert np.allclose(f.sum(1),w.work*w.calls) and (f.sum(0)<.9*w.rated).all()
    mat=(f[w.stage]>0).astype(np.int8)
    check(w,mat,True)
    return mat,f/f.sum(1)[:,None]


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
