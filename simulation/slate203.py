"""P22 physical comparison. Build a slate of service paths jointly.

The slate is a proposal, never a route imposed on S or a change to the world.
No future frames, evaluation outcomes, or persistent state enter this module.
"""
import numpy as np
from simulation.paths203 import best_path
from simulation.control203 import verify


def exchange(w,x,rng,rec,seconds,src,idx,idle,entry,mode):
    """Reprice shared resources after each path is proposed. Reserve no
    runtime capacity. The only hard tests are binary coverage and RAM/SSD.
    """
    cpu=w['cpu'][0]
    bw=w['bw'][0]
    off=w['offset']
    n=len(cpu)
    req=np.stack([w['r'],w['s']])
    cap=np.stack([w['ram'],w['ssd']])
    solo=w['work']/w['p'][:,None]
    v=rec['visits']
    frac=v/np.maximum(1,v.sum(1,keepdims=True))
    st=rec['stats']
    # Total physical excess over a business's unconstrained compute + upload
    # floor includes both intrinsic transfers and extra time due to sharing.
    priority=np.maximum(0.,st[:,2]-st[:,23])
    demand=w['demand'][0].sum(0)
    mass=priority+demand*seconds*np.add.reduceat(solo.min(1),off[:-1])*.02
    order=np.argsort(-rng.gumbel(size=len(mass))-np.log(mass+1.e-16))
    group=order[:(1,2,4,len(order))[mode]]
    y=x.copy()
    price_mix=2.**rng.uniform(-2.,.7)
    # Residual pressure of all current participants. Discount it when the
    # slate is large. Keep actual rates and all caps unchanged.
    discount=1./(1.+len(group)/len(order))
    host=discount*rec['offered']/cpu/seconds
    link=discount*rec['traffic']/bw/seconds
    keep=np.zeros_like(y,dtype=bool)
    for b in group:
        l,h=off[b:b+2]
        # Occupied positions on a new route count only once. Free a package
        # of surplus positions atomically; no removal of the last other copy.
        value=(frac+rng.uniform(.0001,.018,v.shape))*(demand[np.repeat(
            np.arange(len(demand)),np.diff(off))][:,None]+.01)*solo
        removable=y.astype(bool)&~keep
        anchor=np.where(y,value,-1.).argmax(1)
        removable[np.arange(len(y)),anchor]=False
        removable[l:h]=False
        room=cap-req@y
        free=room+req@removable
        # Forecast one additional route over all placements. Pay serialization
        # once. Charge bottleneck pressure once instead of once per hop.
        peak=np.zeros(n*n)
        np.maximum.at(peak,src,(2*link[idx]+3*link[idx]**2)/bw[idx])
        wire=idle+price_mix*peak.reshape(n,n)
        edges=[w['prop']+wire*w['data'][i] for i in range(l,h-1)]
        score=solo[l:h]*(1.+price_mix*(host**2+host**4))
        score*=rng.lognormal(0.,.035,score.shape)
        score[0]+=entry[b]@(w['prop']+w['inputs'][b]*wire)
        extra=(1-y[l:h])[:,None,:]*req[:,l:h].T[:,:,None]
        score[~(extra<=free+1.e-10).all(1)]=np.inf
        # Try opening a dependency boundary. This restriction
        # creates a distinct proposal only and never restricts the dispatcher.
        pivot=int(rng.integers(h-l-1))
        targets=(pivot,pivot+1) if rng.random()<.5 else (pivot+int(rng.integers(2)),)
        for k in targets:
            score[k,y[l+k]>0]=np.inf
        path=best_path(score,edges,lambda *ks:(sum(extra[k] for k in ks)<=free+1.e-10).all(0))
        if path is None:continue
        for j in set(path):
            need=sum(extra[k,:,j] for k,t in enumerate(path) if t==j)-room[:,j]
            while np.any(need>1.e-10):
                benefit=(np.minimum(req,np.maximum(need,0.)[:,None])/cap[:,j,None]).sum(0)
                ids=np.flatnonzero(removable[:,j]&(benefit>0.))
                if not len(ids):raise AssertionError('insufficient surplus')
                i=ids[np.argmin(value[ids,j]/benefit[ids])]
                y[i,j]=0
                removable[i,j]=False
                need-=req[:,i]
        y[np.arange(l,h),path]=1
        keep[np.arange(l,h),path]=True
        # Estimate resource pressure induced by the slate before proposing
        # the next business. No resource is committed in the real simulator.
        rate=demand[b]/max(1.,np.mean(1./np.maximum(frac[l:h].max(1),.01)))
        for k,j in enumerate(path):
            host[j]+=rate*w['work'][l+k,j]/cpu[j]
            if k:link+=rate*w['data'][l+k-1]*w['routes'][path[k-1],j]/bw
        if mode in (0,2):
            # A faster but crowded old route can divert S away from a
            # better combination. Compare removal together with insertion.
            old=np.where((y[l:h]>0)&~keep[l:h],frac[l:h]*(host+link[:n]+link[n:2*n]),0.)
            if old.max()>0.:
                i,j=np.unravel_index(old.argmax(),old.shape)
                y[l+i,j]=0
    verify(w,y)
    return y
