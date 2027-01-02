"""Physical controls only. Every arm shares the event engine and resource constraints."""
import numpy as np
from simulation.compare205 import layout,observe,verify
from simulation.replay205b import move,model
from simulation.physical205 import Engine,summary
from simulation.build206 import LIB

ARMS=('joint','portfolio','rank','cutbalance','balance','whole','alternate','cut')

def speed_only(o):
    med=np.median(o['work'],axis=1,keepdims=True)
    return dict(o,work=med*(o['work']/med).mean(0))

def rebuild(o,x,r,gen,secs):
    """Allocate spare resident space by measured displaced work and shared-path cost."""
    y=x.copy()
    pin=o['pinned']
    tau=o['work']/o['cpu']
    used=r['visits']
    load=r['offered']/o['cpu']/secs
    traffic=r['traffic']/o['bw']/secs
    link=np.max(o['routes']*((1+traffic)/o['bw']),axis=2)+o['prop']
    lam=o['forecast'].sum(0)
    off=o['offset']
    n=len(o['ram'])
    # Only this proposal removes low use copies. The legal domain is never changed.
    for j in gen.permutation(n):
        cand=np.flatnonzero(y[:,j]&~pin[:,j]&(y.sum(1)>1))
        loss=(used[cand,j]+.01)*tau[cand,j]/o['r'][cand]
        idx=cand[np.argsort(loss)[:int(gen.uniform(.2,.7)*len(cand))]]
        y[idx,j]=False
    free=o['ram']-o['r']@(y|pin)
    disk=o['ssd']-o['s']@(y|pin)
    cost=tau*(1+load)
    rate=lam[o['biz']]
    for j in np.argsort((1+load)*gen.uniform(.6,1.4,n)):
        available=np.where(y,cost,np.inf)
        current=available.min(1)
        loss=((load*(tau*used)).sum(1)/secs+rate*current)/(1+y.sum(1))
        score=loss+rate*np.maximum(0,current-cost[:,j])
        proposals=[]
        for b,(l,u) in enumerate(zip(off,off[1:])):
            for first in range(l,u):
                group=[]
                benefit=0.
                for stop in range(first,u):
                    if not y[stop,j]:
                        benefit+=score[stop]
                        group.append(stop)
                    if not group:continue
                    # Position value includes the edges to both neighboring stages.
                    penalty=0.
                    if first>l:penalty+=o['data'][first-1]*link[y[first-1],j].min()
                    if stop+1<u:penalty+=o['data'][stop]*link[j,y[stop+1]].min()
                    gain=benefit-penalty*lam[b]
                    proposals.append((gain/np.sqrt(o['r'][group].sum()),tuple(group)))
        for gain,group in sorted(proposals,reverse=True):
            if gain<0:break
            if any(y[i,j] for i in group):continue
            idx=[i for i in group if not pin[i,j]]
            a,b=o['r'][idx].sum(),o['s'][idx].sum()
            if a<=free[j]+1e-9 and b<=disk[j]+1e-9:
                free[j]-=a
                disk[j]-=b
                y[list(group),j]=True
    verify(o,y|pin)
    return y

def choose(o,method,key):
    if method not in ARMS:raise ValueError(method)
    if method not in ('portfolio','joint','rank'):
        y=layout(o,method,key,protect=method=='whole')
        if y is None:y=o['prev']
        if y is None:raise ValueError('no feasible proposal in '+method)
        return y,[]
    slim=speed_only(o) if method=='rank' else o
    rng=np.random.default_rng(key)
    current=o['prev']
    scores=[]
    best=np.inf
    common=['whole','balance','alternate','cut','cutbalance','mixed']
    obs=model(o)
    for j in range(16):
        tag=common[j] if j<6 else 'mixed'
        if j==6 and o['prev'] is not None:
            tag='hold'
            y=o['prev']
        elif method=='joint' and j>=7 and j%2:
            tag='move' if j in (9,13) else 'rebuild'
            y=(move if tag=='move' else rebuild)(o,current,feedback,rng,6)
        else:
            y=layout(slim,tag,key+j,0 if j<5 else [2.,8.,24.][j%3])
        if y is None:y=current
        if y is None:raise ValueError('missing initial proposal')
        e=Engine(obs,key+98765,LIB)
        try:
            rec=e.run(y,6,True)
            score=summary(rec,6,obs)
            if not score['meta']['numeric_pass']:raise ValueError('probe gap')
        finally:e.close()
        value=score['delay_ms']
        scores.append([tag,value])
        if value<best:current,best,feedback=y,value,rec
    return current,scores
