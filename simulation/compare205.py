"""Causal physical diagnostics. No training, future labels or action repairs."""
import numpy as np
from simulation.control203 import verify
from simulation.physical205 import Engine
from simulation.world203 import _stream

ARMS=('whole','balance','alternate','cut','cutbalance','portfolio','joint')
def observe(world, index, prev=None, counts=None, refs=None):
    obs={k:world[k] for k in ('r','s','ram','ssd','work','data','offset','inputs','biz',
                              'routes','prop','nominal_bw','region')}
    obs['cpu']=world['cpu'][index]
    obs['bw']=world['bw'][index]
    obs['rates']=world['demand'][index//3]
    obs['sizes']=world['scale'][index//3]
    obs['pinned']=np.zeros_like(world['work'],bool) if refs is None else refs>0
    obs['prev']=prev
    rate=obs['rates']*obs['sizes']
    long=np.zeros_like(rate)
    long[:len(world['base'])]=world['base']
    if counts is not None:long=.5*long+.5*counts
    obs['forecast']=.55*long+.45*rate
    return obs

def bundles(o,kind,rng):
    off=o['offset']
    pieces=[]
    for l,u in zip(off,off[1:]):
        k=l+1+int(np.argmin(o['data'][l:u-1]))
        if kind=='whole':cuts=[]
        elif kind in ('cut','cutbalance'):cuts=[k]
        elif kind=='mixed':cuts=[j for j in range(l+1,u) if rng.random()<.38]
        else:cuts=list(range(l+1,u))
        pieces.extend(np.arange(a,b) for a,b in zip([l]+cuts,cuts+[u]))
    return pieces

def layout(o,kind,seed,weight=.0,*,protect=False):
    gen=np.random.default_rng(seed)
    pieces=bundles(o,kind,gen)
    n=len(o['ram'])
    starts=np.array([p[0] for p in pieces])
    biz=o['biz'][starts]
    rate=o['forecast'].sum(0)[biz]
    # Count the union with actual old references. No hidden cap on replicas.
    pin=o['pinned']
    M=o['ram']-o['r']@pin
    S=o['ssd']-o['s']@pin
    rm=np.add.reduceat(o['r'][:,None]*(~pin),starts,0)
    ss=np.add.reduceat(o['s'][:,None]*(~pin),starts,0)
    available=.5*o['cpu']+.5*.775
    tau=np.add.reduceat(o['work'],starts,0)/available
    load=rate*np.median(tau,axis=1)
    start_room=(rm<=M)&(ss<=S)
    if not start_room.any(1).all():return None
    y=np.zeros_like(tau,bool)
    total=np.zeros(n)
    ids=np.arange(len(pieces))
    step=np.zeros(len(pieces))
    order=gen.permutation(n)
    rank=order[None,:]
    # Cost to reach locations from demand origins via real directed paths.
    if weight:
        inv=np.max(o['routes']/(.5*o['bw']+.5*.775*o['nominal_bw']),axis=2)
        origin=o['forecast'].T[biz]/np.maximum(1.e-12,rate[:,None])
        link=(origin@inv)*o['inputs'][biz,None]+origin@o['prop']
    else:link=np.zeros_like(tau)
    # Shared workload estimate, updated after every placement. A block is
    # merely a policy choice. Unrestricted S can separate its stages.
    cap=np.zeros(len(pieces))
    for turn in range(y.size):
        ok=(rm<=M+1.e-10)&(ss<=S+1.e-10)&~y
        live=ok.any(1)
        if not live.any():break
        count=y.sum(1)
        if np.any(count==0):
            if np.any((count==0)&~live):return None
            score=(rm.mean(1)/o['ram'].mean()+ss.mean(1)/o['ssd'].mean()+.001)/ok.sum(1).clip(1)
            k=np.argmax(np.where(count==0,score,-1.))
        elif kind in ('alternate','cut'):
            k=np.argmin(np.where(live,count+ids/(1+len(ids)),np.inf))
        else:
            k=np.argmax(np.where(live,rate/np.maximum(cap,1.e-12),-1.))
        proposal=rate[k]/(cap[k]+1/tau[k])
        if kind=='alternate':
            cost=(rank[0]-k-count[k])%n
        elif kind=='cut':
            cost=total+proposal
        else:
            cost=total+proposal+.22*tau[k]/tau[k].mean()+weight*link[k]
            # Prefer adjacent replicas only for the path-aware variants.
            if weight:
                for t in (k-1,k+1):
                    if 0<=t<len(pieces) and biz[k]==biz[t] and y[t].any():
                        z=starts[max(t,k)]-1
                        routes=inv[:,y[t]] if t>k else inv[y[t],:].T
                        cost+=weight*o['data'][z]*routes.min(1)
        if protect:
            # Extra simultaneous RAM/SSD opportunity cost. Do not consume
            # the remaining sites of another business without accounting
            # for the demand those sites could carry. Same arm-independent rule.
            excludes=ok&((rm+rm[k]>M+1.e-10)|(ss+ss[k]>S+1.e-10))
            excludes[k]=False
            potential=cap+(ok/tau).sum(1)
            loss=np.divide(rate,potential,out=np.zeros_like(rate),where=potential>0)
            cost=cost+loss@excludes
        j=np.argmin(np.where(ok[k],cost,np.inf))
        if cap[k]>0:total[y[k]]-=rate[k]/cap[k]
        M[j]-=rm[k,j]
        S[j]-=ss[k,j]
        cap[k]+=1/tau[k,j]
        y[k,j]=1
        total[y[k]]+=rate[k]/cap[k]
    x=np.repeat(y,[len(p) for p in pieces],axis=0)
    verify(o,x|pin)
    return x

def exchange(o,x,rng):
    # Simultaneous stage relocations. Reject infeasible proposals in the
    # diagnostic search, never repair an action sent to the engine.
    for _ in range(24):
        y=x.copy()
        a,b=rng.choice(len(o['ram']),size=2,replace=False)
        for j,k in ((a,b),(b,a)):
            pool=np.flatnonzero(y[:,j]&~y[:,k])
            if pool.size:
                i=rng.choice(pool,min(rng.integers(1,4),len(pool)),replace=False)
                y[i,j]=0
                y[i,k]=1
        u=y|o['pinned']
        if (not np.array_equal(x,y) and (o['r']@u<=o['ram']).all()
                and (o['s']@u<=o['ssd']).all()):
            return y
    return x.copy()

def plan(o,mode,key):
    if mode not in ARMS:raise ValueError(mode)
    if mode not in ('portfolio','joint'):
        act=layout(o,mode,key)
        if act is None:
            if o['prev'] is None:raise ValueError('no initial cover in heuristic')
            return o['prev'],['hold']
        return act,[]
    rng=_stream(key,20510)
    # Short common probes all start empty. No future tape or realized backlog
    # enters them. Probes rank proposals only, never count in reported outcomes.
    model=dict(o,cpu=np.tile(o['cpu'],(3,1)),bw=np.tile(o['bw'],(3,1)),
               demand=o['rates'][None],scale=o['sizes'][None])
    log=[]
    best=np.inf
    action=o['prev']
    common=['whole','balance','alternate','cut','cutbalance','mixed']
    for j in range(16):
        if j<len(common):k=common[j]
        elif mode=='joint' and j%2==1:k='exchange'
        else:k='mixed'
        if j==6 and action is not None and o['prev'] is not None:
            y=o['prev']
            k='hold'
        elif k=='exchange':
            y=exchange(o,action,rng)
        else:
            y=layout(o,k,key+j,0 if j<5 else [2.,8.,24.][j%3])
        if y is None:
            if action is None:continue
            y=action.copy()
        e=Engine(model,key+98765)
        try:
            rec=e.run(y,6,True)
            value=rec['meta'][0]/rec['stats'][:,0].sum()
        finally:e.close()
        log.append([k,float(value)])
        if value<best:best,action=value,y
    if action is None:raise ValueError('no proposed cover')
    return action,log
