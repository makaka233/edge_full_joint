"""Causal supervised ranking and independent optimization controls. No RL."""
import json
from pathlib import Path
import time
import numpy as np
from simulation.env228 import simulate,check
from simulation.world228 import generate
from comparison.placements228 import direct,expand

DIRECT='wholebalance wholejoint wholefit wholenetwork fillbalance fillfit filljoint fillnetwork balance pop fast spread stripe network joint fit cut cutbalance freebalance freejoint freenetwork freefit'.split()


class Features:
    def __init__(self,w):
        self.w=w
        self.f=.90*w.rated
        self.n=w.n
        self.call=w.ap_calls.sum(2)
        self.ing=self.call.T@(1/w.port[w.n:]) / w.calls[:,None]
        self.d=w.demand/w.demand.sum()
        self.prev=w.stage[1:]==w.stage[:-1]
        self.border=w.out_mb[:-1]*w.pop[w.stage[:-1]]*self.prev
        self.group=w.group_calls.sum(2)/w.calls
        self.region=np.eye(w.g)[w.ag].T@self.call/w.calls
        # Incidence of fixed shortest paths, with independent directions.
        from scipy.sparse import csr_matrix
        rows=np.repeat(np.arange(len(w.paths)),list(map(len,w.paths)))
        self.inc=csr_matrix((np.ones(len(rows)),(rows,np.concatenate(w.paths).astype(int))),
                            shape=(len(w.paths),len(w.edges)))
        self.typ=w.ap_calls*w.blocks[w.ag,:,None]*w.dens
        self.traffic=self.typ.sum(0)[w.stage]*w.profile[:,:,0]
        self.M=self.traffic/np.maximum(self.traffic.sum(0),1e-9)
        self.first=w.off[:-1]
        self.last=w.off[1:]-1

    def compute(self,x,whole):
        w,f=self.w,self.f
        power=x*f*w.demand[:,None]/w.stage_cost
        if whole:power=(x[w.off[:-1]]*f*(w.calls*w.work)[:,None]/w.service_cost)[w.stage]
        supply=power.sum(1)
        count=x.sum(1)
        z=power/supply[:,None]
        left=w.capacity-x.T@w.size
        demand=w.demand
        features=[self.d@(1/count), self.d@(1/supply)*120,
                  self.d@(demand/supply), self.d@(120/power.max(1)),
                  self.d@(count*120/supply),
                  *np.mean(left/w.capacity,axis=0),
                  np.mean(left[:,0]<w.size[:,0].min()),
                  w.pop@((self.ing*z[self.first]).sum(1))]
        cut=(z[:-1]*x[1:]).sum(1)
        rev=(z[1:]*x[:-1]).sum(1)
        feats=[self.border@cut,self.border@rev,self.border@(cut*rev),
               self.border@(cut==0),self.border@((x[1:]*x[:-1])@f/120)]
        self.breakpoint=len(features)
        for it in range(6):
            load=(w.stage_cost*z).sum(0)/f
            if it in (0,5):
                features.extend([np.mean(load**2),np.max(load),self.d@((z@load)**2),
                                 np.mean((load-.8).clip(0)**2)])
            if it==5:break
            # Soft assignment for scoring ONLY. S always runs the physical kernel.
            price=power*np.exp(-np.minimum(5*load,25))[None,:]
            if not whole:
                price[self.first]*=np.exp(-self.ing)
                price[:-1]*=1+x[1:]*w.out_mb[:-1,None]/3.
                price[1:]*=1+x[:-1]*w.out_mb[:-1,None]/3.
            z=.6*z+.4*price/price.sum(1)[:,None]
        group=np.add.reduceat(w.stage_cost*z,w.off[:-1],axis=0)/f
        for mass in (self.region,self.group):
            burst=mass@group
            feats.extend([np.sum(burst**2)/w.n,burst.max(),np.mean(np.sum(burst**2,axis=0)*load)])
        mix=self.M.T@z
        feats.extend([np.std(mix,axis=0).sum(),np.sum(mix**2)])
        near=1/w.port[:w.n]
        # Estimated edge work under proportional choices with maximum local coupling.
        src=z[:-1];dst=z[1:]
        common=np.minimum(src,dst)
        moved=(src-common).T@((dst-common)*
                  (w.calls[w.stage[:-1]]*w.out_mb[:-1]*.008/np.maximum(1-common.sum(1),1e-9))[:,None])
        entry=(self.call*w.blocks[w.ag]*768*8e-9)@z[self.first]
        traffic=np.vstack((moved,entry))
        edge=self.inc.T@traffic.ravel()/(w.edges[:,2]*.8742)
        feats.extend([np.sum(moved*near),moved.sum(),np.sum(entry/w.port[w.n:]),edge.max(),
                      np.sum(edge**2),np.sum(edge**3),np.sum(edge)])
        idle=(1-load).clip(.05)
        feats.extend([self.d@((z@load)**3),self.d@(z@(1/idle)),
                      self.d@((x@(idle*f))**(-1))*100,
                      self.d@(1/(1+np.sum(power*(load<.75),axis=1)/120))])
        slowdown=w.stage_cost/w.demand[:,None]
        typed=w.slow*w.demand[:,None,None]/w.rated
        feats.extend([self.d@((slowdown*z).sum(1)),self.d@np.min(np.where(x,slowdown,1.e9),axis=1),
                      (self.traffic*np.min(np.where(x[:,None,:],typed,1.e9),axis=2)).sum()/w.demand.sum(),
                      self.d@np.max(power,axis=1)])
        return np.array(features+feats)


def fit_one(arg):
    path,seed,installed=arg
    p=Path(path)/str(seed)
    if any(not (p/(name+'.json')).exists() for name in DIRECT):raise ValueError('incomplete labels')
    w=generate(seed,installed=installed)
    evaluator=Features(w)
    rows=[]
    for name in DIRECT:
        y=json.loads((p/(name+'.json')).read_text())
        x=np.load(p/(name+'.npy'))
        rows.append((evaluator.compute(x,y['whole']),y['ms'],y['q']))
    return rows


def fit(p,out,workers,count):
    from concurrent.futures import ProcessPoolExecutor
    spec=json.loads((p/'manifest.json').read_text())
    if not (1<count<=spec['count']):raise ValueError('count')
    ids=range(spec['seed'],spec['seed']+count)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        batch=list(pool.map(fit_one,[(p,u,spec.get('installed',False)) for u in ids]))
    results={}
    for name,sl in [('single',slice(0,4)),('parts',slice(4,None))]:
        xx=np.array([[a[0] for a in b[sl]] for b in batch])
        yy=np.log([[a[1] for a in b[sl]] for b in batch])
        X=xx-xx.mean(1,keepdims=True)
        y=yy-yy.mean(1,keepdims=True)
        X=X.reshape(-1,X.shape[-1])
        std=np.maximum(X.std(0),.0001)
        X=X/std
        for key,n in [('joint',len(std)),('summary',17)]:
            Z=X[:,:n]
            coef=np.linalg.solve(Z.T@Z+len(y)*.25*np.eye(n),Z.T@y.ravel())/std[:n]
            results[name+key]=coef.tolist()
    timings={name:sum(batch[j][i][1]*batch[j][i][2] for j in range(count))/
              sum(batch[j][i][2] for j in range(count)) for i,name in enumerate(DIRECT)}
    results.update(manifest=spec,label_count=count,direct_ms=timings,
                   best_direct=min(DIRECT[4:],key=timings.get),
                   best_whole=min(DIRECT[:4],key=timings.get))
    for name,method in [('parts','fillbalance'),('single','wholebalance')]:
        stats={}
        for i in range(6,12):
            tag=method if i==8 else method+'-'+str(i)
            data=[json.loads((p/str(j)/(tag+'.json')).read_text()) for j in ids]
            stats[i]=sum(r['delay'] for r in data)/sum(r['q'] for r in data)
        results[name+'scheduler']=min(stats,key=stats.get)
        results[name+'validation']=stats
    with out.open('x') as f:json.dump(results,f)

def mutate(w,x,r,whole,portfolio):
    # Relocate, exchange, re-match and re-pack. All edits operate on the
    # competitor's own selected layouts, including their full-service seeds.
    ind=w.off[:-1] if whole else np.arange(w.k)
    y=x[ind].copy()
    size=np.add.reduceat(w.size,ind)
    room=w.capacity-y.T@size
    load=w.work*w.calls if whole else w.demand
    steps=r.integers(1,6) if portfolio else r.integers(1,10)
    for _ in range(steps):
        util=(load/(y@w.rated))@y
        a=r.choice(len(ind),p=load/load.sum())
        j=r.choice(np.flatnonzero(y[a]))
        if portfolio and r.random()<.7:
            j=np.argmax(y[a]*util)
        b=r.integers(len(ind))
        t=r.choice(np.flatnonzero(y[b]))
        if a==b or j==t:continue
        if not y[b,j] and not y[a,t] and (room[t]+size[b]>=size[a]).all() and (room[j]+size[a]>=size[b]).all():
            y[b,t]=y[a,j]=0;y[b,j]=y[a,t]=1
            room[t]+=size[b]-size[a]
            room[j]+=size[a]-size[b]
        else:
            ok=np.where((room>=size[a]).all(1)&(y[a]==0))[0]
            move=r.random()<.8
            if not len(ok) and y[a].sum()==1:continue
            if len(ok):
                t=ok[np.argmax(w.rated[ok]/(.15+util[ok]))] if portfolio else r.choice(ok)
                y[a,t]=1
                room[t]-=size[a]
            if (move or not len(ok)) and y[a].sum()>1:
                y[a,j]=0
                room[j]+=size[a]
    trial=y[w.stage] if whole else y
    if portfolio or r.random()<.45:
        trial=expand(w,trial,whole,r.choice(['joint','balance','network','fit']),
                     weights=np.exp(.4*r.normal(size=len(ind))))
    return trial



def forecast(w):
    from copy import copy
    prior=copy(w)
    # Redraw activity-source propensities, renewal means and radio quality.
    # Only deployment-time geometry, contracts and content descriptions transfer.
    r=np.random.default_rng([w.seed,711])
    s=w.s
    prior.logits=(.65*r.normal(size=(1,s,6))+.65*r.normal(size=(w.groups,s,1))
                  +.55*r.normal(size=(w.groups,s,6)))
    size=w.groups+w.g
    prior.intervals=np.concatenate([r.uniform(8,36,w.g*s)*3600,
       r.uniform(6,24,w.na*s*6)*3600,r.uniform(120,600,size),
       r.uniform(8,36,size)*3600,r.uniform(8,36,w.groups*s)*3600])
    prior.members=w.members.copy()
    prior.members[:,2]=.55*r.normal(size=w.na)[w.ap]+.50*r.normal(size=w.m)
    return prior



def pressure(w,x,whole):
    """Minimum peak node utilization over mean fractional routes for a fixed x.
    This is a placement feature. Neither the matrix nor actual dispatch is chosen here.
    """
    from scipy.optimize import linprog
    from scipy.sparse import csr_matrix
    act=x[w.off[:-1]] if whole else x
    work=w.service_cost if whole else w.stage_cost
    i,j=act.nonzero()
    m=len(i)
    cost=work[i,j]/(.90*w.rated[j])
    eq=csr_matrix((np.ones(m),(i,np.arange(m))),shape=(len(act),m+1))
    ub=csr_matrix((np.r_[cost,-np.ones(w.n)],
                   (np.r_[j,np.arange(w.n)],np.r_[np.arange(m),np.full(w.n,m)])),
                  shape=(w.n,m+1))
    sol=linprog(np.r_[np.zeros(m),1.],A_ub=ub,b_ub=np.zeros(w.n),
                A_eq=eq,b_eq=np.ones(len(act)),method='highs-ds')
    if not sol.success:raise ArithmeticError(sol.message)
    return float(sol.fun)


def risk_order(w,records,whole,start,budget):
    # Include all direct families before the learned ranking and then diversify.
    # No utilization cutoff. The price is a queue-pressure proxy, not a simulated wait.
    idx=sorted(records,key=lambda v:(not isinstance(v[2],str) or v[2].isdigit(),v[0]))
    book=[]
    choices=[]
    for rec in idx:
        if len(book)>=3 and time.process_time()-start>=budget:break
        peak=pressure(w,rec[3],whole)
        book.append([rec[1],peak])
        choices.append((rec[0],peak,rec))
    # Compare relative spare capacity on a smooth logarithmic scale.
    def rank(point):
        score,u,_=point
        return score+.5*np.arcsinh((u-1.)/.1)
    best=min(choices,key=rank)
    safe=min(choices,key=lambda t:t[1])
    initial=[p for p in choices if not p[2][2].isdigit()]
    order=[best,safe]
    if initial:order.append(min(initial,key=rank))
    # Include a structurally different legal alternative, then continue by risk.
    by_risk=sorted(choices,key=rank)
    for pt in by_risk:
        if len(order)>=6:break
        if all(not np.array_equal(pt[2][3],a[2][3]) for a in order):order.append(pt)
    unique=[]
    for item in order+by_risk:
        if all(item[2][1]!=v[1] for v in unique):
            unique.append(item[2])
            if len(unique)>=6:break
    return unique,book


def optimize(w,model,whole,arm,budget,trial_count,trial_seconds,path,risk=False):
    start=time.process_time()
    rng=np.random.default_rng([w.seed,628,{'joint':1,'portfolio':2,'summary':3,'entire':4}[arm]])
    family='single' if whole else 'parts'
    scheduler=model[family+'scheduler']
    full=np.array(model[family+'joint'])
    low=np.array(model[family+'summary'])
    extractor=Features(w)
    records=[]
    unique=set()
    def score(x,label):
        key=x.tobytes()
        if key in unique:return
        unique.add(key)
        check(w,x,whole)
        vec=extractor.compute(x,whole)
        lite=float(vec[:len(low)]@low)
        best=float(vec@full)
        value=lite if arm=='summary' else best
        if not np.isfinite(value):raise ArithmeticError('score')
        records.append((value,len(records),label,x,lite))
    for name in DIRECT:
        if name.startswith('whole')==whole:score(direct(w,name)[0],name)
    base=min(records)
    top_rule=base[2]
    initial=len(records)
    while time.process_time()-start<budget*(.55 if risk else 1):
        select=sorted(records)
        if arm in ('portfolio','entire'):
            if rng.random()<.22:select=sorted(records,key=lambda v:v[-1])
            parent=select[min(len(select)-1,rng.geometric(.4)-1)]
            trial=mutate(w,parent[3],rng,whole,True)
        else:
            # Population selection and coupled, multi-service crossover.
            parent=select[rng.integers(min(6,len(records)))]
            x=parent[3]
            if rng.random()<.55:
                other=select[rng.integers(min(12,len(records)))][3]
                chosen=rng.random(w.s)<rng.uniform(.1,.8)
                hybrid=np.where(chosen[w.stage,None],x,other)
                if ((hybrid.T@w.size)<=w.capacity).all():x=hybrid
            trial=mutate(w,x,rng,whole,False)
        score(trial,str(parent[1]))
    ranked=sorted(records)
    book=[]
    if risk:
        ranked,book=risk_order(w,records,whole,start,budget)
        base=ranked[1]
    decision=time.process_time()-start
    shortlist=[ranked[0]]
    if base!=ranked[0]:shortlist.append(base)
    for item in ranked:
        if len(shortlist)>=trial_count:break
        if all(item[1]!=t[1] for t in shortlist):shortlist.append(item)
    if len(shortlist)<trial_count:raise ValueError('insufficient distinct actions')
    log={'fractional_peak':book,'cpu':decision,'generated':len(records),'initial':initial,'scheduler':scheduler,
         'top_rule':top_rule,'trials':[]}
    picked=ranked[0]
    prior=forecast(w)
    for i,rec in enumerate(shortlist[:trial_count]):
        prefix=path/(arm+'-forecast'+str(i))
        np.save(prefix.with_suffix('.npy'),rec[3])
        before=time.process_time()
        # Randomness independent of the real evaluation. Same noise in both arms.
        z=simulate(prior,rec[3],trial_seconds,whole=whole,scheduler=scheduler,
                   seed=w.seed*101+12,raw=prefix.with_suffix('.bin'))
        z.update(cpu=time.process_time()-before,source=rec[2],estimate=rec[0])
        log['trials'].append(z)
    if trial_count:
        picked=shortlist[np.argmin([z['ms'] for z in log['trials']])]
    log.update(chosen=picked[1],label=picked[2])
    return picked[3],scheduler,log,ranked[0][3]
