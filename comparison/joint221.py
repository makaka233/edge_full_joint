"""Physical search diagnostics. Never used as an Agent-D decoder or an action mask."""
from pathlib import Path
import json
import time
import numpy as np

from simulation.build221 import ROOT
from simulation.env221 import check
from comparison.placements221 import expand

STARTS=('supplement','balance','cutbalance','joint','network','pop','fast','fit','spread','stripe','cut')


def proposal(w,x0,label,whole,pins=None,weights=None):
    if label=='supplement' and not whole:
        x0=expand(w,x0,True,'balance',pins)
        label='joint'
    return expand(w,x0,whole,label,pins,weights)


def describe(w,x,ob=None):
    """Fractional traffic surrogate used solely to rank candidates. No oracle feedback."""
    svc=w.stage
    rate=w.pop*w.rate*w.m
    freq=w.spec[:,0]*w.work[svc]
    f=w.rated*.9
    if ob is not None:
        # Conditional first moment, aggregated from uploaded marks; common inputs to P and H.
        cnt,sign=ob['marks']
        freq=freq*(1+np.clip(sign.sum(0)/np.maximum(cnt.sum(0),1),-.375,.375)/3)
        rate=.5*(rate+ob['calls']/10800)
        f=.9*f+.1*ob['node'][:,0]
    incom=(w.ap_share.T@(1/w.port[w.n:]))/w.pop[:,None]
    weight=freq*rate[svc]
    base=x*f
    # Re-price the shared compute pool. Full-path, stage identity, ingress and
    # predecessor overlap all enter features, no hypothetical simulator calls.
    p=base/base.sum(1)[:,None]
    for _ in range(6):
        util=(weight@p)/f
        a=base/(.2+util**3)
        a[w.off[:-1]]/=(.3+incom)
        p=.6*p+.4*a/a.sum(1)[:,None]
    util=(weight@p)/f
    lam=rate.sum()
    first=w.off[:-1]
    prev=np.roll(p,1,axis=0)
    prev[first]=0
    size=w.base[svc]*.000768
    mid=size*np.roll(w.spec[:,1],1)/12
    mid[first]=0
    cuts=1-(prev*x).sum(1)
    whole=np.minimum.reduceat(x,first,axis=0)
    denom=base.sum(1)
    # Structural features computed only from current deployment and exogenous statistics.
    ing=rate@(8/846*w.base*.000768*(p[first]*incom).sum(1))/lam
    wire=(rate[svc]*mid*cuts)@(8/846*(p@(1/w.nic)))/lam
    busy=np.minimum(util,.995)
    lack=1-np.prod(busy**x,axis=1)
    chance=np.maximum(1-lack,1.e-8)
    comp=weight@(p@(1/f))/lam
    penalty=weight@(chance*(p@(1/f)))/lam
    overlap=base/denom[:,None]
    correlation=overlap@overlap.T
    same=(svc[:,None]==svc)
    z=rate[svc]*freq
    overload=np.maximum(util-1,0)
    # Shared-direction ingress and inter-stage route work.
    if not hasattr(w,'inc'):
        lens=np.array([len(t) for t in w.paths],dtype=int)
        w.inc=(np.repeat(np.arange(len(lens)),lens),np.array([e for path in w.paths for e in path]))
    demand=np.vstack([(prev.T*(mid*rate[svc]))@p,
                      (w.ap_share*(w.rate*w.m*w.base*.000768))@p[first]])
    path,ed=w.inc
    b=np.bincount(ed,weights=.008*demand.ravel()[path],minlength=len(w.edges))/(w.edges[:,2]*.846)
    common=weight@((correlation*(~same))@weight)/(weight.sum()**2)
    joint=(weight@(correlation@weight))/(weight.sum()**2)
    features=np.array([comp,ing,wire,penalty,util.std(),util.max(),overload.sum(),
        (util**3).mean(),(util**5).mean(),common,joint,weight@(1/denom)/lam,
        rate@(1/(1+whole@f))/lam,weight@cuts/weight.sum(),weight@(chance**2)/weight.sum(),
        b.max(),b@b,len(b)*b.mean(),np.var(p.sum(0)),(x.sum(1)==1)@z/z.sum(),
        np.sum(whole),x.sum()/w.k,penalty*util.max(),wire*penalty,common*util.std(),
        np.max(weight/denom),np.mean((weight/denom)**2),np.max(p@util),
        np.mean(np.maximum(.0,util-.9)**2)])
    proxy=comp+ing+wire+penalty+overload.sum()*.1+np.mean(util**4)*.008+b.max()*.002
    return features,proxy


def fit(tag):
    """Fit within-system cost differences, never optimize on evaluation seeds."""
    from simulation.world221 import generate
    from comparison.revision221 import revise
    info=json.loads((ROOT/f'{tag}_protocol.json').read_text())
    feats=[];targets=[]
    for seed in range(info['seed'],info['seed']+info['count']):
        w=generate(seed)
        if info['variant']!='base':revise(w,info['variant'])
        batch=[];cost=[]
        for method in info['methods'].split(','):
            z=json.loads((ROOT/f'{tag}_{seed}_{method}.json').read_text())
            x=np.unpackbits(np.frombuffer(bytes.fromhex(z['deployment']),dtype=np.uint8))
            x=x[:w.n*w.k].reshape(w.k,w.n)
            batch.append(describe(w,x)[0]);cost.append(z['ms']/1000)
        feats.extend(batch-np.mean(batch,axis=0))
        targets.extend(cost-np.mean(cost))
    x=np.asarray(feats)
    scale=x.std(0).clip(1.e-9)
    x=x/scale
    # Shrinkage chosen before evaluation. Robust scale makes isolated bad deployments
    # less influential in the estimator only. No requests removed from evaluation.
    weights=np.ones(len(x))
    for _ in range(5):
        mat=x.T*weights
        coef=np.linalg.solve(mat@x+len(x)*.1*np.eye(x.shape[1]),mat@targets)
        residual=x@coef-targets
        weights=np.minimum(1,.03/(1.e-10+abs(residual)))
    np.savez(ROOT/f'{tag}_fit.npz',coef=coef/scale,features=x*scale,
             targets=targets,residual=residual,weights=weights,variant=info['variant'])
    print('Training examples',len(x),'cost-difference MAE ms',round(1000*np.abs(residual).mean(),3))


def move(w,x,r,whole):
    """Physical add/drop, swaps, and coordinated moves. Invalid proposals rejected."""
    blocks=w.off[:-1] if whole else np.arange(w.k)
    y=x[blocks].copy()
    for _ in range(int(r.integers(1,5))):
        a=int(r.integers(len(y)))
        j=int(r.integers(w.n))
        b=int(r.integers(len(y)))
        l=int(r.integers(w.n))
        if r.random()<.5:
            if y[a,j] and y[a].sum()==1:continue
            y[a,j]=1-y[a,j]
        else:
            src=int(r.choice(np.flatnonzero(y[a])))
            if not y[a,j]:
                y[a,src]=0;y[a,j]=1
                if y[b,j] and not y[b,src]:
                    y[b,j]=0;y[b,src]=1
            elif y[a].sum()>1 and not y[b,l]:
                y[a,j]=0;y[b,l]=1
    return y[w.stage] if whole else y


def design(w,base,label,whole,a):
    """Return a deployable diagnostic policy and a complete budget ledger."""
    log=[]
    coef=None
    if label=='H':
        with np.load(ROOT/(a.model+'_fit.npz')) as model:
            if str(model['variant'])!=a.variant:
                raise ValueError('mismatched physical model')
            coef=model['coef']
    # Do not use the external seed for action selection. Deterministic policy stream.
    rng=np.random.default_rng(610 if label=='H' else 324)
    def improve(old=None,pins=None,ob=None):
        t0=time.perf_counter()
        cpu=time.process_time()
        budget=a.budget*(4 if label=='search' else 1)
        order=list(STARTS)
        if whole:order=['balance','joint','network','pop','fast','fit','spread','stripe']
        scored={}
        trace=[]
        def consider(x):
            try:check(w,x,whole,pins)
            except ValueError:return
            x=np.asarray(x,dtype=np.int8)
            key=np.packbits(x).tobytes()
            if key in scored:return
            v,p=describe(w,x,ob)
            score=p if coef is None else float(v@coef)
            scored[key]=(score,x.copy())
        if old is not None:consider(old)
        trial=0
        while True:
            spent=time.perf_counter()-t0
            # Reserve finalization time on the same clock for both selectors.
            if scored and (spent>=.90*budget or time.process_time()-cpu>=.90*budget):
                break
            if trial<len(order):
                try:
                    check(w,base,whole,pins)
                    cand=proposal(w,base,order[trial],whole,pins)
                except ValueError:
                    cand=old
            else:
                elite=sorted(scored.values(),key=lambda pair:pair[0])
                parent=elite[0 if trial%4 else int(rng.integers(min(len(elite),5)))][1]
                if trial%12==0:
                    # Exchange whole services between two start matrices.
                    other=elite[int(rng.integers(len(elite)))][1]
                    cond=(rng.random(w.s)<.25)[w.stage]
                    cand=np.where(cond[:,None],other,parent)
                elif trial%7==0:
                    # Repair by residual-capacity fill with perturbed demand, preserving coverage.
                    cand=parent.copy()
                    for i in rng.choice(w.off[:-1] if whole else np.arange(w.k),size=4):
                        ids=np.flatnonzero(cand[i])
                        if len(ids)>1:
                            j=int(rng.choice(ids))
                            if whole:cand[w.stage==w.stage[i],j]=0
                            else:cand[i,j]=0
                    cand=expand(w,cand,whole,'balance',pins,rng.lognormal(0,.4,w.s if whole else w.k))
                else:
                    cand=move(w,parent,rng,whole)
            trial+=1
            before=len(scored)
            if cand is not None:consider(cand)
            if len(scored)>before and (time.perf_counter()-t0>budget or time.process_time()-cpu>budget) and before:
                scored.popitem()
            if len(scored)>before:
                trace.append([trial,len(scored),min(v[0] for v in scored.values())])
            if label=='ensemble' and trial>=len(order):break
        best,mat=min(scored.values(),key=lambda pair:pair[0])
        log.append(dict(wall=time.perf_counter()-t0,cpu=time.process_time()-cpu,limit=budget,
                        proposed=trial,scored=len(scored),best=best,trace=trace,physical_trials=0,
                        deployment=np.packbits(mat).tobytes().hex()))
        return mat
    x=improve()
    def control(t,i,old,pins,ob):
        return improve(old,pins,ob)
    return x,control,{'ledger':log}
