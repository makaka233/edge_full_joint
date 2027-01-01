"""REBUILD203 P18. Fixed low-dimensional dispatch-independent placement rules.

No model training and no cross-system memory. Only aggregate pressure, own
execution cost, occupancy and nearest-stage times enter the placement score.
"""
import numpy as np
from simulation.control203 import verify
from simulation.joint203 import distribute


def simple(w,seed,adaptive,progress,*,direct=None,proposal_only=False):
    from training.physical203 import Engine,observation,summary
    obs=observation(w)
    expected=dict(obs,cpu=.8*w['nominal_cpu'],bw=.8*w['nominal_bw'])
    fixed=distribute(expected,False,True)
    verify(w,fixed)
    if not adaptive:
        return fixed,dict(selected=0,probes=0)
    costs=expected['work']
    n=costs.shape[1]
    cpu=expected['cpu']
    rates=obs['demand'].sum(0)
    off=w['offset']
    biz=np.repeat(np.arange(len(rates)),np.diff(off))
    rate=rates[biz]
    time=costs/np.minimum(cpu,expected['p'][:,None])
    service=cpu/costs
    prop=expected['prop']
    wire=(expected['routes']/expected['bw']).max(-1)
    raw=obs['demand'].T/np.maximum(1e-12,rates[:,None])
    ingress=raw@prop+expected['inputs'][:,None]*(raw@wire)
    ram=expected['ram']
    ssd=expected['ssd']
    r=expected['r']
    s=expected['s']
    out_bw=expected['bw'][:n]
    in_bw=expected['bw'][n:2*n]
    port=expected['data'][:,None]/out_bw
    port[1:]+=expected['data'][:-1,None]/in_bw
    port[off[:-1]]=expected['data'][off[:-1],None]/out_bw
    importance=time.mean(1)
    footprint=np.maximum(r/ram.mean(),s/ssd.mean())
    def rule(coeff):
        a,b,c,d,e,f=coeff
        priority=(importance/importance.mean())**e*(footprint/footprint.mean())**f
        x=np.zeros_like(time,dtype=bool)
        supply=np.zeros(len(r))
        occupied=np.zeros(n)
        remaining=ram.copy()
        space=ssd.copy()
        while True:
            can=(~x)&(r[:,None]<=remaining)&(s[:,None]<=space)
            if not can.any():break
            missing=supply==0
            if missing.any():
                if (missing&~can.any(1)).any():return None
                i=int(np.argmin(np.where(missing,can.sum(1)-.5*rate*importance/(1.+rate*importance),np.inf)))
            else:
                i=int(np.argmax(np.where(can.any(1),rate*priority/supply,-np.inf)))
            pressure=rate[i]/(supply[i]+service[i])
            load=occupied+pressure
            cost=time[i]+a*(load+load*load)/service[i]+c*port[i]
            cost+=d*time[i]*np.maximum(1-remaining/ram,1-space/ssd)
            if i==off[biz[i]]:
                cost+=b*ingress[biz[i]]
            elif x[i-1].any():
                cost+=b*(prop[x[i-1]]+wire[x[i-1]]*expected['data'][i-1]).min(0)
            if i+1!=off[biz[i]+1] and x[i+1].any():
                cost+=b*(prop[:,x[i+1]]+wire[:,x[i+1]]*expected['data'][i]).min(1)
            j=int(np.where(can[i],cost,np.inf).argmin())
            if supply[i]:occupied[x[i]]-=rate[i]/supply[i]
            supply[i]+=service[i,j]
            x[i,j]=True
            occupied[x[i]]+=rate[i]/supply[i]
            remaining[j]-=r[i]
            space[j]-=s[i]
        return x.astype(np.int32) if (supply>0).all() else None

    if direct is not None:
        x=rule(direct)
        fallback=x is None
        if fallback:x=fixed
        verify(w,x)
        return x,dict(selected=-1,weights=list(direct),fallback=fallback,probes=0,seconds=0)

    models=[]
    for v in [obs,expected]:
        model=dict(obs,demand=obs['demand'][None].copy())
        for k in ('cpu','bw'):model[k]=np.repeat(v[k][None],3,axis=0)
        models.append(model)
    def judge(x,idx,duration,base):
        scores=[]
        for i in range(2):
            h=Engine(models[i],base+idx)
            try:
                q=summary(h.run(x,duration,True),duration,models[i])
                if not q['meta']['numeric_pass']:raise ArithmeticError('rule probe')
                scores.append(q['delay_ms'])
            finally:
                h.close()
        return float(np.mean(scores))
    # Deterministic proposal family, independent of the physical system.
    # No performance data are fed back into proposal generation.
    from scipy.stats import qmc
    coeffs=[None]+[(a,b,c,0.,0.,0.) for a in (1.,4.,16.) for b in (0.,.5,1.,2.) for c in (0.,1.)]
    for a,b,c,d,e,f in qmc.Halton(6,scramble=False).random(1024)[1:]:
        coeffs.append((float(2**(7*a-1)),float(2**(6*b-4)),float(2*c),float(d),float(2*e-1),float(2*f-1)))
    pool=[]
    scores=[]
    seen=set()
    rejected=0
    for coeff in coeffs:
        x=fixed if not pool else rule(coeff)
        if x is None or x.tobytes() in seen:
            rejected+=1
            continue
        verify(w,x)
        seen.add(x.tobytes())
        j=len(pool)
        pool.append(x)
        if proposal_only:
            scores.append(coeff)
            if len(pool)==528:break
            continue
        score=judge(x,0,12.,seed*41+1000000007) if j<24 else judge(x,0,3.,seed*10009+1900000201)
        scores.append(dict(weights=coeff if j else None,ms=score))
        if len(pool)%88==0:progress(dict(rules=len(pool)))
        if len(pool)==528:break
    if len(pool)!=528:raise RuntimeError('not enough distinct low-dimensional offers')
    if proposal_only:return pool,scores
    # Keep best in each duration, comparing all finalists on fresh marks.
    best=sorted(range(24),key=lambda j:scores[j]['ms'])[:2]
    best+=sorted(range(24,528),key=lambda j:scores[j]['ms'])[:5]
    final=[judge(pool[j],0,12.,seed*10009+1900000011) for j in best]
    selected=best[int(np.argmin(final))]
    return pool[selected],dict(selected=selected,probes=1070,scores=scores,
                               choices=best,confirmation=final,rejected=rejected)
