"""Post-panel supply, headroom and stable pair diagnostics."""
import json,sys
from pathlib import Path
import numpy as np
from simulation.build205 import ROOT

def run(panel,prefix=''):
    d=ROOT/panel
    z=json.loads((d/(prefix+'audit.json')).read_text())
    guided=z['raw']['guided']
    result={}
    for arm,rows in z['raw'].items():
        use=[(u,v) for u,v in zip(rows,guided) if u['stable'] and v['stable']]
        if not use:continue
        num=sum(v['Q'] for u,v in use)
        base=sum(u['total'] for u,v in use)
        target=sum(v['total'] for u,v in use)
        result[arm]=dict(shared=len(use),requests=num,base_ms=1000*base/num,target_ms=1000*target/num,
                  delta_ms=1000*(base-target)/num,fraction=1-target/base,
                  wins=sum(v['ms']<u['ms'] for u,v in use))
    detail=[]
    for entry in guided:
        seed=entry['seed']
        with np.load(d/f'{seed}_world.npz') as f:w=dict(f)
        with np.load(d/f'{seed}_guided.npz') as f:a=dict(f)
        stages=w['offset'][:-1]
        count=a['stats'][-1,:,0]
        t=w['work']/w['cpu'][:48,None,:]
        # Aggregate fraction of stage dispatches where alternatives exist.
        # Availability is measured at each 15 min bucket using the three
        # actual supply frames. No claim of enough instantaneous spare service.
        va=np.diff(a['visits'],axis=0,prepend=0)
        assert va.min()>=0
        dispatched=va[:16].copy()
        dispatched[-1]+=va[16]
        selected=a['target'][:16].astype(bool)
        times=t.reshape(16,3,*t.shape[1:]).mean(1)
        min_time=np.where(selected,times,np.inf).min(2)
        near=selected & (times<=1.1*min_time[:,:,None])
        wt=dispatched.sum(2)
        near2=(wt*(near.sum(2)>=2)).sum()/wt.sum()
        near4=(wt*(near.sum(2)>=4)).sum()/wt.sum()
        # Potential relocation at the two deployment ticks under real pins
        # and all other placements unchanged. Not a route or queue bound.
        healthy=[]
        for i in [0,8]:
            x=selected[i]
            p=(a['refs'][7]>0) if i else np.zeros_like(x)
            available=[w[k] - w[v]@(x|p) for k,v in [('ram','r'),('ssd','s')]]
            extra=(w['r'][:,None]<=available[0]+1.e-9)&(w['s'][:,None]<=available[1]+1.e-9)
            candidates=(extra|p)&~x
            mass=wt[i:i+8].sum(0)
            healthy.append(float(mass@candidates.any(1)))
        # Optimistic bound for any policy satisfying <=900s final drain.
        # Demand per stage in units of arrival-frame minimum execution time
        # has an upper processing rate max_i(minWork_arrival_i/work_ij)*cpu_j.
        # Fractionally fill fastest node-seconds without any dependency,
        # residence, network, competition, causality or coverage constraint.
        factors=(t.min(2).max(0)[:,None]/w['work']).max(0)
        eff=w['cpu'][:48]*factors
        seconds=np.full_like(eff,300.)
        seconds[-1]+=900.
        rates=eff.ravel()
        order=np.argsort(-rates)
        capacity=(rates*seconds.ravel())[order]
        stats=a['stats'][-1].sum(0)
        required=stats[23]-stats[3]
        assert required<capacity.sum()
        filled=np.minimum(capacity,np.maximum(0.,required-(capacity.cumsum()-capacity)))
        lower=1000*((filled/rates[order]).sum()+stats[3])/stats[0]
        per_stage=1000*stats[23]/stats[0]
        median=np.add.reduceat(np.median(w['work'],axis=1),stages)
        nominal=(w['demand'][:16]*w['scale'][:16]).sum(1)@median
        user=w['users'].sum()
        mean=nominal.mean()/(.775*len(w['ram']))
        ram=np.add.reduceat(w['r'],stages)
        ss=np.add.reduceat(w['s'],stages)
        fits=(ram[:,None]<=w['ram'])&(ss[:,None]<=w['ssd'])
        width=np.array([w['data'][l:u-1].min() for l,u in zip(stages,w['offset'][1:])])
        spectrum=[]
        for b,(l,u) in enumerate(zip(stages,w['offset'][1:])):
            cut=l+np.argmin(w['data'][l:u-1])+1
            wn=np.median(w['work'][l:u],axis=1)
            split=wn[:cut-l].sum()/wn.sum()
            spectrum.append(dict(b=b,requests=count[b],ram=ram[b],ssd=ss[b],hosts=int(fits[b].sum()),
               logical=a['stats'][-1,b,10],sent=a['stats'][-1,b,12],cut_mib=width[b],
               prefix_time_fraction=split,median_seconds=median[b],residence=a['stats'][-1,b,2]))
        detail.append(dict(seed=seed,Q=int(stats[0]),stages=int(wt.sum()),mean=mean,
                   near2=near2,near4=near4,extra=sum(healthy)/wt.sum(),population=int(user),
                   candidate_ms=per_stage,relaxed_ms=lower,items=spectrum))
    mass=sum(r['Q'] for r in detail)
    floor=sum(s['relaxed_ms']*s['Q'] for s in detail)/mass
    agg={k:sum(r[k]*r['stages'] for r in detail)/sum(r['stages'] for r in detail)
         for k in ['near2','near4','extra']}
    agg['stable_floor_ms']=floor
    agg['merged_floor_ms']=sum(max(s['relaxed_ms'],z['systems'][str(s['seed'])]['floor_ms'])*s['Q'] for s in detail)/mass
    agg['weight_split_30_70']=sum(b['requests'] for r in detail for b in r['items']
                            if .3<=b['prefix_time_fraction']<=.7)/mass
    agg['portfolio_relative_ceiling']=1-agg['merged_floor_ms']/z['methods']['portfolio']['ms']
    print(agg)
    print(result)
    (d/(prefix+'value.json')).write_text(json.dumps(dict(supply=detail,aggregate=agg,shared=result),indent=1,allow_nan=False))

if __name__=='__main__':run(sys.argv[1])
