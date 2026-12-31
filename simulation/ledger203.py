"""Deployment-only diagnostics under the common real event model."""
import json
from pathlib import Path
import numpy as np
from training.physical203 import ROOT, make, Engine, observation, summary, choose
from simulation.joint203 import independent, distribute, _whole
from simulation.control203 import verify, balanced, choose as greedy


def supply(seed,profile):
    w=make(seed,1,profile)
    lo=w['offset'][:-1]
    a,b=[np.add.reduceat(w[k],lo)[:,None]>w[c] for k,c in [('r','ram'),('s','ssd')]]
    single=np.logical_and.reduce([w[k][:,None]<=w[c] for k,c in [('r','ram'),('s','ssd')]])
    split=(a|b)&np.minimum.reduceat(single,lo,axis=0)
    rates=w['demand'][:16].mean(0).sum(0)
    t=rates@split.mean(1)/rates.sum()
    return dict(seed=seed,share=float(t),rate=rates.tolist(),count=int(split.sum()),
        total=split.size,ram_only=int((a&~b&split).sum()),ssd_only=int((b&~a&split).sum()),
        both=int((a&b&split).sum()),names=w['names'].tolist(),eligible=(~(a|b)).sum(1).tolist(),
        blocked=split.astype(int).tolist(),ram=w['ram'].tolist(),ssd=w['ssd'].tolist(),
        offsets=w['offset'].tolist(),r=w['r'].tolist(),s=w['s'].tolist())


def inspect_support():
    systems=[supply(i,'native') for i in range(2034301,2034309)]
    print('split only',np.mean([s['share'] for s in systems]))
    (ROOT/'fit.json').write_text(json.dumps(systems,indent=2),encoding='utf8')


def short_ledger():
    data=[]
    for profile in ['distributed','archive']:
        for seed in range(2034101,2034109):
            w=make(seed,1,profile)
            h=Engine(w,seed*29+17)
            try:
                x=choose(observation(w),whole=False,common=True)
                rec=h.run(x,10,True)
                d=summary(rec,10,w)
                d.update(seed=seed,profile=profile,seconds=10)
                data.append(d)
            finally:
                h.close()
    (ROOT/'ten_seconds.json').write_text(json.dumps(data,indent=2),encoding='utf8')


if __name__=='__main__':
    inspect_support()
    short_ledger()
