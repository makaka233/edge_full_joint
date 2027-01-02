"""Candidate equivalence and paired supply audit, no policy fitting."""
import json,sys
import numpy as np
from simulation.build205 import ROOT

def characterize(panel,replay):
    p,d=ROOT/panel,ROOT/replay
    seeds=json.loads((p/'run.json').read_text())['config']['seeds']
    records=[]
    for s in seeds:
        with np.load(p/f'{s}_world.npz') as raw:w=dict(raw)
        rate=w['demand'][:16]
        amount=(rate*w['scale'][:16]).sum((0,1))
        idx=w['offset'][:-1]
        choices=np.array([w['data'][l:u-1].min() for l,u in zip(idx,w['offset'][1:])])
        timing=w['work']/w['cpu'][:48,None,:]
        order=np.argmin(timing,axis=2)
        good=(order==order[:,:1]).all(1)
        n=len(w['ram'])
        ram,ssd=[np.add.reduceat(w[k],idx) for k in ['r','s']]
        fits=(ram[:,None]<=w['ram'])&(ssd[:,None]<=w['ssd'])
        rows=dict(seed=s,hosts=n,stages=len(w['r']),b=len(idx),same=int(good.sum()),
              fastest=len(set(w['work'].argmin(1))),rate=rate.sum()/16,
              allbytes=amount@np.add.reduceat(w['data'],idx)/16,cuts=amount@choices/16,
              ram=w['ram'].sum()/ram.sum(),ssd=w['ssd'].sum()/ssd.sum(),
              pairs=fits.size,whole=int(fits.sum()),min_options=int(fits.sum(1).min()),
              never_fit=int((~fits.any(0)).sum()),period=[])
        for t in [0,7200]:
            obj=json.loads((d/f'{s}_{t}.json').read_text())
            r=list({k['uid']:k for k in obj['rows']}.values())
            best=min(r,key=lambda k:k['test'])
            with np.load(d/f'{s}_{t}.npz') as arc:
                a=arc[best['uid']+'v']
                near=[k for k in r if k['test']<=1.01*best['test']]
                def distance(k):
                    b=arc[k['uid']+'v']
                    assert a.sum()==b.sum()
                    return float(abs(a-b).sum()/(2*a.sum()))
                far=max(near,key=distance)
                bits=int((arc[far['uid']]!=arc[best['uid']]).sum())
                rows['period'].append(dict(t=t,unique=len(r),near=len(near),
                  two=sum(k['test']<=1.02*best['test'] for k in r),
                  five=sum(k['test']<=1.05*best['test'] for k in r),
                  difference=distance(far),bits=bits,ms=1000*(far['test']-best['test'])))
        records.append(rows)
    def pack(z):
        def total(key):return sum(a[key] for a in z)
        stats=dict(n=len(z),uniform=total('same'),frames=48*len(z),catalog=total('ram')/len(z),
              disk=total('ssd')/len(z),complete=total('whole')/total('pairs'),
              min_options=min(a['min_options'] for a in z),never=total('never_fit'),
              arrivals=total('rate')/len(z),logical=total('allbytes')/total('rate'),
              mincut=total('cuts')/total('rate'))
        per=[k for item in z for k in item['period']]
        stats.update({k:sum(r[k] for r in per) for k in ['unique','near','two','five']})
        stats['diff']=[sum(r['difference']>h for r in per) for h in [.1,.3,.5]]
        return stats
    parts=[pack(records[:8])]
    if len(records)>8:parts.extend([pack(records[8:]),pack(records)])
    print(panel,parts)
    (d/'equivalent.json').write_text(json.dumps(dict(systems=records,summary=parts),indent=1,allow_nan=False))

if __name__=='__main__':characterize(*sys.argv[1:])
