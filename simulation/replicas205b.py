"""All available assigned alternatives on the registered completed arms."""
import json,sys
import numpy as np
from simulation.build205 import ROOT
from training.physical203 import save

def audit(panel,prefix):
    d=ROOT/panel
    a=json.loads((d/(prefix+'audit.json')).read_text())
    out={}
    for arm in a['methods']:
        rows=[]
        for s in a['seeds']:
            with np.load(d/f'{s}_world.npz') as raw:w=dict(raw)
            with np.load(d/f'{s}_{arm}.npz') as raw:h=dict(raw)
            visits=np.diff(h['visits'],axis=0,prepend=0)
            visits[15]+=visits[16]
            arrivals=np.diff(h['stats'][:16,:,0],axis=0,prepend=0)
            x=h['target'][:16].astype(bool)
            cap=w['ram'].sum()/w['r'].sum()
            used=(x.sum(2)@w['r'])/w['ram'].sum()
            full=np.logical_and.reduceat(x,w['offset'][:-1],axis=1).sum(2)
            # Measured on mean availability per accounting frame.
            duration=(w['work']/w['cpu'][:48,None,:]).reshape(16,3,*w['work'].shape).mean(1)
            fastest=np.where(x,duration,np.inf).min(2)
            near=x & (duration<=fastest[:,:,None]*1.1)
            separate=visits[:16].sum(2)
            np.testing.assert_allclose(cap*used,x.sum(2)@w['r']/w['r'].sum())
            rows.append(dict(seed=s,q=arrivals.sum(),stages=separate.sum(),
                 ram_sets=cap,used=used.mean(),weighted=(cap*used).mean(),
                 active_rep=(x.sum(2)*separate).sum(),full=(arrivals*(full>=4)).sum(),
                 near2=(separate*(near.sum(2)>=2)).sum(),near4=(separate*(near.sum(2)>=4)).sum(),
                 empty=(x&(visits[:16]==0)).sum().item(),assigned=x.sum().item()))
        def total(k):return sum(p[k] for p in rows)
        a1={k:total(k)/len(rows) for k in ['ram_sets','used','weighted']}
        a1.update({k:total(k)/total('stages') for k in ['active_rep','near2','near4']})
        a1.update(full=total('full')/total('q'),empty=total('empty')/total('assigned'))
        out[arm]=dict(data=rows,aggregate=a1)
        print(arm,*[round(z,4) for z in a1.values()])
    save(d/(prefix+'replicas.json'),out)

if __name__=='__main__':audit(*sys.argv[1:])
