"""Offline only. Provides no variables or labels to a placement algorithm."""
import json
import numpy as np
from simulation.envelope203 import SEEDS,static_prices,marks,floor,ledger
from training.physical203 import ROOT,make,save


def certify(seed,archive):
    w=make(seed,1,'association')
    ref,v,_=ledger(seed,w,'linked','p20/site',profile='association')
    n=v['n']
    assert seed==archive['seed'] and n==archive['n']
    stats=ref['stats']
    weights=marks(seed,w,stats,ref['seen'])
    arrival=stats[:,3].sum()
    allowed=((w['r'][:,None]<=w['ram']) & (w['s'][:,None]<=w['ssd'])).astype(np.int32)
    price=static_prices(w,allowed,resident=True)
    base=np.array(archive['sides'][1]['bound_ms'][:2])
    results={}
    for disc in (0.,.25,.5):
        z,_=floor(w,weights,[allowed,ref['target']],price,arrival,
                  resident=True,wire_discount=disc)
        z*=1000/n
        assert z[0]<=z[1]+1.e-6 and z[1]<=v['ms']-disc*v['wire']+1.e-6
        results[disc]=z.tolist()
    uncond=np.maximum(base,results[0.])
    # If wire/T >= 0.15 then T-disc*wire <= T*(1-0.15*disc).
    conditional=np.maximum.reduce([uncond]+[np.array(y)/(1.-.15*d) for d,y in results.items()])
    assert np.all(uncond<=v['ms']+1.e-6)
    return dict(seed=seed,n=n,old=base.tolist(),discounted=results,
                new=uncond.tolist(),share15=conditional.tolist(),
                peak_ram_ssd_price=float(price[-2*len(w['ram']):].max()))


def bounds(label):
    archive=json.loads((ROOT/'p20/paired.json').read_text())
    rows=[]
    for seed,side in zip(SEEDS,archive['systems']):
        q=certify(seed,side)
        print(seed,np.round(q['old'],3),np.round(q['new'],3),np.round(q['share15'],3),flush=True)
        save(ROOT/label/f'certificate_{seed}.json',q)
        rows.append(q)
    assert len(rows)==len(SEEDS)==16
    save(ROOT/label/'certificates.json',rows)


if __name__=='__main__':
    import sys
    bounds(sys.argv[1])
