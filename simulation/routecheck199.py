"""REBUILD199 deterministic route regression. Not a score or a policy filter."""
import hashlib
import numpy as np
from training.physical199 import Engine, ROOT, observation, save
from simulation.control199 import choose, POLICIES
from simulation.products199 import make
from simulation.compare199 import MAIN

def run():
    p=ROOT/'route199.dll'
    rows=[]
    for seed in MAIN:
        w=make(seed,1)
        ref=None
        for arm in POLICIES:
            x=choose(arm,observation(w))
            h=Engine(w,seed*29+17,p)
            try:
                initial=h.run(x,0,warm=True)['traffic'].copy()
                a=h.run(None,90)
                s=a['stats']
                mark=np.r_[a['meta'][6:8],s[:,[0,3,22,23]].flatten()]
                if ref is None: ref=mark
                np.testing.assert_array_equal(ref,mark)
                np.testing.assert_array_equal(x,a['target'])
                assert a['meta'][9]<=1e-7 and not a['meta'][10]
                n=len(w['ram'])
                l=a['traffic']-a['sent']
                f=int(l.argmax())
                r=dict(seed=seed,arm=arm,pending=int(a['meta'][1]),arrivals=int(s[:,0].sum()),
                    digest=ref[:2].tolist(),per_b=(s[:,0]-s[:,1]).astype(int).tolist(),
                    cpu_open=float(a['backlog'].max()),edge=f,remaining_mib=float(l[f]),
                    peak_supplied_ratio=float(np.max((a['traffic']-initial)/90/w['bw'][0])),
                    hash=hashlib.sha256(x.tobytes()).hexdigest())
                rows.append(r)
                save(ROOT/'route_check.json',dict(binary=hashlib.sha256(p.read_bytes()).hexdigest(),rows=rows))
            finally:h.close()
        print(seed, [r['pending'] for r in rows[-7:]],flush=True)

if __name__=='__main__':run()
