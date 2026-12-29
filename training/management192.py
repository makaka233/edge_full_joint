"""Diagnostic, independent of any learned deployment policy."""
from dataclasses import replace
import time
import numpy as np
from simulation.catalog192 import M, draw
from simulation.world192 import World, STEP
from training.run192 import write
from training.opportunity192 import physical_probe

# Missing immutable layer volumes in MiB, excluding provisioned data and common runtime.
# Synthetic sensitivities, not aliases for the footprint on disk.
LAYERS=np.array([24,62,48,176,43,35,68,56,114,173,49,44,268,128,63,233,45,71,81,92,64,174],float)
def config(s,mbps):
    if not mbps:return None
    if (LAYERS>s.disk[:M]).any():raise ValueError('inconsistent inventory')
    return LAYERS*8.388608,np.full(s.n,mbps,dtype=float)

def study(index,folder,steps=24):
    rows={}
    s=replace(draw('physics',index),sessions=True)
    tape=s.exogenous(steps*STEP)
    for mbps in (0,100,1000):
        for mode in ('keep','flat','joint'):
            tag=f'{mode}_{mbps}'
            start=time.perf_counter()
            with World(s,steps*STEP,tape=tape,management=config(s,mbps)) as w:
                xs=[];changed=[]
                for i in range(steps):
                    if i==0 or mode!='keep':
                        x=physical_probe(w,mode if i else 'flat',0)
                    xs.append(x)
                    changed.append(int(np.count_nonzero(x!=w.previous)))
                    w.advance(x)
                result=w.summary()
                if mode=='keep' and any(p[0] for p in w.pulls[1:]):raise ArithmeticError('re-pull')
                result.update(elapsed=time.perf_counter()-start,changes=sum(d>0 for d in changed[1:]),
                       later_pulls=sum(p[0] for p in w.pulls[1:]),
                       after_initial=sum(d[-1] for d in w.exposure[1:])/max(1,result['requests']))
                rows[tag]=result
                np.savez_compressed(folder/f'{index}_{tag}.npz',x=xs,records=w.out,exposure=w.exposure,
                      pulls=w.pulls,history=w.history,hist=w.hist,resources=w.resources_sum)
    if len(set(r['hash'] for r in rows.values()))!=1:raise ArithmeticError('input mismatch')
    write(folder/f'{index}.json',rows)
    print(index,'cold',flush=True)
    return []
