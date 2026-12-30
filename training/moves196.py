"""Before-arrival, matched legal interventions for the two development controls."""
import numpy as np
from simulation.world195 import validate
from training.controls196 import control


def changes(s):
    mem,ssd=np.asarray(s['memory']),np.asarray(s['storage'])
    rates=np.repeat(s['rates'],list(map(len,s['chains'])))
    solo=np.asarray(s['work'])/np.minimum(np.asarray(s['parallelism'])[:,None],s['capacity'])
    for label in ('adjacent','identity'):
        equal=label=='identity'
        x=control(s,'r1' if equal else 'old',rank=equal)
        count=x.sum(1)
        cpu=solo*(rates/count)[:,None]
        avail_mem=s['ram']-mem@x
        avail_disk=s['ssd']-ssd@x
        if equal:
            pairs=[(i,j) for i in range(len(mem)) for j in range(i+1,len(mem))
                   if (mem[i],ssd[i])==(mem[j],ssd[j])]
        else:
            pairs=[(i,j) for chain in s['chains'] for i,j in zip(chain,chain[1:])]
        best=None
        found=0
        for i,j in pairs:
            for a in np.flatnonzero((x[i]==1)&(x[j]==int(not equal))):
                for b in np.flatnonzero((x[i]==0)&(x[j]==int(equal))):
                    if not equal and (avail_mem[b]<mem[i]+mem[j] or avail_disk[b]<ssd[i]+ssd[j]):
                        continue
                    found+=1
                    gain=cpu[i,a]-cpu[i,b]+(cpu[j,a]-cpu[j,b])*(-1 if equal else 1)
                    if best is None or gain>best[0]:
                        best=(gain,i,j,int(a),int(b))
        if not found:
            raise ValueError(f"{label} no legal pair at {s['seed']}")
        gain,i,j,a,b=best
        meta=dict(score=float(gain),count=found,stages=[i,j],hosts=[a,b])
        for flag in (('00','11') if equal else ('00','10','01','11')):
            y=x.copy()
            if flag[0]=='1':
                y[i,[a,b]]=y[i,[b,a]]
            if flag[1]=='1':
                y[j,[a,b]]=y[j,[b,a]]
            np.testing.assert_array_equal(count,y.sum(1))
            if equal:
                for resource in (mem,ssd):
                    np.testing.assert_array_equal(resource@x,resource@y)
            yield label+'_'+flag,validate(s,y),meta
