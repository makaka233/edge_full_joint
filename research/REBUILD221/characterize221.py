"""Stratified system audit. Use from root as python -m research.REBUILD221.characterize221."""
import numpy as np
import json
from simulation.world221 import generate
from simulation.build221 import ROOT
from comparison.placements221 import witness
from comparison.revision221 import revise
from simulation.env221 import check


def audit(seed):
    w=generate(seed,20+(seed-2211000)%31,8+(seed-2211000)//31)
    stage=(w.size[:,None]<=w.capacity).all(2)
    sizes=np.add.reduceat(w.size,w.off[:-1],axis=0)
    whole=(sizes[:,None]<=w.capacity).all(2)
    separate=np.minimum.reduceat(stage,w.off[:-1],axis=0)
    feasible=whole[:,None]&whole[None]
    feasible[np.arange(w.s),np.arange(w.s)]=False
    both=sizes[:,None,None]+sizes[None,:,None]
    no_ram=both[:,:,:,0]>w.capacity[:,0]
    no_disk=both[:,:,:,1]>w.capacity[:,1]
    st=w.stage
    light=(~w.ref)&(w.z<.25)
    wire=np.add.reduceat(w.spec[:,1],w.off[:-1])*w.base*.000768/12
    wt=w.rate*w.m*w.pop
    y,f=witness(w)
    check(w,y,True)
    grid=json.loads((ROOT/f'GridB_{seed}_Obalance.json').read_text())
    per=np.asarray(grid['by_service'])
    assert per.shape==(w.s,10)
    metrics=dict(seed=seed,n=w.n,s=w.s,k=w.k,dim=w.n*w.k,users=w.m,
                 whole_none=(~whole.any(0)).sum(),pair_count=feasible.sum(),
                 ram_only=(feasible&no_ram&~no_disk).sum(),disk_only=(feasible&~no_ram&no_disk).sum(),
                 pair_block=(feasible&(no_ram|no_disk)).sum(),q=per[:,0].sum(),
                 delay=per[:,1].sum(),work_actual=per[:,7].sum(),logical_actual=per[:,5].sum(),
                 l_s=light.sum(),l_k=light[st].sum(),l_q=per[light,0].sum(),
                 l_delay=per[light,1].sum(),l_work=per[light,7].sum(),l_wire=per[light,5].sum(),
                 perstage_fit_whole_fail=per[(((~whole)&separate).any(1)),0].sum(),
                 some_not_whole=per[(~whole).any(1),0].sum(),
                 ram=sizes[:,0].sum(),disk=sizes[:,1].sum(),l_ram=sizes[light,0].sum(),
                 l_disk=sizes[light,1].sum(),load=wt@w.work,supply=.9*w.rated.sum(),
                 intensity=wt.sum(),inter=wt@wire,ingress=wt@(w.base*.000768),
                 count_ram8=(w.stock[:,0]==8).sum(),count_ram32=(w.stock[:,0]>=32).sum(),
                 count_ssd64=(w.stock[:,1]==64).sum(),count_ssd256=(w.stock[:,1]>=256).sum())
    revise(w,'reference')
    x,split=witness(w)
    check(w,x,True)
    q=w.pop*w.rate*w.m
    metrics.update(new_load=q@w.work,new_supply=.9*w.rated.sum(),
                   new_intensity=q.sum(),new_ingress=q@(w.base*.000768),new_inter=q@wire,
                   new_stress=q@w.work/(.9*w.rated.sum()),
                   inherited_g_max=max(((q*w.work)@split)/(.9*w.rated)))
    return {k:float(z) for k,z in metrics.items()}


if __name__=='__main__':
    with (ROOT/'capacity.jsonl').open('x') as log:
        for seed in range(2211000,2211403):
            print(json.dumps(audit(seed)),file=log,flush=True)
