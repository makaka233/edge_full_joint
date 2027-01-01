"""Extra read-only physical interpretation of a completed 205 panel."""
import json,sys
import numpy as np
from simulation.build205 import ROOT

def diagnose(label):
    d=ROOT/label
    panel=json.loads((d/'audit.json').read_text())
    rows=[]
    for seed in panel['run']['config']['seeds']:
        with np.load(d/f'{seed}_world.npz') as raw:w=dict(raw)
        ram,ssd=w['ram'],w['ssd']
        off=w['offset']
        idx=off[:-1]
        cuts=np.array([l+np.argmin(w['data'][l:u-1])+1 for l,u in zip(idx,off[1:])])
        n=len(ram)
        for method in panel['methods']:
            with np.load(d/f'{seed}_{method}.npz') as bank:
                target=bank['target'][[0,8]].astype(bool)
                ref=bank['refs'][7]>0
                arrivals=bank['stats'][[7,15],:,0]
                biz=bank['stats'][-1]
                arrivals[1]-=arrivals[0]
            count=biz[:,0]
            u=target.copy()
            u[1]|=ref
            freeR=ram-w['r']@u
            freeS=ssd-w['s']@u
            noR=freeR[:,None,:]<w['r'][None,:,None]-1e-9
            noS=freeS[:,None,:]<w['s'][None,:,None]-1e-9
            meet=0
            for l,c,h in zip(idx,cuts,off[1:]):
                both=np.logical_and.reduce(target[:,l:c,:],1).any(1)&np.logical_and.reduce(target[:,c:h,:],1).any(1)
                meet+=arrivals[:,w['biz'][l]]@both
            mass=count.sum()
            # Expected minimum-cut interface from the measured logical volume
            # by business. A descriptive proxy, never a claim about S paths.
            cut=biz[:,10]@(w['data'][cuts-1]/np.add.reduceat(w['data'],idx))
            usable=np.logical_and.reduceat(target,idx,axis=1)
            reps=target.sum(2)
            nstage=arrivals[:,w['biz']]
            best_node=np.argmin(w['work'],axis=1)
            stage_best=np.take_along_axis(target,best_node[None,:,None],axis=2).squeeze(2)
            rows.append(dict(seed=seed,method=method,Q=mass,cut_expected=cut,cut_available=meet,
                full_2=(arrivals*(usable.sum(2)>=2)).sum(),full_4=(arrivals*(usable.sum(2)>=4)).sum(),
                stages=nstage.sum(),replicas=(nstage*reps).sum(),fast=(stage_best*nstage).sum(),
                absent=int((~u).sum()),ram_only=int((noR&~noS&~u).sum()),
                ssd_only=int((noS&~noR&~u).sum()),both=int((noS&noR&~u).sum()),
                room=int((~noR&~noS&~u).sum()),n=n))
    agg={}
    for k in panel['methods']:
        a=[r for r in rows if r['method']==k]
        def total(key):return sum(r[key] for r in a)
        agg[k]={v:total(v)/total('Q') for v in ['cut_expected','cut_available','full_2','full_4']}
        agg[k].update({v:total(v)/total('stages') for v in ('fast','replicas')})
        agg[k].update({v:total(v)/total('absent') for v in ('ram_only','ssd_only','both','room')})
        print(k,*[round(v,4) for v in agg[k].values()])
    (d/'substitution.json').write_text(json.dumps(dict(aggregate=agg,systems=rows),indent=1,allow_nan=False))

if __name__=='__main__':diagnose(sys.argv[1])
