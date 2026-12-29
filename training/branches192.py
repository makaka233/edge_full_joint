"""Matched causal probes at fixed opportunities. Never used by the learner."""
from dataclasses import replace
import json
import numpy as np
from simulation.catalog192 import draw
from simulation.world192 import World, STEP
from training.opportunity192 import physical_probe
from training.management192 import config
from training.run192 import write

ARMS=('joint','separable','class','flat','last','compute')
WHEN=(2,5,8,11)
def matched(index,folder,planned=False):
    s=replace(draw('physics',index),sessions=True)
    if planned:
        from simulation.catalog192 import provision
        s=provision(s)
    rows=[];out={};xs=[]
    with World(s,STEP*12,management=config(s,100)) as main:
        for step in range(12):
            x=physical_probe(main,'joint' if step else 'flat',0)
            xs.append(x)
            if step in WHEN:
                row={};digest=set()
                for mode in ARMS:
                    with main.branch(main.t+STEP) as w:
                        y=physical_probe(w,mode,0)
                        w.advance(y)
                        rec=w.summary()
                        post=w.out[-STEP:]
                        digest.add(rec['hash'])
                        tag=f'{step}_{mode}'
                        out[tag]=y;out[tag+'_out']=post;out[tag+'_hist']=w.hist
                        out[tag+'_exposure']=w.exposure[-1]
                        out[tag+'_pairs']=w.last[1]
                        row[mode]=dict(**rec,post=post[:,3].sum()/max(post[:,0].sum(),1),
                            late=post[-1,19]-post[-1,18],post_peak=post[:,4].max(),
                            area=post[:,3].sum(),count=post[:,0].sum(),copies=y.sum())
                assert len(digest)==1
                rows.append(row)
            main.advance(x)
            if step in WHEN:
                assert main.digest[0]==row['joint']['hash']
                tst=out[f'{step}_joint_out']
                np.testing.assert_array_equal(tst[:-1],main.out[main.t-STEP:main.t-1])
                np.testing.assert_array_equal(tst[-1,[0,4,18]],main.out[main.t-1,[0,4,18]])
        np.testing.assert_array_equal(main.hist,out['11_joint_hist'])
        np.testing.assert_array_equal(main.out[-STEP:],out['11_joint_out'])
        np.savez_compressed(folder/f'{index}.npz',**out,x=xs,main=main.out,history=main.history,
                            pulls=main.pulls,exposure=main.exposure)
        write(folder/f'{index}.json',dict(rows=rows,trunk=main.summary(),nominal=s.rates))
    return []

def contrast(folder):
    raw=[json.loads(f.read_text())['rows'] for f in sorted(folder.glob('[0-9]*.json'))]
    def tab(a,m):return np.array([[r[a][m] for r in x] for x in raw])
    res={}
    for a in ARMS[1:]:
        ok=np.logical_and.reduce([(tab(k,'backlog')<=10000)&(tab(k,'late')<=900) for k in (a,'joint')])
        gain=1-tab('joint','area')/tab(a,'area')
        def paired(sel):
            good=sel.any(1)
            if not good.any():return None
            sums=[(sel*tab(k,'area')).sum(1)[good] for k in (a,'joint')]
            rel=1-sums[1]/sums[0]
            return dict(n=len(rel),systems_won=int((rel>0).sum()),windows=int(sel.sum()),
                median=np.median(rel),median_window=np.median(gain[sel]),
                weighted=[v.sum()/tab(a,'count')[sel].sum() for v in sums])
        light=np.logical_and.reduce([(tab(k,'post_peak')<=20)&(tab(k,'late')<=900) for k in (a,'joint')])
        res[a]=dict(all=paired(np.ones_like(ok)),common=paired(ok),four=paired(ok.all(1)[:,None]&ok),light=paired(light),
                    severe=[(tab(k,'post_peak')>10000).sum() for k in (a,'joint')])
    write(folder/'contrast.json',res)
    print(res,flush=True)
