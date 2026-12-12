"""Post-hoc zero-GS diagnostic of frozen deterministic D, no T or new physics."""
import argparse
from pathlib import Path
import json
import numpy as np
import torch
from .experiment import sim,network,ROOT,KEY,N,mask,write
from .audit import decode,readlines


@torch.no_grad()
def probe(root,seed):
    folder=root/str(seed)
    rows=readlines(folder/'learned.jsonl')
    dem=sim.FormalDemand(sim.make_plan(KEY[seed],'variable',training_steps=N),KEY[seed])
    early,d,_,_,_,sha=network(seed)
    assert sha==json.loads((folder/'identity.json').read_text())['checkpoint_manifest']
    records=[]
    for t,row in enumerate(rows):
        old=np.zeros((28,32),bool) if t==0 else decode(rows[t-1]['layout'])
        rec=dict(gs=t,installed=row['layout'],command=row['action'])
        for label,net in [('initial',early),('late',d)]:
            trace=[mask(old)]
            for j in range(12):
                out=sim.decode_scores_original(net(sim.placement_features(decode(trace[-1]),dem)).numpy())
                trace.append(mask(out))
            if label=='late':
                assert row['info']['candidate']==trace[1]
            cycle=next((n for n in range(1,5) if trace[-8:-n]==trace[-8+n:]),None)
            rec[label]=dict(period=cycle,first_returns=trace[0]==trace[2] and trace[0]!=trace[1],
                adjacent=int(np.sum(decode(trace[-1])!=decode(trace[-2]))))
        records.append(rec)
        dem.advance()
    layouts=np.stack([decode(x['layout']) for x in rows])
    stats={}
    for gap in (1,2,3,4):
        delta=(layouts[gap:]!=layouts[:-gap]).sum((1,2))
        stats[gap]=dict(equal=int((delta==0).sum()),mean_changes=float(delta.mean()))
    for label in ('initial','late'):
        stats[label]=dict(fixed=sum(x[label]['period']==1 for x in records),
            period2=sum(x[label]['period']==2 for x in records),
            first_returns=sum(x[label]['first_returns'] for x in records),
            mean_changes=float(np.mean([x[label]['adjacent'] for x in records])))
    print(seed,stats)
    return dict(seed=seed,stats=stats,records=records)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=ROOT)
    a=p.parse_args()
    if not __debug__:
        p.error('Enable assertions')
    torch.set_num_threads(1)
    for model in KEY:
        write(a.root/str(model)/'cycle.json',probe(a.root,model))
