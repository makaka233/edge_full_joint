"""Log probability movement on realized trajectories. No model fitting or simulation."""
from pathlib import Path
import argparse
import json

import numpy as np
import torch
from agents.policy187 import load
from training.run179 import read_tracks
from training.run178 import returns

ROOT=Path(__file__).resolve().parents[2]/'runs/results/REBUILD187'


@torch.no_grad()
def forward_change(net,tracks):
    return np.array([[float(net.score(i['s'],i['prev'],i['action']).sum()) -
                      float(np.sum(i['action']['logp'])) for i in branch] for branch in tracks])


def analyze(folder,row,horizons,limit):
    k=row['step']
    t=read_tracks(folder/row['trace'])
    n=row['arrivals']/4
    future,adv=returns(t)
    a=adv.sum(-1)*1.e8/n
    z=future.sum(-1)/n
    full=z[:,0]+row['inherited_age_s']/row['arrivals']
    np.testing.assert_allclose(full,row['individual'],rtol=3.e-8,atol=2.e-7)
    assert abs(np.sqrt(np.mean(a*a))-row['adv_rms'])<1.e-6
    old=load(folder/f'step_{k-1:04d}.pt')
    for h in t:
        for i in h:
            act=i['action']
            replay=old.draw(i['s'],i['seed'],i['prev'],i['sign'],record=act,categorical_seed=i['category'])
            assert np.array_equal(replay['x'],act['x'])
            np.testing.assert_allclose(replay['logp'],act['logp'],rtol=0,atol=1.e-7)
            act.update(stage_masks=replay['stage_masks'],node_masks=replay['node_masks'])
    check=forward_change(old,t)
    assert np.abs(check).max()<1.e-7
    out=dict(k=k,paths=full.tolist(),severe=row['pending_10k'],peak=row['pending_peak'],
             adv=a.tolist(),future=z.tolist(),change={})
    for h in horizons:
        if k+h-1>limit:continue
        delta=forward_change(load(folder/f'step_{k-1+h:04d}.pt'),t)
        bypath=delta.sum(1)
        gain=float(bypath[full.argmin()]-bypath[full.argmax()])
        correct=np.sign(a*delta)<0
        out['change'][str(h)]=dict(ll=delta.tolist(),winner_gap=gain,
            lower_surrogate=bool(np.sum(a*delta)<0),aligned=int(correct.sum()),
            comparable=int((a!=0).sum()),cost_surrogate=float(np.sum(a*delta)/4))
    return out


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--sources',nargs='+',required=True,choices=['G1','G2','T1','T2'])
    parser.add_argument('--limit',type=int,required=True)
    args=parser.parse_args()
    torch.set_num_threads(1)
    h=[1,16,32]
    results={}
    for src in args.sources:
        folder=ROOT/src
        rows=(folder/'updates.jsonl').read_text('utf8').splitlines()[:args.limit]
        assert len(rows)==args.limit
        vals=[]
        for j,line in enumerate(rows,1):
            row=json.loads(line)
            assert row['step']==j
            vals.append(analyze(folder,row,h,args.limit))
            if j%32==0:print(src,j,flush=True)
        results[src]=vals
        for step in h:
            for key in ['all','severe']:
                data=[v['change'][str(step)] for v in vals if str(step) in v['change']
                      and (key=='all' or v['severe'])]
                if data:
                    print(src,step,key,len(data),sum(v['lower_surrogate'] for v in data),
                          sum(v['winner_gap']>0 for v in data),sum(v['aligned'] for v in data),
                          sum(v['comparable'] for v in data),
                          round(float(np.median([v['winner_gap'] for v in data])),4),flush=True)
    path=ROOT/('trajectory_audit_%04d_'%args.limit+'_'.join(args.sources)+'.json')
    with path.open('x',encoding='utf8') as f:json.dump(results,f,allow_nan=False)


if __name__=='__main__':
    main()
