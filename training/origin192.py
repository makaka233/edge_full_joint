"""Frozen H6 first-deployment, four-factor, two-key physical replay."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from itertools import product
import json
from math import comb
from pathlib import Path
import time

import numpy as np
import torch
from simulation.catalog192 import draw, provision, key
from simulation.world192 import World, OUT, STEP
from training import ensemble192 as ens
from training.management192 import config
from training.run192 import start, write

U=(512,640)
FACTORS='AFRM'
ARMS=list(product((0,1),repeat=4))
SAMPLES=([*range(12),*range(24,36)],list(range(19287000,19287024)))


def decompose(y):
    """Last axis follows ARMS. Exact four player Shapley values."""
    y=np.asarray(y,float)
    if y.shape[-1]!=16 or not np.isfinite(y).all():
        raise ValueError('factor data')
    contrasts=[];values=[]
    for i in range(4):
        l=[j for j,v in enumerate(ARMS) if not v[i]]
        diff=y[...,np.add(l,1<<(3-i))]-y[...,l]
        contrasts.append(diff)
        values.append(diff@np.array([.25/comb(3,sum(ARMS[j])) for j in l]))
    values=np.stack(values,-1)
    np.testing.assert_allclose(values.sum(-1),y[...,-1]-y[...,0],rtol=1e-11,atol=1e-8)
    return values,np.stack(contrasts,-2)


@torch.no_grad()
def one(split,index,models,out):
    s=provision(draw(split,index))
    org=key(split,index,'eval')
    results=[];records={}
    with World(s,12*STEP,management=config(s,100.)) as w:
        rates=[ens.estimate(v[0][1],w.history[:0]).double().numpy() for v in models]
        mixtures={(i,j):ens.integrate(split,index,models[j][0][3],rates[i].sum(0))
                  for i,j in product((0,1),repeat=2)}
        history=None
        for k,seed in enumerate((key(split,index,('actor',org,0,0)),key(split,index,'origin-repeat'))):
            for j,(a,f,r,m) in enumerate(ARMS):
                mass,ids=mixtures[f,m]
                tr,_=ens.policy(w,models[a][0][0],models[r][0][2],rates[f],
                        np.random.default_rng(seed),mass)
                tag=f'k{k}_{j:02d}'
                if split=='dev' and not k and j in (0,15):
                    u=U[a]
                    folder=OUT/f'h6_dev_{0 if index<12 else 24}_{u}'
                    name=f'h6_joint-{u}-base'
                    if models[a][1]!=json.loads((folder/'sources.json').read_bytes())[name]:
                        raise ValueError('checkpoint mismatch')
                    with np.load(folder/f'{index}_{name}_0.npz',allow_pickle=False) as v:
                        for ref,actual in ((v['x'][0],tr.x),(v['market'],mass),
                                (v['paths'][:v['count'][0]],tr.ids),(v['logp'][:v['count'][0]],tr.logp)):
                            np.testing.assert_array_equal(ref,actual)
                        reference=v['history'][:STEP]
                with w.branch(STEP) as c:
                    c.advance(tr.x)
                    np.testing.assert_array_equal(tr.x,c.previous)
                    if history is None:
                        history=c.history.copy()
                        if split=='dev':
                            np.testing.assert_array_equal(reference,history)
                    np.testing.assert_array_equal(c.history,history)
                    row=c.summary()
                    row.update(arm=j,repeat=k,copies=int(tr.x.sum()),seed=seed,levels=ARMS[j])
                    results.append(row)
                    for label,v in (('x',tr.x),('paths',tr.ids),('lp',tr.logp),
                            ('ledger',c.out),('usage',c.resources_sum),('ids',ids),('mass',mass)):
                        records[tag+'_'+label]=v
        if len(set((x['hash'],x['requests']) for x in results))!=1:
            raise ValueError('unmatched requests')
    np.savez_compressed(out/f'{index}.npz',history=history,rates=rates,**records)
    write(out/f'{index}.json',results)
    print('checked',split,index,flush=True)
    return results


def report(rows):
    n=np.array([z[0]['requests'] for z in rows])
    def get(k):
        return np.array([[x[k] for x in z] for z in rows]).reshape(len(n),2,16)
    cost=get('total')
    v,e=decompose(cost/n[:,None,None])
    ix=np.random.default_rng(19287078).integers(0,len(n),(4000,len(n)))
    boot=(v.mean(1)[ix]*n[ix,None]).sum(1)/n[ix].sum(1,keepdims=True)
    ci=np.quantile(boot,[.025,.975],axis=0)
    mean=np.average(v,weights=n,axis=0)
    signs=np.all(np.sign(mean)==np.sign(ci[0]),axis=0)&(ci[0]*ci[1]>0)
    return dict(requests=n.sum(),factors=FACTORS,delay=cost.sum(0)/n.sum(),
        severe=(get('backlog')>10000).sum(0),drains=(get('elapsed_physical')>8100).sum(0),
        by_seed=mean,average=mean.mean(0),interval=ci,consistent=signs,
        effects=np.average(e,weights=n,axis=0),more_cost=(v>0).sum(0))


def main(argv):
    p=argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument('--run',required=True)
    p.add_argument('--workers',type=int,choices=(1,2),default=2)
    args=p.parse_args(argv)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    models=[ens.frozen('h6_joint',u) for u in U]
    meta=json.loads((OUT/'h6_joint'/'run.json').read_bytes())
    out=start(args)
    info=json.loads((out/'run.json').read_bytes())
    if info['dll']!=meta['dll'] or any(info['hashes'].get(k)!=v for k,v in meta['hashes'].items()):
        raise ValueError('source')
    path=Path('research/REBUILD192/ORIGIN.md')
    write(out/'design.json',dict(checkpoints=[v[1] for v in models],protocol=sha256(path.read_bytes()).hexdigest(),
        systems=SAMPLES,factors=FACTORS,arms=ARMS,updates=U))
    t=time.perf_counter()
    data={}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for split,indices in zip(('dev','audit'),SAMPLES):
            runs=[pool.submit(one,split,i,models,out) for i in indices]
            data[split]=report([f.result() for f in runs])
            write(out/(split+'.json'),data[split])
    write(out/'summary.json',dict(seconds=time.perf_counter()-t,results=data))
