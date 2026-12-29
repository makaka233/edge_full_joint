"""Cross-system population information and uncertainty, evaluation only."""
import argparse
import copy
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import time
from types import SimpleNamespace

import numpy as np
import torch

from simulation.catalog192 import draw, provision, key
from simulation.world192 import OUT, STEP
from training.cold192 import First, estimate_from, audit, LABELS
from training.learn192 import rollout
from training.run192 import start, write
from training.validate192 import get

MODES=LABELS+('spread','roster_spread')
TESTS=[('original','average'),('average','totals'),('totals','roster'),
       ('average','spread'),('roster','roster_spread')]
U=1000
BEGIN=19281000


def training_stats(path):
    seen=set()
    history=[]
    population=[]
    fingerprint=hashlib.sha256()
    with (path/'episodes.jsonl').open('rb') as log:
        for t in range(1,U+1):
            for pair in range(2):
                ix=key('fit',192941,('estate',t,pair))
                if ix in seen:raise ValueError('duplicate')
                seen.add(ix)
                for arm in (0,1):
                    raw=log.readline()
                    fingerprint.update(raw)
                    j=json.loads(raw)
                    if (j['update'],j['split'],j['index'],j['arm'])!=(t,'fit',ix,arm):
                        raise ValueError('inconsistent training prefix')
                with np.load(path/f'e{t:05d}_{ix}_0.npz',allow_pickle=False) as d:
                    counts=d['history'][:STEP].sum((0,1))
                    fingerprint.update(counts.tobytes())
                population.append(draw('fit',ix).sources.sum(0))
                history.append(counts)
    y=np.stack(history)/(900*STEP)
    units=np.sum(population,0)
    if len(y)!=2000 or not (units>0).all():raise ValueError('training data')
    totals=y.sum(1)
    return dict(mean=y.mean(0),percap=y.sum(0)/units,multiple=totals/totals.mean(),
                training_sha=fingerprint.hexdigest())


def spread(table, multipliers):
    grid=np.linspace(0.,1.,table.shape[-1])
    odds=grid/np.maximum(1-grid,1./(table.shape[-1]-1))
    scaled=multipliers[:,None]*odds
    result=np.stack([np.interp(scaled/(1+scaled),grid,row).mean(0) for row in table])
    result[:,-1]=table[:,-1]
    return np.ascontiguousarray(result)


def compare(records,seed):
    out={}
    for k in MODES:
        r=[e[k] for e in records]
        out[k]=dict(requests=sum(a['requests'] for a in r),
              delay=sum(a['total'] for a in r)/sum(a['requests'] for a in r),
              median=np.median([a['delay'] for a in r]),
              severe=sum(a['backlog']>10000 for a in r),
              error=sum(a['business'] for a in r)/sum(a['first_n'] for a in r),
              max_drain=max(a['elapsed_physical']-STEP*900 for a in r))
    contrasts={}
    idx=np.random.default_rng(seed).integers(0,len(records),size=(4000,len(records)))
    for a,b in TESTS:
        x,y=(np.array([j[k]['total'] for j in records]) for k in (a,b))
        gain=1-y[idx].sum(1)/x[idx].sum(1)
        contrasts[a+'_'+b]=dict(wins=int((y<x).sum()),equal=int((y==x).sum()),
            gain=1-y.sum()/x.sum(),paired95=np.quantile(gain,[.025,.975]),
            median_pair=np.median(1-y/x))
    return dict(groups=out,contrasts=contrasts)


def main(argv):
    p=argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument('--run',required=True)
    p.add_argument('--source',choices=['h3_duration','h5_exposure'],required=True)
    p.add_argument('--workers',type=int,default=1)
    a=p.parse_args(argv)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    actor,fore,resp,factor,digest=get(a.source,U,'base',snapshot=True)
    if factor:raise ValueError('unexpected controller')
    folder=start(a)
    begin=time.perf_counter()
    stats=training_stats(OUT/a.source)
    write(folder/'inputs.json',dict(**stats,model=digest,step=U,first=BEGIN))
    rw=copy.deepcopy(resp)
    rw.table=spread(resp.table,stats['multiple'])
    def one(i):
        s=provision(draw('audit',i))
        public=estimate_from(s.sources,stats['mean'],stats['percap'])
        public.update(spread=public['average'],roster_spread=public['roster'])
        tape=s.exogenous(STEP)
        opt=SimpleNamespace(seed=key('audit',i,'eval'),steps=1,factor=False)
        result={}
        for name in MODES:
            e=rollout(s,tape,actor,First(fore,public[name]),rw if name.endswith('spread') else resp,
                      None,0,opt)
            result[name]=dict(**e.row,**{k:v for k,v in audit(e).items() if k not in e.row})
            np.savez_compressed(folder/f'{i}_{name}.npz',**e.tape)
        if len({(r['hash'],r['requests']) for r in result.values()})!=1:raise ValueError('external')
        write(folder/f'{i}.json',result)
        return result
    summary=[]
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        for first in (BEGIN,BEGIN+64):
            records=list(ex.map(one,range(first,first+64)))
            panel=compare(records,first)
            print(first,{k:(round(v['delay'],3),v['severe']) for k,v in panel['groups'].items()},flush=True)
            summary.append(panel)
    write(folder/'summary.json',dict(wall=time.perf_counter()-begin,panels=summary))
