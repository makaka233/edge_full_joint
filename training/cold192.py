"""Registered cold-start diagnostic. No policy learning and no access to any future demand."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
import json, time
import numpy as np
import torch
from simulation.catalog192 import draw,provision,key,AP
from simulation.world192 import OUT,STEP
from training.validate192 import get
from training.learn192 import rollout
from training.run192 import start,write

LABELS=('original','average','totals','roster')

def empirical(src):
    requests=[]; users=[]; seen=set()
    for line in (OUT/src/'episodes.jsonl').read_text('utf8').splitlines():
        row=json.loads(line)
        if row['arm']!=0:continue
        i=row['index']
        if i in seen or row['split']!='fit':raise ValueError('training source')
        seen.add(i)
        with np.load(OUT/src/f"e{row['update']:05d}_{i}_0.npz") as d:
            requests.append(d['history'][:STEP].sum((0,1)))
        users.append(draw('fit',i).sources.sum(0))
    if len(seen)!=96:raise ValueError('unexpected number of training systems')
    return np.mean(requests,0)/(STEP*900),np.sum(requests,0)/np.sum(users,0)/(STEP*900)

def estimate_from(registered,mean,percap):
    uniform=lambda v:np.tile(v/AP,(AP,1))
    return dict(original=None,average=uniform(mean),totals=uniform(registered.sum(0)*percap),
                roster=registered*percap)

class First:
    def __init__(self,base,cold):
        self.base=base;self.cold=cold
    def __call__(self,h,len_):
        if h.shape[1]==0 and self.cold is not None:
            return torch.from_numpy(self.cold)[None]
        return self.base(h,len_)

def audit(e):
    a=e.tape
    y=a['history'][:STEP].sum(0)
    p=a['rates'][0]*STEP*900.
    n=e.row['nodes']
    cpu=a['measured'][0,:n]
    return dict(total=e.row['total'],requests=e.row['requests'],hash=e.row['hash'],
        delay=e.row['delay'],backlog=e.row['backlog'],p999=e.row['p999'],
        first_area=a['exposure'][0].sum(),first_n=y.sum(),cpu_over=int((cpu>1).sum()),
        peak_cpu=cpu.max(),first_backlog=a['frames'][:STEP,4].max(),
        local=np.abs(p-y).sum(),business=np.abs((p-y).sum(0)).sum())

def group(records):
    out={}
    for label in LABELS:
        data=[r[label] for r in records]
        s=lambda k:sum(row[k] for row in data)
        out[label]=dict(delay=s('total')/s('requests'),requests=s('requests'),
            median=np.median([z['delay'] for z in data]),
            first=s('first_area')/s('first_n'),over_nodes=s('cpu_over'),
            severe=sum(int(z['backlog']>10000) for z in data),
            wins=[sum(int(r[label]['total']<r[t]['total']) for r in records) for t in LABELS],
            wape_business=s('business')/s('first_n'),wape_local=s('local')/s('first_n'))
    return out

def main(argv):
    p=argparse.ArgumentParser()
    p.add_argument('--run',required=True)
    p.add_argument('--workers',type=int,default=2)
    args=p.parse_args(argv)
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    start_t=time.perf_counter()
    src='h2_signed'
    a,f,r,factor,sha=get(src,48,'base')
    mean,percap=empirical(src)
    folder=start(args)
    write(folder/'inputs.json',dict(mean=mean,percap=percap,sha=sha,labels=LABELS))
    def case(i):
        s=provision(draw('dev',i))
        estimates=estimate_from(s.sources,mean,percap)
        tape=s.exogenous(STEP*12)
        opts=SimpleNamespace(seed=key('dev',i,'eval'),steps=12,factor=factor)
        record={}
        for name in LABELS:
            e=rollout(s,tape,a,First(f,estimates[name]),r,None,0,opts)
            if name=='original' and i<12:
                d=OUT/'h2_dev'
                ref=json.loads((d/f'{i}.json').read_text('utf8'))['h2_signed-48-base'][0]
                for k in ('hash','requests','total','backlog','delay'):
                    if e.row[k]!=ref[k]:raise ArithmeticError((i,k))
                with np.load(d/f'{i}_h2_signed-48-base_0.npz') as prev:
                    for k in ('x','paths','frames','rates','offered','exposure'):
                        np.testing.assert_array_equal(e.tape[k],prev[k])
            record[name]=audit(e)
            np.savez_compressed(folder/f'{i}_{name}.npz',**e.tape)
        if len({(j['hash'],j['requests']) for j in record.values()})!=1:raise ArithmeticError('external')
        write(folder/f'{i}.json',record)
        return record
    results={}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for first in (0,60):
            records=list(pool.map(case,range(first,first+12)))
            results[first]=group(records)
            print(first,[(k,round(float(z['delay']),3),z['severe'],z['wins']) for k,z in results[first].items()],flush=True)
    write(folder/'summary.json',dict(wall=time.perf_counter()-start_t,groups=results))
