"""Read-only checkpoint evaluations with freshly generated exogenous tapes.

There is no optimizer, no training entry point and no write to source runs.
"""
import argparse, json, time, hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from training.learn192 import rollout
from training.agent192 import Actor,ContextActor,Forecast,Response,work_readout
from simulation.world192 import OUT,STEP
from simulation.catalog192 import draw,provision,key
from training.run192 import start,write

class Modifier(torch.nn.Module):
    def __init__(self,net,mode):
        super().__init__()
        self.net=net;self.mode=mode
    def forward(self,x):
        b,c=self.net(x)
        if self.mode=='sharp':
            c=c.clone();c[3:]*=4
        if self.mode=='node':
            b=b.clone();b[:-1]=0.
        return b,c

def get(src,step,mode,*,snapshot=False):
    if not src.isidentifier():raise ValueError('run identifier')
    folder=OUT/src
    meta=json.loads((folder/'run.json').read_text('utf8'))
    if not (folder/'summary.json').exists():
        if not snapshot:raise ValueError('source incomplete')
        # A checkpoint is published by atomic rename before committing the
        # corresponding update row. Do not accept a partial or pending step.
        with (folder/'updates.jsonl').open('rb') as fh:
            for expected in range(1,step+1):
                line=fh.readline()
                if not line.endswith(b'\n') or json.loads(line)['update']!=expected:
                    raise ValueError('uncommitted update')
    def weights(k):
        data=torch.load(folder/f'w{k:05d}.pt',weights_only=True,map_location='cpu')
        if data['update']!=k or data['seed']!=int(meta['argv'][meta['argv'].index('--seed')+1]):
            raise ValueError('checkpoint/run mismatch')
        return data
    state=weights(step)
    context='--context' in meta['argv']
    if context and mode in ('sharp','unit','work'):raise ValueError('unsupported response modification')
    actor=ContextActor() if context else Actor()
    fore=Forecast();resp=Response()
    resp.extend='--extend' in meta['argv']
    resp.scale='--scale' in meta['argv']
    if '--counts' in meta['argv']:
        from training.demand192 import Demand
        fore=Demand()
    actor.load_state_dict((weights(0) if mode=='reset' else state)['actor'])
    fore.load_state_dict(state['forecast'])
    if mode!='zero':
        for k,v in state['response'].items():setattr(resp,k,v.numpy())
    if mode=='unit' or '--unit' in meta['argv']:resp.unit=True
    if mode=='work':
        if '--work' in meta['argv']:raise ValueError('work response already active')
        resp.table=work_readout(resp.table)
    return (Modifier(actor,mode).eval(),fore.eval(),resp,'renew' if '--renew' in meta['argv'] else ('--factor' in meta['argv']),
            hashlib.sha256((folder/f'w{step:05d}.pt').read_bytes()).hexdigest())

def main(argv):
    cli=argparse.ArgumentParser()
    cli.add_argument('--run',required=True)
    cli.add_argument('--groups',nargs='+',required=True)
    cli.add_argument('--workers',type=int,default=4)
    cli.add_argument('--steps',required=True,type=int)
    cli.add_argument('--first',type=int,required=True)
    cli.add_argument('--systems',type=int,required=True)
    cli.add_argument('--rolls',default=1,type=int)
    cli.add_argument('--snapshot',action='store_true',help='allow committed steps of an active from-scratch run')
    a=cli.parse_args(argv)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    groups={}
    for g in a.groups:
        src,u,mode=g.split(':')
        if mode not in ('base','reset','sharp','zero','node','unit','work'):raise ValueError('mode')
        groups[g.replace(':','-')]=get(src,int(u),mode,snapshot=a.snapshot)
    folder=start(a)
    write(folder/'sources.json',{g:v[-1] for g,v in groups.items()})
    before=time.perf_counter()
    def run(ix):
        s=provision(draw('dev',ix))
        tape=s.exogenous(a.steps*STEP)
        result={}
        for g,(p,f,r,factor,_) in groups.items():
            args=SimpleNamespace(seed=key('dev',ix,'eval'),steps=a.steps,factor=factor)
            result[g]=[]
            for arm in range(a.rolls):
                e=rollout(s,tape,p,f,r,None,arm,args)
                result[g].append(e.row)
                np.savez_compressed(folder/f'{ix}_{g}_{arm}.npz',**e.tape)
                del e
        assert len({row['hash'] for rr in result.values() for row in rr})==1
        write(folder/f'{ix}.json',result)
        return result
    result={}
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        rows=list(pool.map(run,range(a.first,a.first+a.systems)))
    for g in groups:
        records=[v for y in rows for v in y[g]]
        area=sum(x['total'] for x in records)
        req=sum(x['requests'] for x in records)
        result[g]=dict(requests=req,delay=area/req,median=np.median([x['delay'] for x in records]),
              peak=max(x['backlog'] for x in records),severe=sum(x['backlog']>10000 for x in records),
              copies=np.mean([x['copies'] for x in records]),cases=len(records))
        print(g,result[g],flush=True)
    write(folder/'summary.json',dict(wall=time.perf_counter()-before,results=result))
