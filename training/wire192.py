"""Frozen wire channel assay. No new deployments are fed into learning."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import torch

from simulation.catalog192 import draw, key, provision
from simulation.world192 import STEP
from training import dependence192 as dep
from training.ensemble192 import frozen, run
from training.run192 import start,write


CHANNELS=(4,6,8,10)
ARMS=dict(base=1.,units=8.,parity=256.,reverse=-256.,independent=256.)


class Wire:
    def __init__(self,net,factor):
        self.net=net
        self.factor=factor

    def __call__(self,z):
        b,c=self.net(z)
        v=c.clone()
        v[:,CHANNELS]*=self.factor
        return b,v


@torch.no_grad()
def case(index,data,out):
    s=provision(draw('audit',index))
    tape=s.exogenous(12*STEP)
    opts=SimpleNamespace(steps=12,seed=key('audit',index,'eval'))
    ref=run(s,tape,*data,None,0,opts)
    results={}
    for tag,factor in ARMS.items():
        params=(Wire(data[0],factor),*data[1:])
        mode='region' if tag=='independent' else 'base'
        row,v=dep.simulate(s,tape,params,mode,opts,out/tag)
        if tag=='base':
            for k,value in v.items():
                np.testing.assert_array_equal(ref.tape[k],value)
            if row['total']!=ref.row['total']:
                raise ArithmeticError('base drift')
        if tag=='parity':
            cold=v['x'][0].copy()
        if tag=='independent':
            np.testing.assert_array_equal(cold,v['x'][0])
        np.testing.assert_array_equal(ref.tape['history'],v['history'])
        if row['hash']!=ref.row['hash'] or row['requests']!=ref.row['requests']:
            raise ArithmeticError('exogenous mismatch')
        row['changed_bits']=(ref.tape['x']!=v['x']).sum((1,2))
        results[tag]=row
    write(out/f'{index}.json',results)
    print('checked',index,flush=True)
    return results


def panel(cases,left,right):
    n=np.array([e[left]['requests'] for e in cases])
    def stats(tag):
        v=[e[tag] for e in cases]
        a=np.array([[x['delay'],*x['cpu_wire_radio'],x['startup']] for x in v])
        np.testing.assert_allclose(a[:,1:].sum(1),a[:,0],rtol=2.e-8,atol=1.e-9)
        return a,dict(means=np.average(a,axis=0,weights=n),peak=max(x['backlog'] for x in v),
              over=sum(x['backlog']>10000 for x in v),max_drain_s=max(x['elapsed_physical']-86400 for x in v),
              long_drain=sum(x['elapsed_physical']>87300 for x in v),median=np.median(a[:,0]))
    a,aa=stats(left)
    b,bb=stats(right)
    ix=np.random.default_rng(19286667).integers(0,len(n),(4000,len(n)))
    delta=b-a
    gain=(delta[ix]*n[ix,None]).sum(1)/n[ix].sum(1,keepdims=True)
    wins=(delta>0).sum(0)
    means=bb['means']-aa['means']
    eligible=bool(all(wins[j]>len(n)/2 and means[j]>0 for j in (0,2))
            and aa['over']<=bb['over'] and aa['long_drain']<=bb['long_drain'])
    return dict(systems=len(n),requests=n.sum(),first=aa,second=bb,first_wins=wins,
        ties=(delta==0).sum(0),first_saving_s=means,paired95=np.quantile(gain,[.025,.975],axis=0),eligible=eligible)


def summary(data):
    answer={}
    for a,b in (('units','base'),('parity','base'),('reverse','base'),('parity','independent')):
        full=panel(data,a,b)
        halves=[panel(h,a,b) for h in (data[:12],data[12:])]
        answer[a+'_'+b]=dict(full=full,halves=halves,
            positive=all(v['eligible'] for v in halves) and bool(np.all(full['paired95'][0,[0,2]]>0)))
    return answer


def main(argv):
    p=argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument('--run',required=True)
    p.add_argument('--workers',type=int,choices=(1,2),default=2)
    args=p.parse_args(argv)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    from research.REBUILD192.ensemble_audit import training_sources,verify_version
    meta,_=training_sources()
    data,model_sha=frozen('h6_joint',512)
    out=start(args)
    info=json.loads((out/'run.json').read_bytes())
    proof=verify_version(meta,'h6_joint',info)
    for k in ARMS:
        (out/k).mkdir()
    indices=list(range(19286000,19286024))
    study=Path(__file__).parents[1]/'research'/'REBUILD192'/'WIRE.md'
    write(out/'design.json',dict(inputs=indices,modes=ARMS,proof=proof,checkpoint=model_sha,
        protocol=sha256(study.read_bytes()).hexdigest(),columns=['delay','cpu','wire','radio','startup']))
    t=time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows=list(pool.map(lambda i:case(i,data,out),indices))
    write(out/'summary.json',dict(seconds=time.perf_counter()-t,panels=summary(rows)))
    print('complete',len(rows),'systems',flush=True)
