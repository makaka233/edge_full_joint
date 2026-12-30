"""History support diagnostic for an audited checkpoint. No training path."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import torch

from simulation.catalog192 import provision,draw,key
from simulation.world192 import OUT,STEP
from training.admission192 import run,frozen
from training.persistlogin192 import digest
from training.run192 import start,write
from research.REBUILD192.paired_runs import require

SOURCE='ext_full_1'
SEEDS=tuple(range(19642000,19642008))
HASHES={'run.json':'2eb5b199d47cbbb5fdc2e7ae91dc29bf5ac980c643d89d369869b2afa5169226',
        'w00512.pt':'772af4fbe138d19b08b8c8c87b73e50f8f785eb67a6dff58876e72143aea71b6'}
PERIODS={'all':(0,336),'first_day':(0,12),'remaining':(12,336),'late':(84,336)}
LIMIT=11*STEP


class TrainedLength:
    def __init__(self,fore):
        self.fore=fore

    def __call__(self,history,lengths):
        require(history.ndim==4 and len(history)==1 and lengths.shape==(1,)
                and lengths.item()==history.shape[1],'padded history')
        x=history[:,-LIMIT:]
        return self.fore(x if x.is_contiguous() else x.contiguous(),lengths.clamp(max=LIMIT))


def pair_check(a,b):
    for name in ('history','opening','market','indices'):
        np.testing.assert_array_equal(a[name],b[name])
    rows=int(a['count'][:12].sum())
    for name,n in [('x',12),('count',12),('paths',rows),('logp',rows),('rates',12),('exposure',12),
                   ('frames',STEP*12),('load',12),('measured',12),('offered',12),('pulls',12)]:
        np.testing.assert_array_equal(a[name][:n],b[name][:n])


def period(row,z):
    n=row['nodes']
    costs=z['exposure']
    req=z['history'].reshape(336,STEP,32,8).sum((1,2))
    pred=z['rates'].sum(1)*7200.
    require(z['frames'][-1,23]==0 and int(req.sum())==row['requests']==z['hist'].sum(),'request closure')
    np.testing.assert_allclose(costs.sum(),row['total'],rtol=2.e-8,atol=1.e-7)
    np.testing.assert_allclose(costs.sum(1),z['frames'][:,3].reshape(336,STEP).sum(1),rtol=2.e-8,atol=1.e-7)
    results={}
    for h,(i,j) in PERIODS.items():
        y=req[i:j]
        p=pred[i:j]
        u=costs[i:j].sum(0)
        results[h]=dict(requests=y.sum(),area=u.sum(),cpu=u[:n].sum(),wire=u[n:-33].sum(),
                        radio=u[-33:-1].sum(),startup=u[-1],actual=y.sum(0),prediction=p.sum(0),
                        absolute=np.abs(p-y).sum(0),peak=z['frames'][i*STEP:j*STEP,4].max())
    return results


def one(index,model,out):
    s=provision(draw('audit',index))
    ext=s.exogenous(336*STEP)
    args=SimpleNamespace(seed=key('audit',index,'eval'),steps=336)
    rows=[]
    actor,forecast,*rest=model
    ref=None
    for k,pred in enumerate((forecast,TrainedLength(forecast))):
        e=run(s,ext,actor,pred,*rest,None,0,args)
        z=e.tape
        if ref is not None:
            pair_check(ref,z)
        else:
            ref=z
        path=out/f'{index}_{k}.npz'
        np.savez_compressed(path,**z)
        rows.append(dict(mode=('native','restricted')[k],row=e.row,sha=digest(path),period=period(e.row,z)))
    require(rows[0]['row']['hash']==rows[1]['row']['hash'],'external hash')
    write(out/f'{index}.json',rows)
    print(index,[r['row']['delay'] for r in rows],flush=True)
    return rows


def summarize(rows):
    require(tuple(r[0]['row']['index'] for r in rows)==SEEDS and
            all([a['mode'] for a in r]==['native','restricted'] and
                r[0]['row']['index']==r[1]['row']['index'] for r in rows),'system order')
    def arr(k):
        return np.array([[a['row'][k] for a in r] for r in rows])
    risk=(arr('backlog')>10000).sum(0)
    long=(arr('elapsed_physical')>336*7200+900).sum(0)
    ix=np.random.default_rng(19299814).integers(len(rows),size=(10000,len(rows)))
    report={}
    for key in PERIODS:
        def data(k):
            return np.array([[a['period'][key][k] for a in r] for r in rows])
        raw=data('area')
        np.testing.assert_array_equal(*data('actual').swapaxes(0,1))
        n=data('requests').sum(0)
        require(n.min()>0 and raw.min()>0,'empty panel')
        def saving(x):
            return 1-x[...,1]/x[...,0]
        total=raw.sum(0)
        report[key]=dict(requests=n,seconds=total/n,gain=saving(total),
            ci=np.quantile(saving(raw[ix].sum(1)),[.025,.975]),
            leave_one=saving(total-raw),wins=int((raw[:,0]>raw[:,1]).sum()),
            ratio=data('prediction').sum((0,2))/n,by_service=data('prediction').sum(0)/data('actual').sum(0),
            wape=data('absolute').sum((0,2))/n,
            **{k:data(k).sum(0)/n for k in ('cpu','wire','radio','startup')})
    all_period=report['all']
    wape=report['late']['wape']
    passes=bool(all_period['gain']>=.1 and all_period['ci'][0]>0 and
            all_period['leave_one'].min()>0 and all_period['wins']>=5 and risk[1]<=risk[0]
            and long[1]<=long[0] and wape[1]<wape[0])
    return dict(supported=passes,severe=risk,long_drain=long,periods=report)


def main(argv):
    cli=argparse.ArgumentParser(allow_abbrev=False)
    cli.add_argument('--run',required=True)
    cli.add_argument('--workers',type=int,choices=(1,2),required=True)
    args=cli.parse_args(argv)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    folder=OUT/SOURCE
    require(all(digest(folder/f)==h for f,h in HASHES.items()),'wrong source')
    model,stamp=frozen(SOURCE,512)
    require(stamp==HASHES['w00512.pt'],'weights')
    out=start(args)
    now=json.loads((out/'run.json').read_bytes())
    old=json.loads((folder/'run.json').read_bytes())
    require(now['dll']==old['dll'] and all(now['hashes'].get(k)==v for k,v in old['hashes'].items())
        and now['hashes']['dayshift192.py']==digest(Path(__file__)),'source mismatch')
    write(out/'design.json',dict(source=SOURCE,inputs=HASHES,periods=PERIODS,systems=SEEDS,
          modes=['native','restricted'],protocol=digest(Path('research/REBUILD192/LENGTH.md'))))
    tick=time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows=list(pool.map(lambda i:one(i,model,out),SEEDS))
    result=summarize(rows)
    write(out/'summary.json',dict(seconds=time.perf_counter()-tick,**result))
    print('complete',result['supported'],result['periods']['all']['seconds'],flush=True)
