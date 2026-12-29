"""Single-channel interventions on frozen H6. No training or trajectory selection."""
import argparse
import copy
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import time
from types import SimpleNamespace

import numpy as np
import torch

from simulation.catalog192 import provision, draw, key, M
from simulation.world192 import OUT, STEP, World
from training import ensemble192 as ens
from training.run192 import start, write
from training.management192 import config


NSTEP=12
GROUPS=('base','mixture','region','order','identity','interaction')


def margins(a):
    a=np.asarray(a,dtype=np.float64)
    if a.ndim!=2 or np.any(a<0) or not np.isfinite(a).all():
        raise ValueError('nonnegative finite joint rates required')
    if not a.any():
        return a.copy()
    p=a.sum(1,keepdims=True)*(a.sum(0,keepdims=True)/a.sum())
    for axis in (0,1):
        np.testing.assert_allclose(a.sum(axis),p.sum(axis),rtol=2e-13,atol=1e-13)
    return np.ascontiguousarray(p)


def reorder(history):
    if len(history)<=STEP+1:
        return history
    a=history.copy()
    a[:-STEP]=history[:-STEP][::-1]
    return a


class Tied:
    def __init__(self,net):
        self.net=net

    def __call__(self,z):
        b,c=self.net(z)
        x=c[:-1].reshape(M,z.shape[1],-1)
        v=x.mean(1,keepdim=True).expand_as(x).reshape(c.shape[0]-1,-1)
        return b,torch.cat([v,c[-1:]])


def modify(actor,mode,index):
    if mode not in GROUPS:
        raise ValueError('unknown intervention')
    if mode=='identity':
        shift=int(np.random.default_rng(key('audit',index,'embedding')).integers(1,M))
        other=copy.deepcopy(actor)
        with torch.no_grad():
            other.token.weight.copy_(actor.token.weight.roll(shift,0))
        return other,shift
    return (Tied(actor) if mode=='interaction' else actor),0


@torch.no_grad()
def simulate(s,stream,models,mode,options,folder):
    orig,fore,resp,counts=models
    actor,shift=modify(orig,mode,s.index)
    traces=[];rates=[]
    with World(s,NSTEP*STEP,tape=stream,management=config(s,100.)) as w:
        for t in range(NSTEP):
            history=w.history[:w.t]
            if mode=='order':
                history=reorder(history)
            rate=ens.estimate(fore,history).double().numpy()
            if mode=='region' and t:
                rate=margins(rate)
            rates.append(rate)
            rng=np.random.default_rng(key(s.split,s.index,('actor',options.seed,0,t)))
            if t==0:
                market,ids=ens.integrate(s.split,s.index,counts,rate.sum(0))
                if mode=='mixture':
                    market=margins(market)
                tr,_=ens.policy(w,actor,resp,rate,rng,market)
            else:
                tr=ens.sample(w,actor,resp,rate,rng)
            tr.dynamic=tr.z=tr.mask=None
            traces.append(tr)
            w.advance(tr.x)
            if not np.array_equal(w.previous,tr.x):
                raise ArithmeticError('executed different matrix')
        tape=dict(history=w.history,x=np.stack([q.x for q in traces]),frames=w.out,
            pulls=w.pulls,hist=w.hist,resources=w.resources_sum,pairs=w.pairs_sum,
            exposure=np.asarray(w.exposure),paths=np.concatenate([q.ids for q in traces]),
            logp=np.concatenate([q.logp for q in traces]),count=np.array([len(q.ids) for q in traces]),
            rates=np.asarray(rates),load=np.stack([q.load for q in traces]),market=market,indices=ids)
        row=w.summary()
        row.update(mean_copies=tape['x'].sum((1,2)).mean(),shift=shift,index=s.index,
                   stable=bool(row['backlog']<=10000 and row['elapsed_physical']<=NSTEP*7200+900))
        np.savez_compressed(folder/f'{s.index}_{mode}.npz',**tape)
        return row,tape


@torch.no_grad()
def experiment(index,models,folder):
    s=provision(draw('audit',index))
    stream=s.exogenous(NSTEP*STEP)
    opts=SimpleNamespace(steps=NSTEP,seed=key('audit',index,'eval'))
    ref=ens.run(s,stream,*models,None,0,opts)
    outcomes={}
    for name in GROUPS:
        row,tape=simulate(s,stream,models,name,opts,folder)
        if (ref.row['hash'],ref.row['requests'])!=(row['hash'],row['requests']):
            raise ArithmeticError('request mismatch')
        np.testing.assert_array_equal(ref.tape['history'],tape['history'])
        if name=='base':
            for k,v in tape.items():
                np.testing.assert_array_equal(ref.tape[k],v,err_msg=k)
            if row['total']!=ref.row['total']:
                raise ArithmeticError('residence area mismatch')
        prefix={'order':2,'region':1}.get(name,0)
        np.testing.assert_array_equal(ref.tape['x'][:prefix],tape['x'][:prefix])
        row['changed_bits']=(tape['x']!=ref.tape['x']).sum((1,2))
        outcomes[name]=row
    write(folder/f'{index}.json',outcomes)
    print(index,'verified',round(ref.row['delay'],5),flush=True)
    return outcomes

def summarize(rows,name):
    if not rows:
        return dict(systems=0)
    n=np.array([e['base']['requests'] for e in rows])
    x=np.array([e['base']['total'] for e in rows])
    y=np.array([e[name]['total'] for e in rows])
    if not np.all((n>0)&(x>0)&(y>0)):
        raise ArithmeticError('empty or invalid measurement')
    rng=np.random.default_rng(19285555)
    idx=rng.integers(0,len(rows),size=(4000,len(rows)))
    savings=1.-x[idx].sum(1)/y[idx].sum(1)
    result=dict(systems=len(rows),requests=n.sum(),wins_for_base=int((x<y).sum()),
                ties=int((x==y).sum()),base_saving=1.-x.sum()/y.sum(),
                paired_99=np.quantile(savings,[.005,.995]) if len(rows)>1 else None,
                changed=sum(int(np.count_nonzero(e[name]['changed_bits'])) for e in rows))
    for key0,tag,z in [('base','reference',x),(name,'treatment',y)]:
        sample=[e[key0] for e in rows]
        result[tag]=dict(weighted_s=z.sum()/n.sum(),median_s=np.median(z/n),
            peak=max(a['backlog'] for a in sample),over=sum(a['backlog']>10000 for a in sample),
            unstable=sum(not a['stable'] for a in sample),
            drain_max_s=max(a['elapsed_physical']-NSTEP*7200 for a in sample))
    return result


def report(rows):
    half=len(rows)//2
    results={}
    for name in GROUPS[1:]:
        full=summarize(rows,name)
        stable=summarize([r for r in rows if r['base']['stable'] and r[name]['stable']],name)
        halves=[summarize(r,name) for r in (rows[:half],rows[half:])] if half else []
        ok=bool(halves and all(p['wins_for_base']>p['systems']/2
                  and p['base_saving']>0 and p['reference']['over']<=p['treatment']['over']
                  for p in halves) and full['paired_99'][0]>0
                  and stable['systems'] and stable['wins_for_base']>stable['systems']/2)
        results[name]=dict(all=full,halves=halves,stable=stable,passes_screen=ok)
    return results


def main(argv):
    parser=argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('--at',type=int,choices=[48,512,1536],required=True)
    parser.add_argument('--workers',type=int,choices=[1,2],default=1)
    parser.add_argument('--run',required=True)
    args=parser.parse_args(argv)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    source='h6_joint'
    inputs,checksum=ens.frozen(source,args.at)
    meta=json.loads((OUT/source/'run.json').read_bytes())
    folder=start(args)
    info=json.loads((folder/'run.json').read_bytes())
    if (not meta['revision'].startswith('fe993b12') or info['dll']!=meta['dll'] or
            any(info['hashes'].get(k)!=v for k,v in meta['hashes'].items())):
        raise ValueError('wrong study version')
    cases=[19284999] if args.at==48 else list(range(19285000,19285024))
    write(folder/'protocol.json',dict(systems=cases,source=source,sha256=checksum,
            actions=GROUPS,steps=NSTEP,approved_keys='audit',numerical_screen_only=args.at==48,
            train_sha256=hashlib.sha256((OUT/source/'run.json').read_bytes()).hexdigest()))
    before=time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows=list(pool.map(lambda ix:experiment(ix,inputs,folder),cases))
    write(folder/'summary.json',dict(wall=time.perf_counter()-before,at=args.at,groups=report(rows)))
    print('OK',len(rows),'systems',args.at,flush=True)
