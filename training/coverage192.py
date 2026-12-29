"""Frozen system interventions. No optimizers, replay buffers or fitting."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import copy
import json
import time
import numpy as np
import torch

from simulation.catalog192 import draw, provision, key
from simulation.world192 import World, OUT, STEP
from training.agent192 import estimate, work_readout
from training.first192 import sample
from training.management192 import config
from training.drift192 import PATHS
from training.run192 import start, write
from training.validate192 import get

MODES = ('base', 'first', 'unit', 'both')
U = 768
LABEL = f'h3_duration-{U}-base'
DRIFT = OUT/'drift_a'


def select(w, model, rate, seed, mode):
    a, _, r, rw = model
    tr = sample(w, a, rw if mode in ('unit','both') else r, rate,
               np.random.default_rng(seed),factor='first' if mode in ('first','both') else False)
    lp,_ = tr.replay(a)
    err = np.max(abs(tr.logp-lp.numpy()))
    if not np.isfinite(err) or err>1e-7:raise ArithmeticError('probability replay')
    return tr, dict(replay=err,spread=tr.max_range,linear_underflow=tr.underflow,
                    forced=bool(tr.mask[-1].sum()==1),placements=len(tr.ids)-1)


@torch.no_grad()
def point(path,model,out):
    ix,t,stage,u,first,length = path
    s = provision(draw('dev',ix))
    tag=f'{ix}_{t}'
    prior=OUT/f'h3_dev_{first}_{u}'/f'{ix}_h3_duration-{u}-base_0.npz'
    ref=json.loads((DRIFT/f'{tag}.json').read_bytes())['conditions'][-1]
    if ref['afr']!=[U]*3:raise ValueError('wrong reference')
    begin,end=STEP*t,STEP*(t+1)
    obs={}
    with np.load(prior,allow_pickle=False) as tape, World(
            s,STEP*length,management=config(s,100.)) as w:
        for action in tape['x'][:t]:w.advance(action)
        np.testing.assert_array_equal(w.out[:begin],tape['frames'][:begin])
        expected=tape['history'][begin:end]
        rate=estimate(model[1],w.history[:begin]).double().numpy()
        for mode in MODES:
            rows=[]
            for arm,reference in enumerate(ref['rows']):
                seed=key('audit',ix,('drift',t,arm))
                tr,info=select(w,model,rate,seed,mode)
                with w.branch(end) as c:
                    c.advance(tr.x)
                    np.testing.assert_array_equal(c.history[begin:end],expected)
                    frame=c.out[begin:end]
                    d=c.exposure[-1]
                    if mode=='base':
                        np.testing.assert_array_equal(tr.ids,reference['sequence'])
                        np.testing.assert_array_equal(tr.logp,reference['logp'])
                        if d.sum()!=reference['area']:raise ValueError('physical replay')
                    if int(c.digest[0])!=reference['hash']:raise ValueError('different source')
                    pos=np.flatnonzero(tr.ids//s.n==stage)
                    info.update(seed=seed,requested=int(expected.sum()),count=len(pos),
                                late=bool(pos[0]==len(tr.ids)-2),first=int(pos[0]),
                                stop_p=np.exp(tr.logp[-1]),options=int(tr.mask[-1,stage*s.n:(stage+1)*s.n].sum()),
                                backlog=int(frame[:,4].max()),peak=int(frame[:,5].max()),
                                drain_s=c.out[-1,19]-end*900,area=d.sum(),delay=d.sum()/expected.sum(),
                                cpu=d[:s.n].sum(),wire=d[s.n:s.n+s.edges].sum())
                    rows.append(info)
                    np.savez_compressed(out/f'{tag}_{mode}_{arm}.npz',x=tr.x,ids=tr.ids,logp=tr.logp,
                                       load=tr.load,rate=rate,frames=frame,exposure=d)
            obs[mode]=rows
    write(out/f'{tag}.json',dict(path=path,results=obs))
    summary={k:dict(delay=np.mean([r['delay'] for r in v]),over=sum(r['backlog']>10000 for r in v),
               late=sum(r['late'] for r in v),max_err=max(r['replay'] for r in v),
               spread=max(r['spread'] for r in v),under=sum(r['linear_underflow'] for r in v))
                 for k,v in obs.items()}
    print(tag,[(round(e['delay'],4),e['over'],e['late']) for e in summary.values()],flush=True)
    return dict(path=path,results=summary)


@torch.no_grad()
def day(i,model,out):
    s=provision(draw('dev',i))
    shared=s.exogenous(12*STEP)
    prior=OUT/f'h3_dev_{0 if i<12 else 24}_{U}'/f'{i}_{LABEL}_0.npz'
    seed=key('dev',i,'eval')
    results={}
    with np.load(prior,allow_pickle=False) as tape:
        for mode in MODES:
            with World(s,12*STEP,tape=shared,management=config(s,100.)) as w:
                lp=[];xs=[];probs=[];paths=[]
                for t in range(12):
                    rate=estimate(model[1],w.history[:w.t]).double().numpy()
                    np.testing.assert_array_equal(rate,tape['rates'][t])
                    tr,stats=select(w,model,rate,key('dev',i,('actor',seed,0,t)),mode)
                    probs.append(stats)
                    lp.append(tr.logp);xs.append(tr.x);paths.append(tr.ids)
                    w.advance(tr.x)
                np.testing.assert_array_equal(w.history,tape['history'])
                ledger=dict(history=w.history,frames=w.out,exposure=np.stack(w.exposure),x=np.stack(xs),
                     hist=w.hist,logp=np.concatenate(lp),paths=np.concatenate(paths),count=np.array([len(v) for v in lp]))
                if mode=='base':
                    for k,v in ledger.items():np.testing.assert_array_equal(v,tape[k])
                np.savez_compressed(out/f'day{i}_{mode}.npz',**ledger)
                results[mode]=dict(**w.summary(),probs=probs)
    if len({v['hash'] for v in results.values()})!=1:raise ValueError('mismatch')
    write(out/f'day{i}.json',results)
    return results


def main(argv):
    p=argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument('--run',required=True)
    p.add_argument('--workers',type=int,default=2)
    args=p.parse_args(argv)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    a,f,r,factor,sha=get('h3_duration',U,'base',snapshot=True)
    if factor or json.loads((DRIFT/'sources.json').read_bytes())[str(U)]!=sha:raise ValueError('weights')
    rw=copy.deepcopy(r)
    rw.table=np.ascontiguousarray(work_readout(r.table))
    model=(a,f,r,rw)
    out=start(args)
    if json.loads((DRIFT/'run.json').read_bytes())['dll']!=json.loads((out/'run.json').read_bytes())['dll']:
        raise ValueError('wrong library')
    write(out/'sources.json',dict(sha=sha,reference=DRIFT.name))
    t0=time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows=list(pool.map(lambda x:point(x,model,out),PATHS))
        write(out/'forks.json',rows)
        panels={}
        for first in (0,24):
            cases=list(pool.map(lambda i:day(i,model,out),range(first,first+12)))
            panel={}
            for k in MODES:
                vals=[r[k] for r in cases]
                metrics=[p for v in vals for p in v['probs']]
                n=sum(v['requests'] for v in vals)
                panel[k]=dict(requests=n,delay=sum(v['total'] for v in vals)/n,
                        median=np.median([v['delay'] for v in vals]),over=sum(v['backlog']>10000 for v in vals),
                        max_err=max(v['replay'] for v in metrics),under=sum(v['linear_underflow'] for v in metrics),
                        spread=max(v['spread'] for v in metrics))
                print(first,k,panel[k],flush=True)
            panels[first]=panel
    write(out/'summary.json',dict(points=rows,panels=panels,wall=time.perf_counter()-t0))
