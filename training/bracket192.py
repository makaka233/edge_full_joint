"""Frozen CPU demand-mixture interventions. See research/REBUILD192/BRACKET.md."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import hashlib
import json
import time

import numpy as np
import torch

from simulation.catalog192 import draw, provision, key, M
from simulation.world192 import OUT, STEP, World, Prefix, ptr, native_error
from training import agent192 as agent
from training.management192 import config
from training.mixture192 import Mixture
from training.run192 import start, write
from training.validate192 import get

U, START, K = 256, 19283000, 32
SOURCE = 'h5_exposure'
MODES = ('point','aggregate','composition')


def observations():
    """One count vector from each independent training input, never two arms."""
    data, indices = [], set()
    source = OUT/SOURCE
    with (source/'episodes.jsonl').open('rb') as f:
        for update in range(1,U+1):
            for pair in (0,1):
                ix=key('fit',192941,('estate',update,pair))
                if ix in indices:
                    raise ValueError('repeated estate')
                indices.add(ix)
                for arm in (0,1):
                    r=json.loads(f.readline())
                    if (r['split'],r['index'],r['arm'],r['update']) != ('fit',ix,arm,update):
                        raise ValueError('training order')
                with np.load(source/f'e{update:05d}_{ix}_0.npz',allow_pickle=False) as d:
                    data.append(d['history'][:STEP].sum((0,1)))
    return np.stack(data)


def scenarios(data, forecast, index):
    """Draw joint business fluctuations, then match the same point expectation."""
    ids=np.random.default_rng(key('audit',index,'past_counts')).choice(len(data),K,replace=False)
    obs=data[ids].astype('d')
    common=obs.sum(1,keepdims=True)
    if (obs.mean(0)<=0).any():
        raise ArithmeticError('missing service in training subsample')
    return ids, dict(point=forecast[None], aggregate=common/common.mean()*forecast,
                     composition=obs/obs.mean(0)*forecast)


@torch.no_grad()
def policy(w,actor,resp,rates,rng,market):
    """Unaltered H5 attention to cells. Integrate CPU changes only, not logits."""
    s=w.s
    n=s.n
    size=M*n
    z=agent.features(w,rates)
    b,c=(x.numpy() for x in actor(z))
    rates=np.ascontiguousarray(rates,dtype='d')
    m=Mixture(s.work,w.caps[0,:n],resp.table[0],market)
    np.testing.assert_allclose(market.mean(0),rates.sum(0),rtol=1.e-12,atol=1.e-13)
    lib=agent._flow()
    flow=lib.e192_flow(n,s.edges,*map(ptr,(s.route,s.dst,s.entry,s.work,s.mb,w.caps[0],rates,resp.table)))
    if not flow:
        raise native_error()
    prev=-1
    ids,lp,masks,dyn=[],[],[],[]
    x=np.zeros((M,n),np.uint8)
    load=np.zeros(n+s.edges)
    lost=0
    span=0.
    try:
        with Prefix(s,w.pins) as prefix:
            for k in range(size+1):
                mask=prefix.choices(prev).astype(bool)
                raw=np.zeros((size+1,5),dtype='d')
                if lib.e192_next(flow,prev,ptr(mask),ptr(raw),ptr(load)):
                    raise native_error()
                mask2=mask[:-1]
                if mask2.any():
                    cpu=m.delta().ravel()[mask2]
                    if len(market)==1:
                        # Independent single-point parity, keep native rounding.
                        np.testing.assert_allclose(cpu,np.sinh(raw[:-1,3][mask2])/40,
                                                   rtol=2.e-11,atol=2.e-12)
                    else:
                        raw[:-1,3][mask2]=np.arcsinh(40*cpu)
                d=agent.contextual(raw,mask,n)
                scores=b+np.einsum('ij,ij->i',d,c)
                scores[~mask]=-np.inf
                shifted=scores-scores.max()
                valid=shifted[mask]
                if not np.isfinite(valid).all():
                    raise ArithmeticError('nonfinite scores')
                span=max(span,-float(valid.min()))
                vanish=int((np.exp(valid)==0).sum())
                lost+=vanish
                normal=np.logaddexp.reduce(valid) if vanish else np.log(np.exp(shifted).sum())
                j=int(np.argmax(scores+agent.race(rng,len(scores))))
                if not mask[j]:
                    raise ValueError('invalid action')
                ids.append(j)
                masks.append(mask)
                dyn.append(d)
                lp.append(shifted[j]-normal)
                if j==size:
                    break
                x.flat[j]=1
                m.add(*divmod(j,n))
                prev=j
    finally:
        lib.e192_finish(flow)
    if ids[-1]!=size:
        raise ValueError('stop missing')
    w.check(x)
    np.testing.assert_allclose(m.load.mean(0),load[:n],rtol=1.e-12,atol=1.e-13)
    tr=agent.Trace(z,np.stack(masks),np.stack(dyn),np.asarray(ids),np.asarray(lp),x,load,False,lost,span)
    replay,_=tr.replay(actor)
    error=float(np.max(np.abs(replay.numpy()-tr.logp)))
    if not error<=1.e-7:
        raise ArithmeticError('logp')
    return tr,error


def panel(records,first):
    # Resample physical estates, not correlated requests or pairs.
    idx=np.random.default_rng(first).integers(0,len(records),size=(4000,len(records)))
    def many(k):
        return [np.array([sum(r[x] for r in estate if r['mode']==k) for estate in records])
                for x in ('total','requests')]
    summary,contrast={},{}
    for name in MODES:
        rows=[r for e in records for r in e if r['mode']==name]
        x,n=many(name)
        if len(rows)!=len(records)*4:
            raise ValueError('missing records')
        summary[name]=dict(cases=len(rows),requests=n.sum(),delay=x.sum()/n.sum(),median=np.median(x/n),
            copies=np.mean([r['copies'] for r in rows]),severe=sum(r['backlog']>10000 for r in rows),
            over_cpu=sum(r['cpu_ratio']>1 for r in rows),peak=max(r['backlog'] for r in rows),
            drain_s=max(r['elapsed_physical']-7200 for r in rows),
            cpu_wire_radio=np.average([r['cpu_wire_radio'] for r in rows],axis=0,
                                      weights=[r['requests'] for r in rows]),
            replay=max(r['error'] for r in rows),underflow=sum(r['underflow'] for r in rows))
    for a,b in [('point','aggregate'),('point','composition'),('aggregate','composition')]:
        x,n=many(a)
        y,m=many(b)
        np.testing.assert_array_equal(n,m)
        aa=np.asarray([[r['total'],r['backlog'],r['elapsed_physical']] for e in records for r in e if r['mode']==a])
        bb=np.asarray([[r['total'],r['backlog'],r['elapsed_physical']] for e in records for r in e if r['mode']==b])
        stable=((np.maximum(aa[:,1],bb[:,1])<=10000)&(np.maximum(aa[:,2],bb[:,2])<=8100))
        strict=np.maximum(aa[:,1],bb[:,1])<=20
        gain=1-y[idx].sum(1)/x[idx].sum(1)
        def subset(mask):
            return dict(n=int(mask.sum()),wins=int((aa[mask,0]>bb[mask,0]).sum()),
                        gain=1-bb[mask,0].sum()/aa[mask,0].sum() if mask.any() else None)
        contrast[a+'_'+b]=dict(gain=1-y.sum()/x.sum(),wins=int((y<x).sum()),ties=int((y==x).sum()),
                       ci95=np.quantile(gain,[.025,.975]),stable=subset(stable),strict=subset(strict))
    return dict(groups=summary,paired=contrast)


def main(argv):
    p=argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument('--run',required=True)
    p.add_argument('--workers',type=int,default=2)
    args=p.parse_args(argv)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    actor,fore,resp,factor,sha=get(SOURCE,U,'base',snapshot=True)
    if factor:
        raise ValueError('wrong source')
    from research.REBUILD192.field_audit import source_proof
    source_proof(*[json.loads((OUT/src/'run.json').read_bytes()) for src in (SOURCE,'h3_duration')])
    out=start(args)
    t=time.perf_counter()
    data=observations()
    rates=agent.estimate(fore,np.zeros((0,32,8))).detach().double().numpy()
    write(out/'inputs.json',dict(weights=sha,source=SOURCE,update=U,training_counts=data,
          sha=hashlib.sha256(data.tobytes()).hexdigest(),rates=rates,first=START,modes=MODES,K=K))

    @torch.no_grad()
    def site(index):
        estate=provision(draw('audit',index))
        ids,markets=scenarios(data,rates.sum(0),index)
        rows=[]
        for trial in range(2):
            ix=index if trial==0 else key('audit',index,'second_tape')
            s=replace(estate,index=ix)
            tape=s.exogenous(STEP)
            for arm in (0,1):
                seed=key('audit',index,('cold_action',arm))
                for name in MODES:
                    with World(s,STEP,tape=tape,management=config(s,100.)) as w:
                        tick=time.perf_counter()
                        tr,err=policy(w,actor,resp,rates,np.random.default_rng(seed),markets[name])
                        seconds=time.perf_counter()-tick
                        if name=='point' and index==START:
                            expected=agent.sample(w,actor,resp,rates,np.random.default_rng(seed))
                            for attr in ('logp','ids','x','dynamic','load'):
                                np.testing.assert_array_equal(getattr(tr,attr),getattr(expected,attr))
                        w.advance(tr.x)
                        np.testing.assert_array_equal(tr.x,w.previous)
                        ratio=w.last[0][:s.n,1]/(900*w.caps[:,:s.n].sum(0))
                        rows.append(dict(**w.summary(),index=index,trial=trial,arm=arm,ix=ix,mode=name,
                               action_seed=seed,error=err,seconds=seconds,cpu_ratio=ratio.max(),
                               underflow=tr.underflow,span=tr.max_range,copies=int(tr.x.sum())))
                        np.savez_compressed(out/f'{index}_{trial}_{arm}_{name}.npz',ids=tr.ids,logp=tr.logp,
                               x=tr.x,load=tr.load,frames=w.out,resources=w.resources_sum,pairs=w.pairs_sum,
                               exposure=w.exposure,history=w.history,pulls=w.pulls,hist=w.hist,caps=w.caps,
                               cpu=ratio,obs=ids)
                if len({(r['hash'],r['requests']) for r in rows if r['trial']==trial})!=1:
                    raise ValueError('external mismatch')
        write(out/f'{index}.json',rows)
        return rows

    panels=[]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for first in (START,START+32):
            result=panel(list(pool.map(site,range(first,first+32))),first)
            print(first,result['groups'],flush=True)
            panels.append(result)
    write(out/'summary.json',dict(panels=panels,seconds=time.perf_counter()-t))
