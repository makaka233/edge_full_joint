"""REBUILD192 H6. Demand uncertainty from past independent real arrivals only."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import io
import json
import time
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn.utils import vector_to_parameters

from simulation.catalog192 import provision, draw, key
from simulation.world192 import OUT, STEP, World
from training.agent192 import ContextActor, Forecast, Response, sample, estimate
from training.bracket192 import K, policy
from training.field192 import initial
from training.learn192 import (Episode, add_json, check_finite, vector, optimize,
                               forecast_step, learn_response)
from training.management192 import config
from training.run192 import start, write


def integrate(split, index, counts, mean):
    """Equal-weight quadrature keeping the behaviour forecast mean exactly."""
    n=len(counts)
    if not n:
        return mean[None],np.empty(0,dtype=np.int64)
    ids=np.random.default_rng(key(split,index,'past_counts')).choice(n,min(K,n),replace=False)
    obs=counts[ids].astype('d')
    centers=obs.mean(0)
    scale=np.divide(obs,centers,out=np.ones_like(obs),where=centers>0)
    rates=scale*mean
    np.testing.assert_allclose(rates.mean(0),mean,rtol=1.e-12,atol=1.e-13)
    return rates,ids


@torch.no_grad()
def run(s,tape,actor,fore,resp,counts,update,arm,args):
    started=time.perf_counter()
    traces=[];rates=[];measured=[];offered=[];ta=ts=0.
    with World(s,STEP*args.steps,tape=tape,management=config(s,100.)) as w:
        for t in range(args.steps):
            tick=time.perf_counter()
            rate=estimate(fore,w.history[:w.t]).double().numpy()
            rates.append(rate)
            seed=key(s.split,s.index,('actor',args.seed,arm,t))
            if t==0:
                market,ids=integrate(s.split,s.index,counts,rate.sum(0))
                tr,error=policy(w,actor,resp,rate,np.random.default_rng(seed),market)
                # Independent execution, before seeing any first-period feedback.
                again,_=policy(w,actor,resp,rate,np.random.default_rng(seed),market)
                for name in ('ids','x','mask','logp','dynamic','load'):
                    np.testing.assert_array_equal(getattr(tr,name),getattr(again,name))
                del again
            else:
                tr=sample(w,actor,resp,rate,np.random.default_rng(seed))
            if update is None:
                tr.forced=int(tr.mask[-1].sum()==1)
                tr.dynamic=tr.z=tr.mask=None
            traces.append(tr)
            ta+=time.perf_counter()-tick
            tick=time.perf_counter()
            end=w.t+STEP
            base=w.residual[:,1].copy()
            w.advance(tr.x)
            if not np.array_equal(w.previous,tr.x):
                raise ArithmeticError('action changed')
            admitted=w.last[0][:,1]
            capacity=w.caps[end-STEP:end].sum(0)*900.
            measured.append(((base+admitted)/capacity)[:len(tr.load)])
            offered.append(np.stack((base,admitted,capacity)))
            ts+=time.perf_counter()-tick
        row=w.summary()
        row.update(seed=args.seed,steps=args.steps,arm=arm,index=s.index,split=s.split,update=update,
            exp_underflow=sum(q.underflow for q in traces),max_logit_spread=max(q.max_range for q in traces),
            nodes=s.n,copies=np.mean([q.x.sum() for q in traces]),
            forced=sum(q.forced if update is None else int(q.mask[-1].sum()==1) for q in traces),
            reward=-row['delay']/(1+row['delay']),raw_return=-row['delay'],
            actor_s=ta,engine_s=ts,wall_s=time.perf_counter()-started,
            observations=len(counts),integration_error=error)
        tape=dict(history=w.history,x=np.stack([q.x for q in traces]),frames=w.out,hist=w.hist,
            pulls=w.pulls,resources=w.resources_sum,pairs=w.pairs_sum,exposure=np.asarray(w.exposure),
            paths=np.concatenate([q.ids for q in traces]),logp=np.concatenate([q.logp for q in traces]),
            count=np.array([len(q.ids) for q in traces]),rates=np.asarray(rates),load=np.stack([q.load for q in traces]),
            measured=np.stack(measured),offered=np.stack(offered),market=market,indices=ids)
        return Episode(row,tape,traces,np.stack(rates))


def save(folder,u,actor,forecast,opt,resp,seed,counts):
    tmp=folder/f'w{u:05d}.tmp'
    torch.save(dict(actor=actor.state_dict(),forecast=forecast.state_dict(),optimizer=opt.state_dict(),
        response=resp.state(),seed=seed,update=u,torch_rng=torch.get_rng_state(),
        counts=torch.from_numpy(counts),variant='H6'),tmp)
    tmp.rename(tmp.with_suffix('.pt'))


def training(args):
    folder=start(args)
    t0=time.perf_counter()
    actor,forecast,opt,resp=initial(args.seed)
    counts=np.empty((0,8),dtype=np.int64)
    save(folder,0,actor,forecast,opt,resp,args.seed,counts)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for u in range(1,args.updates+1):
            t=time.perf_counter()
            jobs=[]
            for i in range(args.pairs):
                s=provision(draw('fit',key('fit',args.seed,('estate',u,i))))
                tape=s.exogenous(STEP*args.steps)
                for arm in (0,1):
                    jobs.append(pool.submit(run,s,tape,actor,forecast,resp,counts,u,arm,args))
            episodes=[j.result() for j in jobs]
            for e in episodes:
                suffix=f"{u:05d}_{e.row['index']}_{e.row['arm']}"
                np.savez_compressed(folder/f'e{suffix}.npz',**e.tape)
                add_json(folder/'episodes.jsonl',e.row)
            forward=time.perf_counter()-t
            direction,stats=optimize(actor,episodes)
            before=vector(actor)
            vector_to_parameters(before-.04*direction,actor.parameters())
            check_finite(vector(actor))
            stats['delta']=float((before-vector(actor)).norm())
            stats['physics_loss']=learn_response(resp,episodes,True)
            stats['demand_loss']=forecast_step(forecast,opt,episodes,4)
            new=np.stack([e.tape['history'][:STEP].sum((0,1)) for e in episodes[::2]])
            counts=np.concatenate((counts,new),axis=0)
            if counts.shape!=(u*args.pairs,8):
                raise ArithmeticError('history')
            save(folder,u,actor,forecast,opt,resp,args.seed,counts)
            delay=sum(e.row['total'] for e in episodes)/sum(e.row['requests'] for e in episodes)
            stats.update(update=u,delay=delay,mean_reward=np.mean([e.row['reward'] for e in episodes]),
                  peak=max(e.row['backlog'] for e in episodes),copies=np.mean([e.row['copies'] for e in episodes]),
                  rates=np.mean([e.rate.sum((1,2)) for e in episodes]),seconds=time.perf_counter()-t,
                  rollouts=forward,cumulative=time.perf_counter()-t0)
            add_json(folder/'updates.jsonl',stats)
            print(u,'cost %.5g peak %d reward %.3f copies %.1f wall %.2f'%
                    (delay,stats['peak'],stats['mean_reward'],stats['copies'],stats['seconds']),flush=True)
    write(folder/'summary.json',dict(wall=time.perf_counter()-t0,updates=args.updates,
          episodes=args.updates*args.pairs*2,deployments=args.updates*args.pairs*2*args.steps))


def frozen(name,u):
    if not name.isidentifier() or u<0:
        raise ValueError('invalid input')
    path=OUT/name
    meta=json.loads((path/'run.json').read_bytes())
    argv=meta['argv']
    if argv[1:4]!=['study192','ensemble','learn']:
        raise ValueError('not an H6 study')
    with (path/'updates.jsonl').open('rb') as f:
        for i in range(1,u+1):
            line=f.readline()
            if not line.endswith(b'\n') or json.loads(line)['update']!=i:
                raise ValueError('uncommitted checkpoint')
    raw=(path/f'w{u:05d}.pt').read_bytes()
    state=torch.load(io.BytesIO(raw),map_location='cpu',weights_only=True)
    counts=state['counts'].numpy()
    if (state['variant']!='H6' or state['update']!=u or state['seed']!=int(argv[argv.index('--seed')+1])
        or counts.shape!=(2*u,8) or np.any(counts<0) or counts.dtype!=np.int64):
        raise ValueError('source mismatch')
    actor=ContextActor()
    fore=Forecast()
    resp=Response()
    resp.extend=resp.work=True
    resp.scale=resp.unit=False
    actor.load_state_dict(state['actor'])
    fore.load_state_dict(state['forecast'])
    for k,v in state['response'].items():
        setattr(resp,k,v.numpy())
    saved=resp.table.copy()
    resp.refresh()
    np.testing.assert_array_equal(resp.table,saved)
    return (actor.eval(),fore.eval(),resp,counts),sha256(raw).hexdigest()


def validate(args):
    groups={f'{args.source}-{u}-base':frozen(args.source,u) for u in args.at}
    folder=start(args)
    info=json.loads((folder/'run.json').read_bytes())
    meta=json.loads((OUT/args.source/'run.json').read_bytes())
    if meta['dll']!=info['dll'] or any(info['hashes'].get(k)!=v for k,v in meta['hashes'].items()):
        raise ValueError('changed source')
    write(folder/'sources.json',{g:v[-1] for g,v in groups.items()})
    before=time.perf_counter()
    def case(ix):
        s=provision(draw('dev',ix))
        tape=s.exogenous(args.steps*STEP)
        result={}
        for g,(params,_) in groups.items():
            options=SimpleNamespace(seed=key('dev',ix,'eval'),steps=args.steps)
            e=run(s,tape,*params,None,0,options)
            result[g]=[e.row]
            np.savez_compressed(folder/f'{ix}_{g}_0.npz',**e.tape)
        if len({r[0]['hash'] for r in result.values()})!=1:
            raise ValueError('incoming requests')
        write(folder/f'{ix}.json',result)
        return result
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows=list(pool.map(case,range(args.first,args.first+args.systems)))
    results={}
    for g in groups:
        r=[y[g][0] for y in rows]
        n=sum(x['requests'] for x in r)
        results[g]=dict(requests=n,delay=sum(x['total'] for x in r)/n,median=np.median([x['delay'] for x in r]),
            peak=max(x['backlog'] for x in r),severe=sum(x['backlog']>10000 for x in r),
            copies=np.mean([x['copies'] for x in r]),cases=len(r))
        print(g,results[g],flush=True)
    write(folder/'summary.json',dict(wall=time.perf_counter()-before,results=results))


def main(argv):
    cli=argparse.ArgumentParser(allow_abbrev=False)
    cmd=cli.add_subparsers(dest='task',required=True)
    for name in ('learn','validate'):
        sub=cmd.add_parser(name,allow_abbrev=False)
        sub.add_argument('--run',required=True)
        for k in ('steps','workers')+(('pairs','updates','seed') if name=='learn' else ('first','systems')):
            sub.add_argument('--'+k,required=True,type=int)
        if name=='validate':
            sub.add_argument('--source',required=True)
            sub.add_argument('--at',nargs='+',required=True,type=int)
    args=cli.parse_args(argv)
    if not 1<=args.steps<=336 or args.workers<1:
        raise ValueError('physical horizon')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.task=='learn':
        if args.pairs!=2 or args.updates<1:
            raise ValueError('training budget')
        training(args)
    else:
        if args.systems<1 or args.first<0 or len(set(args.at))!=len(args.at):
            raise ValueError('validation panels')
        validate(args)
