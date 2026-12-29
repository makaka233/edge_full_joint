"""REBUILD192 H7. First-arrival control-plane data in cooperating managed deployments."""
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
from training.agent192 import ContextActor, Forecast, Response
from training.ensemble192 import run as execute
from training.session192 import calibrate, rates, sensor
from training.field192 import initial
from training.learn192 import (Episode, add_json, check_finite, vector, optimize,
                               forecast_step, learn_response)
from training.management192 import config
from training.run192 import start, write


class Opening:
    def __init__(self,fore,observation,weights):
        self.base=fore
        self.cold=(None if weights is None else torch.from_numpy(rates(observation,weights))[None])

    def __call__(self,history,lengths):
        if history.shape[1]==0 and self.cold is not None:
            if history.shape[0]!=1 or lengths.shape!=(1,) or int(lengths[0])!=0:
                raise ValueError('nonempty or batched observation')
            return self.cold
        return self.base(history,lengths)


def weights(pop,counts):
    if not len(counts):
        if len(pop):
            raise ValueError('incomplete feedback')
        return None
    return calibrate(pop,counts)[1]


@torch.no_grad()
def run(s,tape,actor,fore,resp,counts,beta,update,arm,args):
    initial_counts=sensor(s)
    wrapper=Opening(fore,initial_counts,beta)
    e=execute(s,tape,actor,wrapper,resp,counts,update,arm,args)
    e.tape['opening']=initial_counts
    if beta is not None:
        np.testing.assert_array_equal(e.rate[0],wrapper.cold[0].numpy())
    return e


def save(folder,u,actor,forecast,opt,resp,seed,counts,pop):
    tmp=folder/f'w{u:05d}.tmp'
    torch.save(dict(actor=actor.state_dict(),forecast=forecast.state_dict(),optimizer=opt.state_dict(),
        response=resp.state(),seed=seed,update=u,torch_rng=torch.get_rng_state(),
        counts=torch.from_numpy(counts),variant='H7',population=torch.from_numpy(pop)),tmp)
    tmp.rename(tmp.with_suffix('.pt'))


def training(args):
    folder=start(args)
    t0=time.perf_counter()
    actor,forecast,opt,resp=initial(args.seed)
    counts=np.empty((0,8),dtype=np.int64)
    pop=np.empty((0,8,2),dtype=np.int64)
    save(folder,0,actor,forecast,opt,resp,args.seed,counts,pop)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for u in range(1,args.updates+1):
            t=time.perf_counter()
            beta=weights(pop,counts)
            jobs=[]
            for i in range(args.pairs):
                s=provision(draw('fit',key('fit',args.seed,('estate',u,i))))
                tape=s.exogenous(STEP*args.steps)
                for arm in (0,1):
                    jobs.append(pool.submit(run,s,tape,actor,forecast,resp,counts,beta,u,arm,args))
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
            incoming=np.stack([e.tape['opening'].sum(0) for e in episodes[::2]])
            for a,b in zip(episodes[::2],episodes[1::2]):
                np.testing.assert_array_equal(a.tape['opening'],b.tape['opening'])
            pop=np.concatenate((pop,incoming),axis=0)
            save(folder,u,actor,forecast,opt,resp,args.seed,counts,pop)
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
    if argv[1:4]!=['study192','admission','learn']:
        raise ValueError('not an H7 study')
    with (path/'updates.jsonl').open('rb') as f:
        for i in range(1,u+1):
            line=f.readline()
            if not line.endswith(b'\n') or json.loads(line)['update']!=i:
                raise ValueError('uncommitted checkpoint')
    raw=(path/f'w{u:05d}.pt').read_bytes()
    state=torch.load(io.BytesIO(raw),map_location='cpu',weights_only=True)
    counts=state['counts'].numpy()
    pop=state['population'].numpy()
    if (pop.shape!=(2*u,8,2) or pop.dtype!=np.int64 or np.any(pop<0)):
        raise ValueError('population')
    if (state['variant']!='H7' or state['update']!=u or state['seed']!=int(argv[argv.index('--seed')+1])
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
    return (actor.eval(),fore.eval(),resp,counts,weights(pop,counts)),sha256(raw).hexdigest()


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
