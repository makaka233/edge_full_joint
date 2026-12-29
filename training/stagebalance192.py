"""H8. Separate row totals and within-row selection while preserving support."""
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

from simulation.catalog192 import provision, draw, key, M
from simulation.world192 import OUT, STEP, World
from training import agent192 as agent
from training.admission192 import Opening, weights
from training.agent192 import ContextActor, Forecast, Response, estimate
from training.ensemble192 import integrate
from training.mixture192 import Mixture
from training.session192 import sensor
from training.field192 import initial
from training.learn192 import (Episode, add_json, check_finite, vector, optimize,
                               forecast_step, learn_response)
from training.management192 import config
from training.run192 import start, write


class AdjustedTrace(agent.Trace):
    def replay(self,net):
        """Conditional row normalizers are part of the sampled policy."""
        b,c=net(self.z)
        n=self.x.shape[1]
        d=torch.from_numpy(self.dynamic)
        valid=torch.from_numpy(self.mask)
        product=d*c
        full=b+product.sum(-1)
        rows=full[:,:-1].reshape(-1,M,n)
        ok=valid[:,:-1].reshape_as(rows)
        chosen=torch.from_numpy(self.ids)
        entered=chosen.new_zeros((len(chosen),M))
        entered[1:].scatter_(1,(chosen[:-1]//n).unsqueeze(1),1)
        affected=ok.any(-1)&(entered.cumsum(0)==0)
        if affected.any():
            use=ok[affected]
            old=rows[affected].masked_fill(~use,-torch.inf)
            terms=product[:,:-1].reshape(-1,M,n,11)[affected]
            ref=b[:-1].reshape(M,n).expand_as(rows)[affected]+terms[:,:,[0,1,2,4,6,8,10]].sum(-1)
            ref=ref.masked_fill(~use,-torch.inf)
            delta=torch.logsumexp(ref,dim=1)-torch.logsumexp(old,dim=1)
            shift=rows.new_zeros(rows.shape[:2]).masked_scatter(affected,delta)
            full=torch.cat(((rows+shift.unsqueeze(-1)).flatten(1),full[:,-1:]),dim=1)
        out=full.masked_fill(~valid,-torch.inf).log_softmax(-1)
        chosen=out.gather(1,torch.from_numpy(self.ids[:,None]))[:,0]
        return chosen,out


def balance(b,c,d,mask,x):
    """Reference totals are evaluated directly to avoid cancellation."""
    full=b+np.einsum('ij,ij->i',c,d)
    live=mask[:-1].reshape(x.shape)
    change=~x.any(1)&live.any(1)
    if change.any():
        m=live[change]
        numerator=d[:-1].reshape((*x.shape,11))[change,:,:].copy()
        numerator[:,:,[3,5,7,9]]=0.
        ref=b[:-1].reshape(x.shape)[change]+np.einsum(
            'ijk,ijk->ij',numerator,c[:-1].reshape((*x.shape,11))[change,:,:])
        def mass(y):
            a=np.where(m,y,-np.inf)
            top=a.max(1,keepdims=True)
            return top+np.log(np.exp(a-top).sum(1,keepdims=True))
        rows=full[:-1].reshape(x.shape)
        rows[change]+=mass(ref)-mass(rows[change])
    return full


@torch.no_grad()
def draw_trace(w,actor,response,rates,rng,market=None):
    s=w.s
    n=s.n
    size=M*n
    z=agent.features(w,rates)
    b,c=(y.numpy() for y in actor(z))
    rates=np.ascontiguousarray(rates,dtype='d')
    mix=None
    if market is not None:
        if w.t:
            raise ValueError('opening data after first step')
        np.testing.assert_allclose(market.mean(0),rates.sum(0),rtol=1.e-12,atol=1.e-13)
        mix=Mixture(s.work,w.caps[w.t,:n],response.table[0],market)
    lib=agent._flow()
    flow=lib.e192_flow(n,s.edges,*map(agent.ptr,(s.route,s.dst,s.entry,s.work,s.mb,w.caps[w.t],rates,response.table)))
    if not flow:
        raise agent.native_error()
    prev=-1
    ids,lp,masks,dyn=[],[],[],[]
    x=np.zeros((M,n),np.uint8)
    load=np.zeros(n+s.edges)
    lost=0
    span=0.
    try:
        with agent.Prefix(s,w.pins) as prefix:
            for _ in range(size+1):
                mask=prefix.choices(prev).astype(bool)
                raw=np.zeros((size+1,5),dtype='d')
                if lib.e192_next(flow,prev,agent.ptr(mask),agent.ptr(raw),agent.ptr(load)):
                    raise agent.native_error()
                if mix is not None and mask[:-1].any():
                    allow=mask[:-1]
                    cpu=mix.delta().ravel()[allow]
                    if len(market)==1:
                        np.testing.assert_allclose(cpu,np.sinh(raw[:-1,3][allow])/40,
                                                   rtol=2.e-11,atol=2.e-12)
                    else:
                        raw[:-1,3][allow]=np.arcsinh(40*cpu)
                d=agent.contextual(raw,mask,n)
                scores=balance(b,c,d,mask,x)
                scores[~mask]=-np.inf
                shifted=scores-scores.max()
                valid=shifted[mask]
                if not len(valid) or not np.isfinite(valid).all():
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
                if mix is not None:
                    mix.add(*divmod(j,n))
                prev=j
    finally:
        lib.e192_finish(flow)
    if ids[-1]!=size:
        raise ValueError('stop missing')
    w.check(x)
    if mix is not None:
        np.testing.assert_allclose(mix.load.mean(0),load[:n],rtol=1.e-12,atol=1.e-13)
    return AdjustedTrace(z,np.stack(masks),np.stack(dyn),np.asarray(ids),np.asarray(lp),x,load,False,lost,span)


@torch.no_grad()
def execute(s,tape,actor,fore,resp,counts,update,arm,args):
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
                tr=draw_trace(w,actor,resp,rate,np.random.default_rng(seed),market)
                replay,_=tr.replay(actor)
                error=float(np.max(np.abs(replay.numpy()-tr.logp)))
                if not error<=1.e-7:
                    raise ArithmeticError('logp')
                # Independent execution, before seeing any first-period feedback.
                again=draw_trace(w,actor,resp,rate,np.random.default_rng(seed),market)
                for name in ('ids','x','mask','logp','dynamic','load'):
                    np.testing.assert_array_equal(getattr(tr,name),getattr(again,name))
                del again
            else:
                tr=draw_trace(w,actor,resp,rate,np.random.default_rng(seed))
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
        counts=torch.from_numpy(counts),variant='H8',population=torch.from_numpy(pop)),tmp)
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
    if argv[1:4]!=['study192','stagebalance','learn']:
        raise ValueError('not an H8 study')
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
    if (state['variant']!='H8' or state['update']!=u or state['seed']!=int(argv[argv.index('--seed')+1])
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
