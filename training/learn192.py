"""Independent from-zero experimental units. No restore or checkpoint input."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import argparse, copy, json, os, time, sys, hashlib
import numpy as np
import torch
from torch.nn.utils import parameters_to_vector,vector_to_parameters
from simulation.catalog192 import provision,draw,key
from simulation.world192 import World,STEP,OUT,M,load
from training.run192 import start,write
from training.management192 import config
from training.agent192 import Actor,ContextActor,Response,Forecast,sample,estimate

def add_json(path,row):
    with path.open('a',encoding='utf8') as f:
        f.write(json.dumps(row,allow_nan=False,default=lambda x:x.tolist() if isinstance(x,np.ndarray) else x.item())+'\n')

def vector(m):
    return parameters_to_vector(m.parameters()).detach().clone()

def grad(m):
    return parameters_to_vector([x.grad for x in m.parameters()]).detach().clone()

def check_finite(x):
    if not torch.isfinite(x).all():raise FloatingPointError('nonfinite state')

@dataclass
class Episode:
    row:dict
    tape:dict
    traces:list
    rate:np.ndarray

def rollout(estate,external,actor,fore,resp,update,arm,args):
    before=time.perf_counter()
    s=estate
    traces=[];rates=[];ts=0.;ta=0.;measured=[];offered=[]
    with World(s,STEP*args.steps,tape=external,management=config(s,100.)) as w,torch.no_grad():
        for t in range(args.steps):
            tick=time.perf_counter()
            h=w.history[:w.t]
            rate=estimate(fore,h).double().numpy()
            rates.append(rate)
            rng=np.random.default_rng(key(s.split,s.index,('actor',args.seed,arm,t)))
            tr=sample(w,actor,resp,rate,rng,factor=args.factor)
            # Independent replay from the original state at the first decision
            # of each rollout. All decisions are also fully rescored in Torch.
            if t==0:
                again=sample(w,actor,resp,rate,None,fixed=tr.ids,factor=args.factor)
                for x in ('ids','x','mask','logp','dynamic','load'):
                    if not np.array_equal(getattr(again,x),getattr(tr,x)):raise ArithmeticError(x)
            # Frozen evaluation needs the sampled path and physical ledger only.
            # Release dense prefix activations before the next 2-hour decision.
            if update is None:
                tr.forced=int(tr.mask[-1].sum()==1)
                tr.dynamic=None;tr.z=None;tr.mask=None
            traces.append(tr)
            ta+=time.perf_counter()-tick
            tick=time.perf_counter()
            end=w.t+STEP
            initial=w.residual[:,1].copy()
            w.advance(tr.x)
            admitted=w.last[0][:,1]
            capacity=w.caps[end-STEP:end].sum(0)*900.
            supplied=(initial+admitted)/capacity
            offered.append(np.stack((initial,admitted,capacity)))
            measured.append(supplied[:len(tr.load)])
            if not np.array_equal(w.previous,tr.x):raise ArithmeticError('executed action differs')
            ts+=time.perf_counter()-tick
        row=w.summary()
        row.update(seed=args.seed,steps=args.steps,arm=arm,index=s.index,split=s.split,update=update,
            exp_underflow=sum(q.underflow for q in traces),max_logit_spread=max(q.max_range for q in traces),
            nodes=s.n,copies=np.mean([q.x.sum() for q in traces]),
            forced=sum(q.forced if update is None else int(q.mask[-1].sum()==1) for q in traces),
            reward=-row['delay']/(1+row['delay']),raw_return=-row['delay'],
            actor_s=ta,engine_s=ts,wall_s=time.perf_counter()-before)
        tape=dict(history=w.history,x=np.stack([q.x for q in traces]),frames=w.out,
            hist=w.hist,pulls=w.pulls,resources=w.resources_sum,pairs=w.pairs_sum,exposure=np.asarray(w.exposure),
            paths=np.concatenate([q.ids for q in traces]),logp=np.concatenate([q.logp for q in traces]),
            count=np.array([len(q.ids) for q in traces]),rates=np.asarray(rates),load=np.stack([q.load for q in traces]),
            measured=np.stack(measured),offered=np.stack(offered))
        return Episode(row,tape,traces,np.stack(rates))

def return_to_go(a,b):
    if a.row['hash']!=b.row['hash'] or not np.array_equal(a.tape['history'],b.tape['history']):
        raise ArithmeticError('unaligned input')
    gap=a.tape['exposure'].sum(1)-b.tape['exposure'].sum(1)
    return gap[::-1].cumsum()[::-1].copy()

def forecast_step(net,opt,episodes,repeat):
    history=torch.from_numpy(np.stack([e.tape['history'] for e in episodes[::2]])).float()
    batch,T=history.shape[:2]
    frames=torch.arange(T)
    lengths=torch.arange(0,T,STEP).repeat(batch)
    past=history.repeat_interleave(T//STEP,dim=0)
    past=past.masked_fill((frames[None,:]>=lengths[:,None])[:,:,None,None],0)
    y=history.reshape(-1,STEP,32,8)
    for _ in range(repeat):
        opt.zero_grad(set_to_none=True)
        r=net(past,lengths)
        v=net.loss(r,y)
        v.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        check_finite(vector(net))
    return float(v.detach())

def paired_gradient(actor,a,b):
    gap=return_to_go(a,b)
    err=0.;scores=[]
    for ta,tb in zip(a.traces,b.traces):
        actor.zero_grad(set_to_none=True)
        pa,_=ta.replay(actor)
        pb,_=tb.replay(actor)
        err=max(err,float(np.max(np.abs(pa.detach().numpy()-ta.logp))),
                float(np.max(np.abs(pb.detach().numpy()-tb.logp))))
        if err>1.e-7:raise ArithmeticError(f'log replay {err}')
        (.5*(pa.sum()-pb.sum())).backward()
        scores.append(grad(actor))
    scales=torch.tensor(gap,dtype=torch.float64)
    score=torch.stack(scores)
    raw=scales@score
    check_finite(raw)
    # Exact reconstruction of the contribution of each *period cost*, including
    # its derivative through all earlier actions. Do not divide by path length.
    inc=np.diff(np.r_[gap,0])*-1
    parts=torch.tensor(inc)[:,None]*score.cumsum(0)
    torch.testing.assert_close(parts.sum(0),raw,rtol=1.e-8,atol=1.e-5)
    lengths=parts.norm(dim=1)
    severe=np.maximum(a.tape['frames'][:,4],b.tape['frames'][:,4]).reshape(-1,STEP).max(1)>10000
    return raw,dict(max_error=err,norm=raw.norm().item(),
        source_area_gap=inc,severe=severe,contribution_norm=lengths.numpy(),
        largest_part=float(lengths.max()/(lengths.sum()+1.e-20)),
        severe_part=float(lengths[severe].sum()/(lengths.sum()+1.e-20)))

def unit(v):return v/(v.norm()+1.e-12)

def optimize(actor,episodes):
    stats=[];gs=[]
    for a,b in zip(episodes[::2],episodes[1::2]):
        g,report=paired_gradient(actor,a,b)
        gs.append(g);stats.append(report)
    raw=sum(gs)
    direction=sum(unit(v) for v in gs)/len(gs)
    check_finite(direction)
    return direction,dict(pair=stats,raw_norm=float(raw.norm()),direction_norm=float(direction.norm()),
        cosine=float(unit(raw)@unit(direction)))

def learn_response(resp,episodes,metered=False):
    losses=[]
    for e in episodes:
        a=e.row['nodes']
        for l,y in zip(e.tape['measured' if metered else 'load'],e.tape['exposure']):
            losses.append(resp.fit(l,y[:len(l)]/7200,a))
    resp.refresh()
    if not np.isfinite(resp.table).all():raise FloatingPointError('physics')
    return float(np.mean(losses))

def save(folder,u,actor,forecast,opt,resp,seed):
    tmp=folder/f'w{u:05d}.tmp'
    torch.save(dict(actor=actor.state_dict(),forecast=forecast.state_dict(),optimizer=opt.state_dict(),
        response=resp.state(),seed=seed,update=u,torch_rng=torch.get_rng_state()),tmp)
    tmp.rename(tmp.with_suffix('.pt'))

def main(argv):
    p=argparse.ArgumentParser()
    p.add_argument('--run',required=True)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--updates',type=int,required=True)
    p.add_argument('--steps',type=int,default=12)
    p.add_argument('--pairs',type=int,default=2)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--lr',type=float,default=.04)
    p.add_argument('--factor',action='store_true')
    p.add_argument('--metered',action='store_true')
    p.add_argument('--renew',action='store_true')
    p.add_argument('--unit',action='store_true')
    p.add_argument('--counts',action='store_true')
    p.add_argument('--work',action='store_true')
    p.add_argument('--context',action='store_true')
    p.add_argument('--extend',action='store_true')
    p.add_argument('--scale',action='store_true')
    args=p.parse_args(argv)
    if args.renew:args.factor='renew'
    if args.scale and not args.context:raise ValueError('scale requires context')
    if args.context and (args.factor or args.unit or args.work or not args.extend):
        raise ValueError('context requires extended draws and raw, unmodified responses')
    if not 1<=args.steps<=336 or args.updates<1 or args.pairs<1:raise ValueError('budget')
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True)
    folder=start(args)
    t0=time.perf_counter()
    actor=ContextActor() if args.context else Actor()
    if args.context:torch.manual_seed(key('fit',args.seed,'forecast'))
    fore=Forecast();resp=Response()
    resp.extend=args.extend
    resp.scale=args.scale
    if args.counts:
        from training.demand192 import Demand
        fore=Demand()
    resp.unit=args.unit
    resp.work=args.work
    opt=torch.optim.AdamW(fore.parameters(),lr=.008,weight_decay=0.)
    save(folder,0,actor,fore,opt,resp,args.seed)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for u in range(1,args.updates+1):
            t=time.perf_counter()
            jobs=[]
            for i in range(args.pairs):
                index=key('fit',args.seed,('estate',u,i))
                s=provision(draw('fit',index))
                tape=s.exogenous(STEP*args.steps)
                for arm in (0,1):
                    jobs.append(pool.submit(rollout,s,tape,actor,fore,resp,u,arm,args))
            episodes=[j.result() for j in jobs]
            for e in episodes:
                np.savez_compressed(folder/f"e{u:05d}_{e.row['index']}_{e.row['arm']}.npz",**e.tape)
                add_json(folder/'episodes.jsonl',e.row)
            forward=time.perf_counter()-t
            # All frozen-policy computations must precede all updates.
            direction,stats=optimize(actor,episodes)
            before=vector(actor)
            vector_to_parameters(before-args.lr*direction,actor.parameters())
            check_finite(vector(actor))
            stats['delta']=float((before-vector(actor)).norm())
            stats['physics_loss']=learn_response(resp,episodes,args.metered)
            stats['demand_loss']=forecast_step(fore,opt,episodes,4)
            save(folder,u,actor,fore,opt,resp,args.seed)
            D=sum(e.row['total'] for e in episodes)/sum(e.row['requests'] for e in episodes)
            stats.update(update=u,delay=D,mean_reward=np.mean([e.row['reward'] for e in episodes]),
                peak=max(e.row['backlog'] for e in episodes),copies=np.mean([e.row['copies'] for e in episodes]),
                rates=np.mean([e.rate.sum((1,2)) for e in episodes]),seconds=time.perf_counter()-t,
                rollouts=forward,cumulative=time.perf_counter()-t0)
            add_json(folder/'updates.jsonl',stats)
            print(u,'cost %.5g peak %d reward %.3f copies %.1f rate %.2f wall %.2f'%
                    (D,stats['peak'],stats['mean_reward'],stats['copies'],stats['rates'],stats['seconds']),flush=True)
    write(folder/'summary.json',dict(wall=time.perf_counter()-t0,updates=args.updates,
        episodes=args.updates*args.pairs*2,deployments=args.updates*args.pairs*2*args.steps))
