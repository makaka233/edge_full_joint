"""REBUILD192: physical joint clocks. No existing model, deployments or optimizer are inputs."""
import argparse
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import json
import time

import numpy as np
import torch
from torch import nn

from simulation.catalog192 import M, BUS, key, draw, provision
from simulation.world192 import STEP, OUT
from training.agent192 import estimate, features, sample
from training.noise192 import race
from training.clockscore192 import ClockArm
from training import admission192 as admission, ensemble192 as ensemble
from training.field192 import initial
from training.management192 import config
from training.run192 import start, write
from research.REBUILD192.paired_runs import require


class Trigger(nn.Module):
    """Binary hold/call policy; parameters do not enter the D or S probabilities."""
    def __init__(self):
        super().__init__()
        self.where=nn.Sequential(nn.Linear(18,12),nn.SiLU())
        self.choose=nn.Sequential(nn.Linear(3*12+10,12),nn.SiLU(),nn.Linear(12,1))
        self.double()

    def forward(self,z,telemetry):
        if (z.ndim!=3 or z.shape[0]!=M or z.shape[1]<1 or z.shape[2]!=18 or
                telemetry.shape!=(10,) or not z.isfinite().all() or not telemetry.isfinite().all()):
            raise ValueError('trigger observation')
        installed=z[:,:,12]
        if (not ((installed==0)|(installed==1)).all() or not installed.any(1).all()):
            raise ValueError('T requires an installed deployment')
        h=self.where(z)
        held=(h*installed[...,None]).sum(1)/installed.sum(1,keepdim=True)
        pooled=torch.cat((h.mean((0,1)),held.mean(0),held.amax(0),telemetry))
        call=self.choose(pooled)
        return torch.cat((torch.zeros_like(call),call))


def observe(w,rate,age):
    """Age is measured from the last actual X change in two-hour opportunities."""
    require(w.last is not None and 0<w.t<w.end and w.t%STEP==0 and 0<age<=w.t//STEP,
            'T cannot act on setup, during drain, or between opportunities')
    previous=w.out[w.t-STEP:w.t]
    # Frame columns 8:11 book whole visits upon completion. A visit that
    # straddles this boundary contributes only its overlap with these 8
    # frames. World.advance integrates each queue, plus image wait, in seconds.
    arrival=previous[:,0].sum()
    n=w.s.n
    radio=n+w.s.edges
    require(len(w.exposure)==w.t//STEP, 'one exposure per T opportunity')
    area=w.exposure[-1]
    require(area.shape==(radio+w.history.shape[1]+1,) and np.isfinite(area).all()
            and (area>=0).all(), 'T resource exposure')
    spent=np.array([area[:n].sum(),area[n:radio].sum(),area[radio:-1].sum(),area[-1]])
    require(np.isclose(spent.sum(),previous[:,3].sum(),rtol=2.e-8,atol=1.e-7),
            'T interval area conservation')
    previous_rates=w.history[w.t-STEP:w.t].sum(0)/7200.
    telemetry=np.array([2*age,arrival/7200.,float(previous[-1,4]),*list(spent/7200.),
                      rate.sum(),
                      np.abs(rate-previous_rates).sum(),np.max(np.abs(rate-previous_rates))])
    require(np.isfinite(telemetry).all() and (telemetry>=0).all(), 'telemetry')
    return features(w,rate),torch.from_numpy(np.log1p(telemetry))


def trigger(actor,z,telemetry,*,step,seed):
    """Sample and score exactly one T action, with neither temperature nor forced holds."""
    with torch.no_grad():
        logits=actor(z,telemetry).numpy()
    require(logits.shape==(2,) and np.isfinite(logits).all(), 'finite T logits')
    chosen=int(np.argmax(logits+race(np.random.default_rng(seed),2)))
    with torch.enable_grad():
        lp=actor(z,telemetry).log_softmax(0)[chosen]
        score=torch.cat([v.flatten() for v in torch.autograd.grad(lp,tuple(actor.parameters()))]).numpy()
    logp=float(lp.detach())
    require(np.isfinite(score).all() and np.isfinite(logp) and
            abs(logp-(logits[chosen]-np.logaddexp.reduce(logits)))<=1.e-7,'T replay')
    return dict(kind='T',step=step,seed=seed,ids=np.array([chosen],np.int64),lp=np.array([logp]),
                scores=score[None],masks=np.packbits([[1,1]],axis=1),logits=logits)


def fingerprint(items):
    h=sha256()
    for item in items:
        a=np.ascontiguousarray(item)
        require(a.dtype.kind in 'biuf' and np.isfinite(a).all(), 'fingerprint')
        h.update(repr((a.shape,a.dtype.str)).encode())
        h.update(a.tobytes())
    return h.hexdigest()


@dataclass
class Frozen:
    d: nn.Module
    t: Trigger
    s: np.ndarray
    prediction: nn.Module
    response: object
    counts: np.ndarray
    population: np.ndarray

    def stamp(self):
        parts=[p.detach().numpy() for m in (self.d,self.t,self.prediction)
               for p in m.parameters()]
        return fingerprint([*parts,self.s,self.counts,self.population,self.response.table])


def fresh(seed):
    d,prediction,opt,response=initial(seed)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(key('fit',seed,'joint-T-init'))
        time_actor=Trigger()
    sched=np.random.default_rng(key('fit',seed,'joint-S-init')).normal(0.,.25,64)
    return Frozen(d,time_actor,sched,prediction,response,np.empty((0,8),np.int64),
                  np.empty((0,8,2),np.int64)),opt


@torch.no_grad()
def rollout(engine, model, estate, tape, arm, seed):
    from research.REBUILD192 import stream_engine as native, s_proof, path_score
    s=estate
    steps=len(tape[0])//STEP
    require(steps>=2 and len(tape[0])==steps*STEP and arm in (0,1), 'shape or arm')
    domain=('jointscore',seed)
    stream=key(s.split,s.index,('S',domain))
    stamp=model.stamp()
    external=fingerprint([s.work,s.mb,s.route,s.dst,s.ram,s.disk,s.entry,*tape])
    opening=admission.sensor(s)
    forecast=admission.Opening(model.prediction,opening,admission.weights(model.population,model.counts))
    data={name:[] for name in ('trigger','x','state','counts','rates','measured','pins','age','changed')}
    decisions=[]
    last=0
    lost=0
    span=0.
    replay=0.
    start_wall=time.perf_counter()
    native_time=0.
    with engine.World(s,steps*STEP,tape=tape,management=config(s,100.),
                      dispatch=domain,neural=model.s) as w:
        s_proof.setup(engine,w,'scored',arm,False,None)
        for k in range(steps):
            rate=estimate(forecast,w.history[:w.t]).double().numpy()
            data['rates'].append(rate)
            data['pins'].append(w.pins.copy())
            age=k-last
            data['age'].append(age)
            if k:
                tick=trigger(model.t,*observe(w,rate,age),step=k,seed=key(s.split,s.index,('trigger',seed,arm,k)))
                decisions.append(tick)
                fire=int(tick['ids'][0])
            else:
                fire=-1
            data['trigger'].append(fire)
            if fire:
                d_key=key(s.split,s.index,('actor',seed,arm,k))
                rng=np.random.default_rng(d_key)
                if k:
                    tr=sample(w,model.d,model.response,rate,rng)
                else:
                    market,market_ids=ensemble.integrate(s.split,s.index,model.counts,rate.sum(0))
                    tr,_=ensemble.policy(w,model.d,model.response,rate,rng,market)
                mark=path_score.fold_path(model.d,tr,step=k,seed=d_key)
                lost+=tr.underflow
                span=max(span,tr.max_range)
                del tr
                decisions.append(mark)
                replay=max(mark.replay_error,replay)
                x=mark.x
            else:
                x=w.previous.copy()
            changed=bool(k and not np.array_equal(w.previous,x))
            data['changed'].append(changed)
            if changed:
                last=k
            data['x'].append(x)
            base=w.residual[:,1].copy()
            tick=time.perf_counter()
            w.advance(x)
            native_time+=time.perf_counter()-tick
            if fire:
                mark.check_execution(w.previous)
            installed,_,state,counts=native.native_state(w)
            np.testing.assert_array_equal(x,installed)
            data['state'].append(state)
            data['counts'].append(counts)
            accepted=w.last[0][:,1]
            cap=w.caps[w.t-STEP:w.t].sum(0)*900.
            data['measured'].append(((base+accepted)/cap)[:s.n+s.edges])
        row,stats,_,ties=s_proof.end(engine,w,'scored',False)
        arrays={name:np.stack(values) for name,values in data.items()}
        arrays.update(history=w.history,frame=w.out,hist=w.hist,pulls=np.stack(w.pulls),
                      exposure=np.stack(w.exposure),resources=w.resources_sum,pairs=w.pairs_sum,
                      opening=opening,market=market,indices=market_ids)
        np.testing.assert_array_equal(w.pairs_sum[:,:,0].sum(1),w.history.sum((0,1))[BUS])
        require(stamp==model.stamp() and not counts[6:].any(),'mutated policy or captured events')
    n=int(np.count_nonzero(arrays['trigger']))
    row.update(split=s.split,index=s.index,steps=steps,arm=arm,seed=seed,nodes=s.n,opportunities=steps-1,
               calls=n-1,changes=int(arrays['changed'].sum()),replay_error=replay,
               copies=float(arrays['x'].sum((1,2)).mean()),ties=ties,max_logit_spread=span,
               exp_underflow=lost,raw_return=-row['total'],wall_s=time.perf_counter()-start_wall,
               engine_s=native_time)
    return ClockArm(arrays,tuple(decisions),row,stats,external,stamp,stream,arm)


def counts_of(model):
    return (sum(p.numel() for p in model.t.parameters()),sum(p.numel() for p in model.d.parameters()),len(model.s))


def paired(engine, model, split, index, steps, seed):
    from research.REBUILD192.path_score import score_pair
    estate=provision(draw(split,index))
    tape=estate.exogenous(steps*STEP)
    a,b=(rollout(engine,model,estate,tape,side,seed) for side in (0,1))
    widths=counts_of(model)
    result=score_pair(a,b,t_width=widths[0],s_width=widths[2])
    require(result.paired.shape==(sum(widths),),'blocks')
    return a,b,result


def snapshot(folder):
    """Keep the source manifest for the private S implementation separate."""
    from research.REBUILD192 import stream_engine, path_score, s_proof
    from training import clockscore192
    engine=stream_engine.independent(folder/'native')
    binary,info=stream_engine.build_record(engine)
    inputs={Path(m.__file__).name:sha256(Path(m.__file__).read_bytes()).hexdigest()
            for m in (stream_engine,path_score,s_proof,clockscore192)}
    write(folder/'engine.json',dict(file=binary.relative_to(folder).as_posix(),build=info,inputs=inputs))
    return engine


def receipt(arm):
    stages=[v for v in arm.visits if not isinstance(v,dict)]
    times=[v for v in arm.visits if isinstance(v,dict)]
    return {**arm.arrays,
            'd_steps':np.array([v.step for v in stages]),
            'd_count':np.array([len(v.ids) for v in stages]),
            'd_seed':np.array([v.seed for v in stages],dtype=np.uint64),
            'd_score':np.stack([v.score for v in stages]),
            'd_lps':np.concatenate([v.lp for v in stages]),
            'd_choices':np.concatenate([v.ids for v in stages]),
            'd_forced':np.concatenate([v.forced for v in stages]),
            't_steps':np.array([v['step'] for v in times]),
            't_seed':np.array([v['seed'] for v in times],dtype=np.uint64),
            't_logits':np.stack([v['logits'] for v in times]),
            't_lps':np.concatenate([v['lp'] for v in times]),
            't_score':np.concatenate([v['scores'] for v in times])}


def evidence(folder,name,arm):
    target=folder/(name+'.npz')
    require(not target.exists(),'archive collision')
    np.savez_compressed(target,**receipt(arm))
    return dict(row=arm.row,policy=arm.policy_id,external=arm.external_id,
                stream=arm.s_key,side=arm.s_arm,s_report=arm.s_report,
                sha256=sha256(target.read_bytes()).hexdigest())


def check_duplicate(a,b):
    require((a.policy_id,a.external_id,a.s_key,a.s_arm)==
            (b.policy_id,b.external_id,b.s_key,b.s_arm),'stream provenance')
    for key,value in a.row.items():
        if key not in ('engine_s','wall_s'):
            np.testing.assert_array_equal(value,b.row[key])
    left,right=receipt(a),receipt(b)
    require(set(left)==set(right) and set(a.s_report)==set(b.s_report),'fields')
    for side,other in ((left,right),(a.s_report,b.s_report)):
        for key,value in side.items():
            np.testing.assert_array_equal(value,other[key],err_msg=key)


def parts(gradient,widths):
    require(gradient.shape==(sum(widths),) and np.isfinite(gradient).all(),'nonfinite blocks')
    return np.split(gradient,np.cumsum(widths)[:-1])


def statistics(g,widths):
    effect={}
    for name,a,b in zip(('T','D','S'),parts(g.raw,widths),parts(g.paired,widths)):
        n,m=np.linalg.norm(a),np.linalg.norm(b)
        effect[name]=dict(raw=n,paired=m,cosine=float((a/n)@(b/m)) if n and m else None)
    return effect


def calibration(folder):
    # Physical interface only. No update or model selection.
    engine=snapshot(folder)
    runs=[]
    seed=1932201
    model,_=fresh(seed)
    sizes=counts_of(model)
    for index in (19322000,19322001):
        t=time.perf_counter()
        a,b,grads=paired(engine,model,'audit',index,36,seed)
        elapsed=time.perf_counter()-t
        replicas=[]
        for item in (a,b):
            replicas.append(evidence(folder,f'{index}_{item.s_arm}',item))
        np.savez_compressed(folder/f'{index}_gradient.npz',raw=grads.raw,paired=grads.paired,
            all_costs=grads.raw_intervals,baseline_costs=grads.paired_intervals)
        t=time.perf_counter()
        twin,_=fresh(seed)
        estate=provision(draw('audit',index))
        tape=estate.exogenous(36*STEP)
        for arm in (a,b):
            check_duplicate(arm,rollout(engine,twin,estate,tape,arm.s_arm,seed))
        repeated=time.perf_counter()-t
        row=dict(index=index,seed=seed,steps=36,widths=sizes,gradient=statistics(grads,sizes),
                 seconds=elapsed,repeat_seconds=repeated,arms=replicas,requests=grads.requests)
        write(folder/f'{index}.json',row)
        runs.append(row)
        print(index,grads.requests,elapsed,repeated,row['gradient'],flush=True)
    write(folder/'summary.json',dict(untrained=True,updates=0,systems=runs))


def main(argv):
    cli=argparse.ArgumentParser(allow_abbrev=False)
    cli.add_argument('--run',required=True)
    args=cli.parse_args(argv)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    calibration(start(args))
