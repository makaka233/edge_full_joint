"""REBUILD188. Fresh on-policy trials at constant temperature, no resume path."""
import argparse
from functools import partial
import json
import math
import os
from pathlib import Path
from threading import BoundedSemaphore
from time import monotonic

import numpy as np
import torch

from agents.policy188 import Actor
from simulation.catalog187 import table187
from training.assess178 import _check_action
from training.eval180 import _digest, _directory, _publish
from training.flow187 import World, digest, engine as native_engine
from training.branches188 import rollout
from training.run179 import archive
from agents.control188 import Control
import shutil
from training.run178 import clock, json_data, uniform_seed
from training.run179 import revision
ROOT=Path(__file__).resolve().parents[1]/'runs/results/REBUILD188'
BLOCKS,HORIZON,DRAWS=4,3,6


def engine():
    # Freeze a private, bit-identical copy of the validated, unmodified physics.
    source=native_engine()
    ROOT.mkdir(parents=True,exist_ok=True)
    for obj in (source,source.with_suffix('.json')):
        target=ROOT/obj.name
        if not target.exists():
            part=target.with_name(target.name+'.'+str(os.getpid())+'.tmp')
            shutil.copyfile(obj,part)
            os.replace(part,target)
        if _digest(target)!=_digest(obj):
            raise RuntimeError("mismatched physics")
    return ROOT/source.name


DEV_SEEDS = (188811, 188812, 188813)
MAIN_SEEDS = (188921, 188922, 188923)
SOURCES = (
    'training/deployment.py', 'training/flow187.py','training/branches188.py','agents/control188.py', 'training/run188.py', 'training/eval188.py',
    'training/flow179.py', 'training/run178.py', 'training/run179.py',
    'training/assess178.py', 'training/eval180.py', 'simulation/agentd_env.py',
    'simulation/build187.py', 'simulation/catalog184.py', 'simulation/catalog185.py', 'simulation/catalog187.py', 'simulation/edge184/operators.json',
    'agents/policy188.py', 'agents/reach178.py',
)


def provenance(dll):
    manifest = dll.with_suffix('.json')
    info = json.loads(manifest.read_text('utf8'))
    if info['sha256'] != _digest(dll):
        raise ValueError('engine and manifest disagree')
    return dict(version=revision(), dll=dll.name, dll_sha256=info['sha256'],
                sources={name:_digest(Path(name)) for name in SOURCES},
                native=info['sources'], started=clock(), torch=str(torch.__version__),
                table_sha256=digest(table187()), manifest_sha256=_digest(manifest),
                queue_definition='excess residence above exclusive whole-resource service',
                served_definition='work divided by aggregate physical rate')


def coefficients(delta,m):
    """Cost convention. The first two entries are the real matched pair."""
    m=np.asarray(m,dtype=np.float64)
    if m.ndim!=1 or len(m)<2 or not np.isfinite(m).all():
        raise ArithmeticError('control samples')
    c=(m-m.mean())/(len(m)-1)
    half=.5*(delta-(m[0]-m[1]))
    c[0]+=half
    c[1]-=half
    return c


def unique_records(paths):
    return list(paths[0])+[x for j,h in enumerate(paths[1:]) for x in h[j:]]


def observed_kl(net,behavior):
    divergence=[]
    for s,prev,act,logs in behavior:
        _,after=net.score(s,prev,act,laws=True)
        change=0.
        for a,b in zip(logs,after):
            valid=torch.isfinite(a)
            if torch.isnan(b).any() or not torch.equal(valid,torch.isfinite(b)):
                raise ArithmeticError('changed support')
            change+=float((a[valid].exp()*(a[valid]-b[valid])).sum())
        if change < -1.e-8 or not math.isfinite(change):
            raise ArithmeticError('invalid KL')
        divergence.append(max(0.,change))
    return divergence


def check_parameters(opt):
    for g in opt.param_groups:
        for p in g['params']:
            if not torch.isfinite(p).all() or any(torch.is_tensor(x) and not torch.isfinite(x).all()
                    for x in opt.state[p].values()):
                raise FloatingPointError("invalid parameter or optimizer state")


class Trial:
    def __init__(self,seed,variant):
        self.seed=seed
        torch.manual_seed(seed)
        self.net=net=Actor(variant)
        self.k=0
        groups=[dict(params=[net.linear],lr=.018)]
        if variant=='graph':
            groups.extend([dict(params=[net.site],lr=.008),
                dict(params=[p for name,p in net.named_parameters()
                    if name not in ('linear','site')],lr=.0016)])
        self.opt=torch.optim.RMSprop(groups,alpha=.9,eps=1.e-7,momentum=0.,foreach=False)
        torch.manual_seed(uniform_seed(188,seed,0,5))
        self.critic=Control()
        self.fit=torch.optim.Adam(self.critic.parameters(),lr=.003,foreach=False)
        self.params=list(net.parameters())
        if set(self.params).intersection(self.critic.parameters()):
            raise AssertionError('shared critic parameters')

    def checkpoint(self,directory):
        name=f'step_{self.k:04d}.pt'
        tmp=directory/(name+'.tmp')
        state=dict(net=self.net.state_dict(),optimizer=self.opt.state_dict(),
                   variant=self.net.variant,step=self.k,control=self.critic.state_dict(),
                   fit=self.fit.state_dict())
        torch.save(state,tmp)
        os.replace(tmp,directory/name)
        return name

    def matched(self,paths,t,cohort):
        a,b=paths[0][t],paths[t+1][t]
        s,prev=a['s'],a['prev']
        # Restore neither a model nor a past action. Extra actions are
        # independent draws, used only to integrate a frozen control variate.
        acts=[a['action'],b['action']]
        for j in range(2,DRAWS):
            keys=np.random.SeedSequence([188,self.seed,8,self.k+1,t,j]).generate_state(2)
            acts.append(self.net.draw(s,int(keys[0]),prev,categorical_seed=int(keys[1])))
        with torch.no_grad():
            pred=self.critic(s,prev,np.stack([v['x'] for v in acts])).double().expm1()
            count=a['y']['windows'].sum()
            approx=pred.sum(1).numpy()*(count/cohort/1000.)
        # Given the exogenous tapes the normalizer is independent of every
        # deployment. Include backlog recovery and the one terminal settlement.
        cost=lambda h:math.fsum(r['y']['cost'] for r in h[t:])/cohort
        diff=cost(paths[0])-cost(paths[t+1])
        coef=coefficients(diff,approx)
        truth=(a['y']['dwell']-b['y']['dwell'])/cohort
        guessed=(pred[0]-pred[1]).numpy()*(count/cohort/1000.)
        diagnostic=dict(gap=diff,current=float(truth.sum()),predicted=float(guessed.sum()),
                        sq=float(truth@truth),sq_error=float((guessed-truth)@(guessed-truth)),
                        weights=coef.tolist(),model=approx.tolist())
        return s,prev,acts,coef,diagnostic

    def learn(self,tracks,cohort):
        self.opt.zero_grad(set_to_none=True)
        self.critic.eval()
        diagnostic=[]
        behavior=[]
        err=0.
        surrogate=plain=0.
        for t in range(3):
            s,prev,acts,c,d=self.matched(tracks,t,cohort)
            diagnostic.append(d)
            for j,act in enumerate(acts):
                _check_action(act)
                lp,laws=self.net.score(s,prev,act,laws=True)
                err=max(err,float(np.abs(lp.detach().numpy()-act['logp']).max()))
                if j<2:
                    behavior.append((s,prev,act,laws))
                    plain=plain+lp.sum()*float((.5-j)*d['gap'])
                surrogate=surrogate+lp.sum()*float(c[j])
        if not math.isfinite(err) or err>1.e-7:
            raise ArithmeticError('policy gradient replay mismatch')
        raw=torch.cat([x.flatten() for x in torch.autograd.grad(plain,self.params,retain_graph=True)])
        surrogate.backward()
        grad=torch.cat([p.grad.flatten() for p in self.params])
        if not torch.isfinite(grad).all() or not torch.isfinite(raw).all():
            raise ArithmeticError('nonfinite policy gradient')
        norms=[float(torch.cat([p.grad.flatten() for p in g['params']]).norm()) for g in self.opt.param_groups]
        old=[p.detach().clone() for p in self.params]
        self.opt.step()
        check_parameters(self.opt)
        self.k+=1
        with torch.no_grad():
            shift=[p-q for p,q in zip(self.params,old)]
            for power in range(25):
                scale=2.**(-power)
                if power:
                    for p,q,d in zip(self.params,old,shift):
                        p.copy_(q+scale*d)
                divergence=observed_kl(self.net,behavior)
                mean_kl=float(np.mean(divergence))
                if not power:
                    initial_kl=mean_kl
                if mean_kl<=.15:
                    break
            else:
                raise ArithmeticError('failed empirical KL check')
            delta=torch.cat([(p-q).flatten() for p,q in zip(self.params,old)])
            move=float(delta.norm())
        if not math.isfinite(move):
            raise ArithmeticError('nonfinite parameter displacement')
        # No current labels enter the control before the policy is updated.
        self.critic.train()
        self.fit.zero_grad(set_to_none=True)
        losses=[]
        items=unique_records(tracks)
        for rec in items:
            y=rec['y']
            pred=self.critic(rec['s'],rec['prev'],rec['action']['x'][None])
            target=torch.as_tensor(y['dwell'][None]*(1000./y['windows'].sum()),dtype=pred.dtype)
            loss=self.critic.loss(pred,target)
            losses.append(float(loss.detach()))
            (loss/len(items)).backward()
        cn=torch.nn.utils.clip_grad_norm_(self.critic.parameters(),5.,error_if_nonfinite=True)
        if not torch.equal(grad,torch.cat([p.grad.flatten() for p in self.params])):
            raise ArithmeticError("control label leaked into actor")
        self.fit.step()
        check_parameters(self.fit)
        return dict(replay=err,temperature=1.,raw_norm=norms,displacement=move,
                    control_loss=float(np.mean(losses)),control_norm=float(cn),paired=diagnostic,
                    base_norm=float(raw.norm()),corrected_norm=float(grad.norm()),
                    correction_norm=float((grad-raw).norm()),linear_change=float(grad@delta),
                    base_change=float(raw@delta),initial_kl=initial_kl,final_kl=mean_kl,
                    update_scale=scale,max_kl=max(divergence),extra_draws=3*(DRAWS-2),
                    entropy=float(np.mean([a['entropy'].sum() for _,_,a,_ in behavior])))


def iterate(trial,dll,folder,args,live=None,previous=None,*,world):
    start=monotonic()
    k=trial.k+1
    stream,offset=divmod(k-1,BLOCKS)
    scene=uniform_seed(188,args.seed,stream,0)
    block=dict(start=3*offset,limit=3*BLOCKS,h=3,carrier=0 if offset+1<BLOCKS else None)
    if not offset:
        if live is not None or previous is not None:
            raise RuntimeError('old state at cold start')
        live=world(dll,scene,block['limit'])
    with live:
        paths,nxt,carry,audit=rollout(trial.net,live,previous,experiment=188,seed=args.seed,
                                     step=k,block=block)
    elapsed=monotonic()-start
    src=audit['start_metrics']
    new=audit['arrivals']
    assert new%4==0
    n=new//4+src['pending']
    totals=[h[-1]['y']['delay']-src['delay'] for h in paths]
    diag=trial.learn(paths,n)
    stats=archive(folder/f'episode_{k:04d}.npz',paths)
    cost=stats['request_s']+4*src['age']
    if not math.isclose(cost,sum(totals),abs_tol=.001,rel_tol=3.e-8):
        raise ArithmeticError('terminal cost')
    # Reward averages complete paths. Utilization of the simulator and
    # counts of overload events exclude duplicated prefix records.
    records=unique_records(paths)
    assert len({id(x) for x in records})==9
    pending=[v['y']['boundary_pending'] for v in records]
    copies=np.stack([v['action']['x'] for v in records]).sum(2)
    stats.update(scored=9,pending_peak=int(max(pending)),pending_10k=int(sum(i>10000 for i in pending)),
                 full_history=sum(int(v['s']['valid'].all()) for v in records),
                 forced=int(sum(v['action']['forced'] for v in records)),
                 copies=copies.mean(0).tolist(),mean_k=float(copies.sum(1).mean()))
    path=trial.checkpoint(folder)
    mean=cost/(4*n)
    row=dict(**diag,**stats,reward=-mean,mean_s=mean,arrivals=4*n,completed=4*n,
             new_arrivals=new,inherited=4*src['pending'],inherited_age_s=4*src['age'],
             total_delay_s=cost,individual=[v/n for v in totals],length=9,extra=audit['extra'],
             paths=4,main_s=totals[0]/n,stream=stream,block=block,check=audit,step=k,seed=scene,
             checkpoint=path,utc=clock(),collection=elapsed,periods=3,seconds=monotonic()-start)
    return row,nxt,carry


def main(entry):
    p=argparse.ArgumentParser()
    p.add_argument('command',choices=['train188','verify188'])
    p.add_argument('--run',required=True)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--variant',choices=['graph','pair'],required=True)
    p.add_argument('--updates',type=int,default=2048)
    p.add_argument('--mode',type=int,default=14,choices=[14])
    p.add_argument('--workers',type=int,default=5,
                   help='maximum simultaneous native steps (four scoring branches plus one carry)')
    args=p.parse_args(entry)
    if args.workers<1:
        p.error('workers must be positive')
    if args.seed<0 or not 1<=args.updates<=4096:
        p.error('expected positive horizon and nonnegative seed')
    check=args.command=='verify188'
    if check:
        args.updates=2
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    folder=_directory(ROOT,args.run)
    if folder.exists():
        raise FileExistsError(folder)
    dll=engine()
    folder.mkdir()
    tag=uniform_seed(188,args.seed,0,2)
    trial=Trial(tag,args.variant)
    meta=provenance(dll)
    scenes=[uniform_seed(188,args.seed,k,0) for k in range((args.updates+BLOCKS-1)//BLOCKS)]
    reserved=set(DEV_SEEDS+MAIN_SEEDS)
    if len(set(scenes))!=len(scenes) or set(scenes)&reserved:
        raise ValueError('external seed collision')
    initial=trial.checkpoint(folder)
    meta.update(init='random',parameters=sum(z.numel() for z in trial.net.parameters()),
                control_parameters=sum(z.numel() for z in trial.critic.parameters()),config=vars(args),initial_seed=tag,scenes=scenes,rng_experiment=188,
                initial_sha256=_digest(folder/initial))
    _publish(folder/'run.json',meta)
    current=previous=None
    # The fixed four-arm experiment and independent carry are unaffected
    # by lowering the concurrency limit. All forks share this gate.
    gate=BoundedSemaphore(args.workers) if args.workers<5 else None
    table=table187()
    if digest(table)!=meta['table_sha256']:
        raise ValueError('workload changed during startup')
    factory=partial(World,mode=args.mode,work_gate=gate,table=table)
    t0=monotonic()
    try:
        for k in range(1,args.updates+1):
            row,current,previous=iterate(trial,dll,folder,args,current,previous,
                                         world=factory)
            if row['seed']!=scenes[(k-1)//BLOCKS] or row['length']!=9:
                raise ArithmeticError('unexpected scene or realized interaction budget')
            row.update(elapsed=monotonic()-t0,deployments=9*k,mode=args.mode,
                       checkpoint_sha256=_digest(folder/row['checkpoint']),
                       trace_sha256=_digest(folder/row['trace']))
            json_data(folder/'updates.jsonl',row,True)
            json_data(folder/'latest.json',row)
            print(k,row['mean_s'],row['pending_peak'],row['mean_k'],row['replay'],
                  int(row['elapsed']),flush=True)
            if check:
                from agents.policy188 import load
                from training.run179 import read_tracks
                model=load(folder/f'step_{k-1:04d}.pt')
                for h in read_tracks(folder/row['trace']):
                    for r in h:
                        b=model.draw(r['s'],r['seed'],r['prev'],r['sign'],categorical_seed=r['category'])
                        for key in ('logp','logz','x','z','actions'):
                            np.testing.assert_array_equal(r['action'][key],b[key])
    finally:
        if current is not None:
            current.close()
    _publish(folder/'complete.json',dict(steps=trial.k,deployments=trial.k*9,
                                         checkpoint_sha256=row['checkpoint_sha256'],
                                         elapsed=monotonic()-t0,ended=clock()))
