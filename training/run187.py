"""REBUILD187. Fresh on-policy trials at constant temperature, no resume path."""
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

from agents.policy187 import Actor
from simulation.catalog187 import table187
from training.assess178 import _check_action
from training.eval180 import _digest, _directory, _publish
from training.flow187 import ROOT, World, digest, engine
from training.run178 import clock, json_data, returns, uniform_seed
from training.run179 import revision
from training.run180 import BLOCKS, HORIZON, iterate

DEV_SEEDS = (187811, 187812, 187813)
MAIN_SEEDS = (187921, 187922, 187923)
SOURCES = (
    'training/deployment.py', 'training/flow187.py', 'training/run187.py', 'training/eval187.py',
    'training/flow179.py', 'training/run178.py', 'training/run179.py', 'training/run180.py',
    'training/assess178.py', 'training/eval180.py', 'simulation/agentd_env.py',
    'simulation/build187.py', 'simulation/catalog184.py', 'simulation/catalog185.py', 'simulation/catalog187.py', 'simulation/edge184/operators.json',
    'agents/policy187.py', 'agents/reach178.py',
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


def norm_step(opt, groups, limit):
    norms=[]
    for g in groups:
        norm=torch.nn.utils.clip_grad_norm_(g['params'],limit,foreach=False,error_if_nonfinite=True)
        norms.append(float(norm))
    opt.step()
    for v in opt.state.values():
        if any(torch.is_tensor(t) and not torch.isfinite(t).all() for t in v.values()):
            raise FloatingPointError('invalid Adam state')
    return norms


class Trial:
    def __init__(self,seed,variant):
        torch.manual_seed(seed)
        self.net=net=Actor(variant)
        self.k=0
        groups=[dict(params=[net.linear],rate=.035)]
        if variant=='graph':
            groups.extend([dict(params=[net.site],rate=.015),
                dict(params=[p for name,p in net.named_parameters()
                    if name not in ('linear','site')],rate=.002)])
        self.opt=torch.optim.Adam(groups,betas=(.9,.99),foreach=False)
        policy={id(z) for group in groups for z in group['params']}
        assert policy=={id(z) for z in net.parameters() if z.requires_grad}

    def checkpoint(self,directory):
        name=f'step_{self.k:04d}.pt'
        tmp=directory/(name+'.tmp')
        state=dict(net=self.net.state_dict(),optimizer=self.opt.state_dict(),
                   variant=self.net.variant,step=self.k)
        torch.save(state,tmp)
        os.replace(tmp,directory/name)
        return name

    def learn(self,tracks,cohort):
        _,a=returns(tracks)
        adv=a.sum(-1)*(1.e8/cohort)
        n=len(tracks)
        self.opt.zero_grad(set_to_none=True)
        err=0.
        entropy=[]
        behavior=[]
        for i,h in enumerate(tracks):
            for t,item in enumerate(h):
                s,prev,act=item['s'],item['prev'],item['action']
                _check_action(act)
                law,logd=self.net.score(s,prev,act,laws=True)
                behavior.append((s,prev,act,logd))
                err=max(err,float(np.abs(law.detach().numpy()-act['logp']).max()))
                entropy.append(float(np.sum(act['entropy'])))
                (law.sum()*float(adv[i,t]/n)).backward()
        if not math.isfinite(err) or err>1.e-7:
            raise ArithmeticError('policy gradient replay mismatch')
        for group in self.opt.param_groups:
            group['lr']=group['rate']/math.sqrt(1.+self.k/1024.)
        old=[z.detach().clone() for z in self.net.parameters()]
        norms=norm_step(self.opt,self.opt.param_groups,2.)
        self.k+=1
        with torch.no_grad():
            shift=[p-q for p,q in zip(self.net.parameters(),old)]
            initial_kl=None
            # Estimate trajectory KL on the observed old-policy prefixes.
            # Node laws are conditional on the stage actually sampled.
            for power in range(21):
                scale=2.**(-power)
                if power:
                    for p,q,d in zip(self.net.parameters(),old,shift):
                        p.copy_(q+scale*d)
                divergence=[]
                for s,prev,act,logs in behavior:
                    _,logs2=self.net.score(s,prev,act,laws=True)
                    change=0.
                    for a,b in zip(logs,logs2):
                        valid=torch.isfinite(a)
                        if torch.isnan(b).any() or not torch.equal(valid,torch.isfinite(b)):
                            raise ArithmeticError('changed support')
                        change+=float((a[valid].exp()*(a[valid]-b[valid])).sum())
                    if change < -1.e-8 or not math.isfinite(change):
                        raise ArithmeticError('invalid KL')
                    divergence.append(max(0.,change))
                mean_kl=float(np.mean(divergence))
                if initial_kl is None:
                    initial_kl=mean_kl
                if mean_kl<=.5:
                    break
            else:
                raise ArithmeticError('failed empirical KL check')
            move=float(torch.cat([(p-q).flatten() for p,q in zip(self.net.parameters(),old)]).norm())
            if not math.isfinite(move):
                raise ArithmeticError('non-finite update')
        return None,dict(replay=err,temperature=1.,raw_norm=norms,displacement=move,
                         learning_rates=[g['lr'] for g in self.opt.param_groups],
                         initial_kl=initial_kl,final_kl=mean_kl,update_scale=scale,max_kl=max(divergence),
                         adv_rms=float(np.sqrt(np.mean(adv**2))),entropy=float(np.mean(entropy)))


def main(entry):
    p=argparse.ArgumentParser()
    p.add_argument('command',choices=['train187','verify187'])
    p.add_argument('--run',required=True)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--variant',choices=['graph','pair'],required=True)
    p.add_argument('--updates',type=int,default=1536)
    p.add_argument('--mode',type=int,default=14,choices=[13,14,15])
    p.add_argument('--workers',type=int,default=5,
                   help='maximum simultaneous native steps (four scoring branches plus one carry)')
    args=p.parse_args(entry)
    if args.workers<1:
        p.error('workers must be positive')
    if args.seed<0 or not 1<=args.updates<=4096:
        p.error('expected positive horizon and nonnegative seed')
    check=args.command=='verify187'
    if check:
        args.updates=2
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    folder=_directory(ROOT,args.run)
    if folder.exists():
        raise FileExistsError(folder)
    dll=engine()
    folder.mkdir()
    tag=uniform_seed(187,args.seed,0,2)
    trial=Trial(tag,args.variant)
    meta=provenance(dll)
    scenes=[uniform_seed(187,args.seed,k,0) for k in range((args.updates+BLOCKS-1)//BLOCKS)]
    reserved=set(DEV_SEEDS+MAIN_SEEDS)
    if len(set(scenes))!=len(scenes) or set(scenes)&reserved:
        raise ValueError('external seed collision')
    initial=trial.checkpoint(folder)
    meta.update(init='random',parameters=sum(z.numel() for z in trial.net.parameters()),
                config=vars(args),initial_seed=tag,scenes=scenes,rng_experiment=187,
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
                                         world=factory,experiment=187)
            if row['seed']!=scenes[(k-1)//BLOCKS] or row['length']!=4*HORIZON:
                raise ArithmeticError('unexpected scene or realized interaction budget')
            row.update(elapsed=monotonic()-t0,deployments=4*HORIZON*k,mode=args.mode,
                       checkpoint_sha256=_digest(folder/row['checkpoint']),
                       trace_sha256=_digest(folder/row['trace']))
            json_data(folder/'updates.jsonl',row,True)
            json_data(folder/'latest.json',row)
            print(k,row['mean_s'],row['pending_peak'],row['mean_k'],row['replay'],
                  int(row['elapsed']),flush=True)
            if check:
                from agents.policy187 import load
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
    _publish(folder/'complete.json',dict(steps=trial.k,deployments=trial.k*4*HORIZON,
                                         checkpoint_sha256=row['checkpoint_sha256'],
                                         elapsed=monotonic()-t0,ended=clock()))
