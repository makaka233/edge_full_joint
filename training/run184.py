"""Finite-horizon on-policy training of Agent-D without deployment scores."""
import argparse
from functools import partial
import json
import math
import os
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from agents.policy184 import Actor
from training.assess178 import _check_action
from training.eval180 import _digest, _directory, _publish
from training.flow184 import ROOT, World, engine
from training.run178 import clock, json_data, returns, uniform_seed
from training.run180 import iterate
from training.run183 import provenance as base_provenance


def provenance(dll):
    info=base_provenance(dll)
    for name in ('agents/policy184.py','training/flow184.py','training/run184.py',
                 'training/eval184.py','training/assess178.py','simulation/agentd_env.py',
                 'simulation/catalog184.py','simulation/build184.py','simulation/edge184/operators.json'):
        info['sources'][name]=_digest(Path(name))
    return info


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
        groups=[]
        if net.pair.requires_grad:
            groups.append(dict(params=[net.pair],rate=.14))
        groups.append(dict(params=[net.stop,net.repeats],rate=.035))
        if variant!='pair':
            groups.append(dict(params=[p for name,p in net.named_parameters()
                                       if name not in ('pair','stop','repeats')],rate=.002))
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
        for i,h in enumerate(tracks):
            for t,item in enumerate(h):
                s,prev,act=item['s'],item['prev'],item['action']
                _check_action(act)
                law=self.net.score(s,prev,act)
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
            move=float(torch.cat([(p-q).flatten() for p,q in zip(self.net.parameters(),old)]).norm())
            if not math.isfinite(move):
                raise ArithmeticError('non-finite update')
        return None,dict(replay=err,temperature=1.,raw_norm=norms,displacement=move,
                         learning_rates=[g['lr'] for g in self.opt.param_groups],
                         adv_rms=float(np.sqrt(np.mean(adv**2))),entropy=float(np.mean(entropy)))


def main(entry):
    p=argparse.ArgumentParser()
    p.add_argument('command',choices=['train184','verify184'])
    p.add_argument('--run',required=True)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--variant',choices=['graph','pair','blind'],required=True)
    p.add_argument('--updates',type=int,default=1536)
    p.add_argument('--mode',type=int,default=7,choices=[7])
    args=p.parse_args(entry)
    if args.seed<0 or not 1<=args.updates<=2048:
        p.error('expected positive horizon and nonnegative seed')
    check=args.command=='verify184'
    if check:
        args.updates=2
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    folder=_directory(ROOT,args.run)
    if folder.exists():
        raise FileExistsError(folder)
    dll=engine()
    folder.mkdir()
    tag=uniform_seed(184,args.seed,0,2)
    trial=Trial(tag,args.variant)
    meta=provenance(dll)
    scenes=[uniform_seed(184,args.seed,k,0) for k in range((args.updates+3)//4)]
    if len(set(scenes))!=len(scenes) or set(scenes)&set([184811,184812,184813,184921,184922,184923]):
        raise ValueError('external seed collision')
    meta.update(init='random',parameters=sum(z.numel() for z in trial.net.parameters()),
                config=vars(args),initial_seed=tag,scenes=scenes)
    _publish(folder/'run.json',meta)
    trial.checkpoint(folder)
    current=previous=None
    factory=partial(World,mode=args.mode)
    t0=monotonic()
    try:
        for k in range(1,args.updates+1):
            row,current,previous=iterate(trial,dll,folder,args,current,previous,
                                         world=factory,experiment=184)
            row.update(elapsed=monotonic()-t0,deployments=12*k,mode=args.mode)
            json_data(folder/'updates.jsonl',row,True)
            json_data(folder/'latest.json',row)
            print(k,row['mean_s'],row['pending_peak'],row['mean_k'],row['replay'],
                  int(row['elapsed']),flush=True)
            if check:
                from agents.policy184 import load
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
    _publish(folder/'complete.json',dict(steps=trial.k,deployments=trial.k*12,
                                         elapsed=monotonic()-t0,ended=clock()))

