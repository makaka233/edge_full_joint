"""Finite-horizon on-policy training of Agent-D with physical dispatch supervision."""
import argparse
from functools import partial
import json
import math
import os
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from agents.policy182 import Actor
from training.assess178 import _check_action
from training.eval180 import _digest, _directory, _publish
from training.flow182 import ROOT, World, engine
from training.run178 import clock, json_data, returns, uniform_seed
from training.run180 import iterate, temperature
from training.run181 import provenance as base_provenance


def provenance(dll):
    info=base_provenance(dll)
    for name in ('agents/policy182.py','training/flow182.py','training/run182.py',
                 'training/eval182.py','training/assess178.py','simulation/agentd_env.py'):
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
        groups=[dict(params=[net.base],rate=.16)]
        self.phys=None
        if net.active:
            groups.extend([dict(params=[net.marginal],rate=.055),
                           dict(params=[net.identity,*net.node.parameters(),*net.head.parameters()],rate=.0015)])
            self.phys=torch.optim.Adam(net.traffic.parameters(),lr=.004,foreach=False)
        self.opt=torch.optim.Adam(groups,betas=(.80,.97),foreach=False)
        policy={id(z) for group in groups for z in group['params']}
        physical={id(z) for z in net.traffic.parameters()} if net.active else set()
        assert not policy.intersection(physical) and policy|physical=={id(z) for z in net.parameters()}

    def checkpoint(self,directory):
        name=f'step_{self.k:04d}.pt'
        tmp=directory/(name+'.tmp')
        state=dict(net=self.net.state_dict(),optimizer=self.opt.state_dict(),variant=self.net.variant,
                   physics=None if self.phys is None else self.phys.state_dict(),step=self.k)
        torch.save(state,tmp)
        os.replace(tmp,directory/name)
        return name

    def learn(self,tracks,cohort):
        # G and cross-pair baseline use every physical coordinate. Reduce only
        # after the temporal sum. The old waiting age is identical within the batch.
        _,a=returns(tracks)
        adv=a.sum(-1)*(1.e8/cohort)
        n=len(tracks)
        self.opt.zero_grad(set_to_none=True)
        if self.phys:
            self.phys.zero_grad(set_to_none=True)
        err=0.
        aux=np.zeros(2)
        total_score=np.zeros_like(self.net.base.detach().numpy(),dtype=np.float64)
        for i,h in enumerate(tracks):
            for t,item in enumerate(h):
                s,prev,act=item['s'],item['prev'],item['action']
                _check_action(act)
                b=self.net.draw(s,item['seed'],prev,item['sign'],record=act)
                err=max(err,abs(b['logz']-act['logz']),float(np.abs(b['logp']-act['logp']).max()))
                if not s['valid'].any() and not s['history'].any():
                    b['dz'][[3,5,6,10,23]]=0.
                if not s['previous'].any():
                    b['dz'][20]=0.
                total_score+=b['dz']*adv[i,t]/n
                (self.net.score(s,prev,b)*float(adv[i,t]/n)).backward()
        if err>1.e-7 or not np.allclose(total_score,self.net.base.grad.numpy(),
                atol=1.e-5*max(1.,np.linalg.norm(total_score)),rtol=0):
            raise ArithmeticError('policy gradient or log replay mismatch')
        if self.phys:
            if any(z.grad is not None for z in self.net.traffic.parameters()):
                raise ArithmeticError('gradient leak into predictor')
            for h in tracks:
                for item in h:
                    losses=self.net.traffic.loss(item['s'],item['prev'],item['action']['x'],item['y'])
                    aux+=np.array([float(w.detach()) for w in losses])/(n*len(h))
                    (sum(losses)/(n*len(h))).backward()
        temp=float(self.net.temperature)
        # No update until all actor and assignment predictions are scored at
        # the collecting weights. These optimizers have disjoint parameters.
        scale=1/math.sqrt(1+self.k/256.)
        for group in self.opt.param_groups:
            group['lr']=group['rate']*temp*scale
        old=[z.detach().clone() for z in self.net.parameters()]
        norms=norm_step(self.opt,self.opt.param_groups,2.)
        phy_norm=None
        if self.phys:
            self.phys.param_groups[0]['lr']=.004*scale
            phy_norm=norm_step(self.phys,self.phys.param_groups,5.)[0]
        self.k+=1
        self.net.set_temperature(temperature(self.k))
        with torch.no_grad():
            move=float(torch.cat([(p-q).flatten() for p,q in zip(self.net.parameters(),old)]).norm())
            if not math.isfinite(move):
                raise ArithmeticError('non-finite update')
        return None,dict(replay=err,temperature=temp,raw_norm=norms,displacement=move,
                         learning_rates=[g['lr'] for g in self.opt.param_groups],
                         adv_rms=float(np.sqrt(np.mean(adv**2))),traffic_norm=phy_norm,
                         prefit_forecast=float(aux[0]) if self.phys else None,
                         prefit_dispatch=float(aux[1]) if self.phys else None)


def main(entry):
    p=argparse.ArgumentParser()
    p.add_argument('command',choices=['train182','verify182'])
    p.add_argument('--run',required=True)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--variant',choices=['graph','shared'],required=True)
    p.add_argument('--updates',type=int,default=1280)
    p.add_argument('--mode',type=int,default=7,choices=[7])
    args=p.parse_args(entry)
    if args.seed<0 or not 1<=args.updates<=1280:
        p.error('expected positive horizon and nonnegative seed')
    check=args.command=='verify182'
    if check:
        args.updates=2
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    folder=_directory(ROOT,args.run)
    if folder.exists():
        raise FileExistsError(folder)
    dll=engine()
    folder.mkdir()
    tag=uniform_seed(182,args.seed,0,2)
    trial=Trial(tag,args.variant)
    meta=provenance(dll)
    scenes=[uniform_seed(182,args.seed,k,0) for k in range((args.updates+3)//4)]
    if len(set(scenes))!=len(scenes) or set(scenes)&set([182811,182812,182813,182921,182922,182923]):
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
                                         world=factory,experiment=182)
            row.update(elapsed=monotonic()-t0,deployments=12*k,mode=args.mode)
            json_data(folder/'updates.jsonl',row,True)
            json_data(folder/'latest.json',row)
            print(k,row['mean_s'],row['pending_peak'],row['mean_k'],row['replay'],
                  int(row['elapsed']),flush=True)
            if check:
                from agents.policy182 import load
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
