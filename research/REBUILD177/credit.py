"""Replay a single logged REBUILD177 update and isolate its model term.
No new environment transitions. No weights used by training are changed.
"""
import argparse
import copy
import json
from pathlib import Path
import numpy as np
import torch
from agents.actor177 import tensor
from training.learn177 import Learner
from training.joint177 import read
from research.REBUILD177.diagnose import ROOT,parse


def load_trajectory(folder,row):
    with np.load(folder/row['trace']) as f:
        return {k:f[k] for k in f.files if k.startswith(('s_','path_')) or
                k in ('seed','m','co','adv')}


def state(d,i):
    return {k[2:]: a if k=='s_routes' else a[i] for k,a in d.items() if k.startswith('s_')}


def flattened(ts):
    return torch.cat([v.detach().reshape(-1) for v in ts])


def ratio(g,h):
    return float(g.norm()/h.norm().clamp_min(1e-30))


def one(folder,rows,step):
    row=rows[step-1]
    before=read(folder/('init.pt' if step==1 else f'step_{step-1:04d}.pt'))
    saved=read(folder/f'step_{step:04d}.pt')
    learn=Learner(0)
    learn.restore(before)
    d=load_trajectory(folder,row)
    co=tensor(d['co'])
    adv=tensor(d['adv'])
    count=len(adv)
    old=copy.deepcopy(learn.actor).requires_grad_(False)
    pars=tuple(learn.actor.parameters())
    g0, gb, gc, g = [torch.zeros_like(flattened(pars)) for _ in range(4)]
    # Distinct from the total model control, the branch term is the
    # antisymmetric contribution at the fork, with no common prefix gradient.
    for i in range(count):
        rec={k[5:]:v[i] for k,v in d.items() if k.startswith('path_')}
        p=learn.actor.path(state(d,i),d['seed'][i],record=rec)
        lp=p['lp']
        torch.testing.assert_close(lp.detach(),tensor(rec['lp']),atol=1e-5,rtol=0)
        actual=lp[0].sum()*adv[i]/count
        explicit=sum((lp[j,t]-lp[j+4,t])*co[i,j,t]
                     for j,t in enumerate(p['forks'],1))/count
        total=(lp*co[i]).sum()/count
        g0+=flattened(torch.autograd.grad(actual,pars,retain_graph=True))
        gb+=flattened(torch.autograd.grad(explicit,pars,retain_graph=True))
        total.backward()
    g=flattened([p.grad for p in pars])
    gc=g-g0
    move=[]
    for variant in ('full','without','unpaired'):
        opt=torch.optim.Adam(pars)
        opt.load_state_dict(copy.deepcopy(before['optimizer']))
        if variant!='full':
            alt=g0 if variant=='without' else g-gb
            for v,a in zip(pars,alt.split([p.numel() for p in pars])):
                v.grad=a.clone().reshape_as(v)
        torch.nn.utils.clip_grad_norm_(pars,10.)
        opt.step()
        with torch.no_grad():
            for cur,past in zip(pars,old.parameters()):
                cur.copy_(past+row['fraction']*(cur-past))
        move.append(copy.deepcopy(learn.actor).requires_grad_(False))
        learn.actor.load_state_dict(old.state_dict())
    full,off,no_pair=move
    for key,v in full.state_dict().items():
        torch.testing.assert_close(v,saved['actor'][key],atol=1.e-6,rtol=0)
    u,ref,r,t=[flattened(m.parameters()) for m in (full,old,off,no_pair)]
    result = dict(step=step,alpha=row['alpha'],grad_norm=float(g.norm()),
                  real_norm=float(g0.norm()),model_rel=ratio(gc,g0),
                  fork_rel=ratio(gb,g0),squared_ratio=ratio(g,g0)**2,
                  model_update_rel=ratio(u-r,u-ref),fork_update_rel=ratio(u-t,u-ref))
    if step<len(rows):
        # Fresh observations from the following batch. Shared random numbers.
        future=load_trajectory(folder,rows[step])
        alternatives=[]
        with torch.no_grad():
            for i in range(len(future['seed'])):
                s=state(future,i)
                seed=int(future['seed'][i])
                a=full.path(s,seed,pairs=0)
                b=off.path(s,seed,pairs=0,record=a,old=full)
                others=[m.path(s,seed,pairs=0)['x'][0] for m in (off,no_pair)]
                alternatives.append([float(b['kl'].sum()),
                                    *[int((a['x'][0]!=o).sum()) for o in others]])
        test=np.asarray(alternatives)
        result.update(conditional_kl=float(test[:,0].mean()),probes=len(test),
                      changed=int((test[:,1]>0).sum()),bits=int(test[:,1].sum()),
                      fork_changed=int((test[:,2]>0).sum()),fork_bits=int(test[:,2].sum()))
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--run',required=True)
    p.add_argument('--steps',nargs='+',type=int,required=True)
    a=p.parse_args()
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    folder=ROOT/a.run
    if folder.resolve().parent!=ROOT.resolve():
        p.error('invalid run')
    rows=parse(folder,None)
    for step in a.steps:
        result=one(folder,rows,step)
        print(json.dumps(result),flush=True)
        (folder/f'gradient_{step:04d}.json').write_text(json.dumps(result,allow_nan=False,indent=2),'utf8')


if __name__=='__main__':
    main()
