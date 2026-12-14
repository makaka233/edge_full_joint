"""Read archived weights and initial actions. No optimizer or physical rollout."""
import copy
from hashlib import sha256
import json
from pathlib import Path
import subprocess

import numpy as np
import torch

from agents.deployment.d06 import Actor
from comparison.d06 import fingerprint
from simulation.topology import PlacementState


torch.set_num_threads(1)
root=Path('runs/results/D08_IMPL01')
src=root/'run05'
out=root/'diagnostic01'
read=lambda p:json.loads(p.read_text(encoding='utf8'))
manifest=read(src/'manifest.json')
updates=read(src/'updates.json')['updates']
source=Path('agents/deployment/d06.py')
assert sha256(source.read_bytes()).hexdigest()==manifest['code'][str(source).replace('\\','/')]


def model(variant,init,epoch,role):
    p=src/f'{variant}-{init}-round{epoch}.pt'
    meta=read(p.with_suffix('.json'))
    assert sha256(p.read_bytes()).hexdigest()==meta['sha256']
    row=torch.load(p,map_location='cpu',weights_only=True)
    assert row['sha']==manifest['sha']
    actor=Actor(pressure=variant=='pressure')
    actor.load_state_dict(row['weights'][role])
    assert fingerprint(actor)==meta['actors'][role]
    return actor


empty=PlacementState(torch.zeros(0,32,10),torch.zeros(28,32),torch.zeros(28,32),
                     torch.zeros(28,32),torch.zeros(104),torch.tensor([0.,1.]))
weights=[]
for init in (13,14):
    previous=[None,None]
    for epoch in range(9):
        for role in (0,1):
            a=model('pressure',init,epoch,role)
            w=a.blocks[2].pressure_weight.detach().clone()
            delta=torch.zeros_like(w) if previous[role] is None else w-previous[role]
            update=None if epoch==0 else next(r for r in updates if r['variant']=='pressure'
                                and r['init']==init and r['round']==epoch)['roles'][role]
            weights.append(dict(init=init,epoch=epoch,role=role,l2=float(w.norm()),
                max_abs=float(w.abs().max()),nonzero=int((w!=0).sum()),
                change_l2=float(delta.norm()),states=0 if update is None else update['states'],
                update=None if update is None or not update['states'] else update['blocks']['location']))
            if epoch==0: assert not w.any()
            if update is not None and not update['states']: assert not delta.any()
            previous[role]=w

replay=[]
with torch.no_grad():
    for variant in ('base','pressure'):
        for init in (13,14):
            for epoch in range(8):
                a=model(variant,init,epoch,0)
                for seed in (126601+2*epoch,126602+2*epoch):
                    tag=f'train-{variant}-{init}-{seed}'
                    row=read(src/(tag+'.json'))['period_data'][0]
                    with np.load(src/(tag+'.npz')) as z:
                        actual=z[tag+'-p1-x']
                        saved=z[tag+'-p1-z']
                    moves,base,other=a.propose(empty,row['keys'])
                    np.testing.assert_array_equal(actual,moves.numpy())
                    error=float(abs(torch.stack((base,other)).numpy()-saved).max())
                    assert error<2e-6
                    replay.append(dict(tag=tag,epoch=epoch,max_latent_error=error))

comparison=[]
with torch.no_grad():
    for init in (13,14):
        base=model('base',init,8,0)
        pressure=model('pressure',init,8,0)
        ablated=copy.deepcopy(pressure)
        ablated.blocks[2].pressure_weight.zero_()
        actors=[base,pressure,ablated]
        mu=[a(empty) for a in actors]
        shapes=pressure.features(empty)[3]
        injected=shapes[...,9,None]*pressure.blocks[2].pressure_weight
        masks=[a.decode(m.sum(0)) for a,m in zip(actors,mu)]
        n=4096
        generator=torch.Generator().manual_seed(82027+init)
        noise=.5*torch.randn(n,28,32,dtype=torch.float64,generator=generator)*base.decode.fit
        samples=[torch.cat([a.decode(m.sum(0)+e) for e in noise.split(128)]) for a,m in zip(actors,mu)]
        comparisons=[]
        for left,right,label in [(0,1,'base_vs_pressure'),(1,2,'pressure_vs_same_weights_without_new_column')]:
            d=mu[left].sum(0)-mu[right].sum(0)
            flips=(samples[left]!=samples[right]).sum((1,2))
            comparisons.append(dict(label=label,mean_score_l2=float(d.norm()),
                mean_score_max_abs=float(d.abs().max()),
                deterministic_flips=int((masks[left]!=masks[right]).sum()),
                random_same=int((flips==0).sum()),random_mean_flips=float(flips.double().mean()),
                max_marginal_gap=float((samples[left].double().mean(0)-samples[right].double().mean(0)).abs().max())))
        comparison.append(dict(init=init,n=n,seed=82027+init,replicas=[int(x.sum()) for x in masks],
            extra_feature_min=float(shapes[...,9].min()),extra_feature_max=float(shapes[...,9].max()),
            injected_l2=float(injected.norm()),injected_max_abs=float(injected.abs().max()),comparisons=comparisons))

paired_training=[]
for init in (13,14):
    for seed in range(126601,126617):
        tags=[f'train-{v}-{init}-{seed}' for v in ('base','pressure')]
        a,b=[read(src/(t+'.json')) for t in tags]
        different=[]
        with np.load(src/(tags[0]+'.npz')) as u,np.load(src/(tags[1]+'.npz')) as v:
            for p,(left,right) in enumerate(zip(a['period_data'],b['period_data'])):
                x=u[f'{tags[0]}-p{p+1}-x']
                y=v[f'{tags[1]}-p{p+1}-x']
                diff=(x!=y).sum((1,2)).tolist()
                if any(diff):different.append((p+1,diff))
        paired_training.append(dict(init=init,seed=seed,
            same_stats=all(a[k]==b[k] for k in ['stop_s','arrivals','completed','dispatch_hash']),
            periods=[len(a['period_data']),len(b['period_data'])],different=different))

report=dict(sha=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
    run_sha=manifest['sha'],source_sha256=sha256(source.read_bytes()).hexdigest(),
    torch=str(torch.__version__),numpy=np.__version__,weights=weights,replay=replay,comparison=comparison,
    paired_training=paired_training,
    scope='Frozen checkpoint and initial-state checks only. No new physical results. Setting the new column to zero is a post-training diagnostic, not a trained control.')
(out/'observation.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
print('replayed',len(replay),'first decisions')
print(comparison)
for init in (13,14):
    print('weights',init,[(x['epoch'],x['role'],round(x['l2'],7),x['states']) for x in weights if x['init']==init])
