"""Post hoc exposure of the policy to stage-specific decisions and branch contrasts."""
import argparse
import json
import numpy as np
import torch
from agents.actor177 import Actor177, tensor
from agents.legal177 import Legal
from training.joint177 import read
from research.REBUILD177.diagnose import ROOT, parse


def describe(rows, folder):
    counts = np.zeros((22,10))
    total = 0
    by_fork = []
    for row in rows:
        with np.load(folder/row['trace']) as d:
            x = d['path_x']
            n = len(x)
            solo = x[:,0].sum(-1)==1
            a, b = np.indices((n,4))
            j = d['path_order'][a,d['path_forks']]
            flip = x[a,b+1,:,j]!=x[a,b+5,:,j]
            busy = d['y_od'].sum(2)*d['s_stages'][:,:,3:4]/d['s_nodes'][:,None,:,0]/7200
            hit = (busy>1).any(2)
            cp = d['y_boundary_dwell'][:,:704].reshape(-1,22,32).sum(2)
            wr = d['y_boundary_dwell'][:,704:2992].reshape(-1,22,104).sum(2)
            counts += np.stack([x[:,0].sum(-1),solo,hit,solo&hit,cp,wr,
                               flip.sum(1),flip.any(1),hit&flip.any(1),
                               hit&solo&flip.any(1)],-1).sum(0)
            total+=n
            by_fork.extend(np.abs(x[:,1:5].astype(int)-x[:,5:]).sum((2,3)).ravel().tolist())
    return dict(n=total,fields=['copies','solo','self_work_over','solo_over','cpu','wire',
                'direct_flips','at_least_one_flip','over_and_flip','solo_over_and_flip'],
                counts=counts.tolist(),median_changed_bits=float(np.median(by_fork)))


@torch.no_grad()
def propensity(source, folder, steps):
    # Same recorded histories, random orders and observed prefixes for all models.
    policies=[]
    for step in steps:
        net=Actor177()
        net.load_state_dict(read(folder/(f'step_{step:04d}.pt' if step else 'init.pt'))['actor'])
        policies.append(net.eval())
    pairs=[json.loads(t) for t in (source/'pairs.jsonl').read_text('utf8').splitlines()]
    avg=np.zeros((len(steps)+1,22))
    forced=np.zeros(22)
    extra=np.zeros_like(avg)
    exposure=np.zeros(22)
    for r in pairs:
        with np.load(source/r['file']) as d:
            s={k:d[k] for k in d.files if k in ('history','valid','nodes','stages','links','routes',
               'carry','previous','residual','alpha','beta','t')}
            order=d['order']
            raw=d['x'][0]
        space=Legal(s['stages'],s['nodes'])
        cache=[net.prepare(s,order) for net in policies]
        layout=np.zeros_like(raw)
        for k,j in enumerate(order):
            picked=layout.any(1)
            feasible=space.mask(order,k,picked[None])[0]
            o=tensor(space.options(j).astype(np.float32))
            options=o[feasible].numpy()
            base=options.mean(0)
            chance=[base]
            for net,c in zip(policies,cache):
                logits=net.scores(c,k,int(j),tensor(layout[None]),o)[0,feasible]
                chance.append(logits.softmax(0).numpy()@options)
            marginal=np.array(chance)
            avg+=marginal
            forced+=base==1.
            free=picked&(base>0)&(base<1)
            extra[:,free]+=marginal[:,free]
            exposure+=free
            layout[:,j]=raw[:,j]
    return dict(steps=['uniform']+steps,n=len(pairs),sum_conditional_per_path=(avg/len(pairs)).tolist(),
                forced_per_path=(forced/len(pairs)).tolist(),opportunities=exposure.tolist(),
                extra_p=(extra/exposure.clip(1)).tolist())


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--run',required=True)
    p.add_argument('--prefix',required=True)
    p.add_argument('--steps',nargs='+',type=int,required=True)
    a=p.parse_args()
    torch.set_num_threads(2)
    folder=ROOT/a.run
    source=ROOT/a.prefix
    if any(d.resolve().parent!=ROOT.resolve() for d in (folder,source)):
        p.error('invalid data directory')
    rows=parse(folder,None)
    if len(rows)<max(a.steps):
        raise ValueError('missing update')
    data=describe(rows[:max(a.steps)],folder)
    data['conditional']=propensity(source,folder,a.steps)
    (folder/f'exposure_{max(a.steps):04d}.json').write_text(json.dumps(data,indent=2),'utf8')
    c=np.array(data['counts'])
    print('total',data['n'],c.sum(0).round(3),data['median_changed_bits'])
    for i in [2,3,6,7,12,13,18]:
        print(i,c[i].round(2),'conditional',np.array(data['conditional']['sum_conditional_per_path'])[:,i].round(4),
              'extra',np.array(data['conditional']['extra_p'])[:,i].round(4))
