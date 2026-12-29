"""Re-evaluate the 48 common H6 systems, including the prespecified 27-system subset."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import time
from types import SimpleNamespace
import numpy as np
import torch

from simulation.catalog192 import draw, provision, key
from simulation.world192 import STEP, OUT
from training.ensemble192 import run, frozen
from training.retain192 import trial, LEVELS
from training.run192 import start, write


PREVIOUS=OUT/'retain_0896'
UPDATES=(896,1536)


def measure(rows,indices):
    count=sum(y[0]['requests'] for y in rows)
    values=np.array([[z['total'] for z in ys] for ys in rows])
    total=values.sum(0)
    clocks=np.array([[z['elapsed_physical'] for z in ys] for ys in rows])
    peaks=np.array([[z['backlog'] for z in ys] for ys in rows])
    draws=np.random.default_rng(19290571).integers(0,len(rows),(4000,len(rows)))
    subset=values[draws].sum(1)
    return dict(systems=indices,requests=count,updates=[512,896,1536],means=total/count,
                medians=np.median([[z['delay'] for z in ys] for ys in rows],axis=0),
                wins=(values[:,:2]>values[:,2:]).sum(0),gains=1-total[2]/total[:2],
                ci=np.quantile(1-subset[:,2:]/subset[:,:2],[.025,.975],axis=0),
                severe=(peaks>10000).sum(0),above20=(peaks>20).sum(0),long=(clocks>87300).sum(0))


def prior(indices):
    data={i:json.loads((PREVIOUS/f'{i}.json').read_bytes()) for i in indices}
    cohort=[i for i in indices if all(data[i][k]['backlog']<=20 and data[i][k]['elapsed_physical']<=87300
                                      for k in [0,3])]
    if len(cohort)!=27:raise ArithmeticError('original strict set')
    return data,cohort


def one(i,models,path,previous):
    s=provision(draw('audit',i))
    args=SimpleNamespace(seed=key('audit',i,'eval'),steps=12)
    external=s.exogenous(STEP*args.steps)
    rows=[]
    for a,b in LEVELS:
        ep=run(s,external,models[a][0],*models[b][1:],None,0,args)
        r,z=ep.row,ep.tape
        if not rows:
            with np.load(PREVIOUS/f'{i}_1_1.npz',allow_pickle=False) as old:
                if set(old.files)!=set(z):raise ArithmeticError('fields')
                for k,x in z.items():
                    y=old[k]
                    if x.dtype!=y.dtype or x.shape!=y.shape or x.tobytes()!=y.tobytes():
                        raise ArithmeticError((i,k))
            shared=z['history']
        np.testing.assert_array_equal(z['history'],shared)
        u=z['exposure']
        if (r['requests'],r['hash'])!=(previous['requests'],previous['hash']) or z['frames'][-1,23]!=0:
            raise ArithmeticError('external or settlement')
        costs=np.stack([u[:,:s.n].sum(1),u[:,s.n:-33].sum(1),u[:,-33:-1].sum(1),u[:,-1]],1)
        np.testing.assert_allclose(costs.sum(0)/r['requests'],[*r['cpu_wire_radio'],r['startup']],rtol=2.e-8,atol=1.e-8)
        r.update(actor=UPDATES[a],sensors=UPDATES[b],costs=[costs[0],costs[1:].sum(0)])
        if not rows:
            copy=json.loads(json.dumps(r,default=lambda x:x.tolist()))
            if copy.keys()!=previous.keys() or any(copy[k]!=previous[k] for k in copy if k not in ('wall_s','engine_s','actor_s')):
                raise ArithmeticError('physical record')
        np.savez_compressed(path/f'{i}_{a}_{b}.npz',**z)
        rows.append(r)
    write(path/f'{i}.json',rows)
    print(i,flush=True)
    return rows


def main(argv):
    p=argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument('--run',required=True)
    p.add_argument('--workers',type=int,choices=[1,2],required=True)
    args=p.parse_args(argv)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    source=OUT/'h6_joint'
    if json.loads((source/'summary.json').read_bytes())['updates']!=1536:raise ValueError('unfinished')
    records=[frozen('h6_joint',u) for u in UPDATES]
    models=[r[0] for r in records]
    indices=list(range(19290000,19290048))
    data,cohort=prior(indices)
    info=json.loads((PREVIOUS/'design.json').read_bytes())
    if info['systems']!=indices or info['checkpoints'][-1]!=records[0][1]:raise ValueError('anchor')
    dest=start(args)
    src,now=[json.loads((x/'run.json').read_bytes()) for x in (source,dest)]
    if now['dll']!=src['dll'] or any(now['hashes'].get(k)!=v for k,v in src['hashes'].items()):
        raise ValueError('source change')
    write(dest/'design.json',dict(systems=indices,cohort=cohort,levels=LEVELS,updates=UPDATES,
          protocol=sha256(Path('research/REBUILD192/PERSIST.md').read_bytes()).hexdigest(),
          checkpoints=[r[1] for r in records]))
    t=time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        new=dict(zip(indices,pool.map(lambda i:one(i,models,dest,data[i][-1]),indices),strict=True))
    report=trial(list(new.values()))
    for name,ix in [('fixed27',cohort),('all48',indices)]:
        report[name]=measure([[data[i][0],data[i][-1],new[i][-1]] for i in ix],ix)
    write(dest/'summary.json',dict(seconds=time.perf_counter()-t,**report))
    print('complete',report['better'],report['actor'],report['means_s'],flush=True)
