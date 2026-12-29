"""Cross two frozen H6 policies with both sets of frozen learned physics."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import torch

from simulation.catalog192 import draw, provision, key
from simulation.world192 import STEP, OUT
from training.ensemble192 import run, frozen
from training.run192 import start, write

UPDATES=(512,896)
LEVELS=tuple(product((0,1),repeat=2))


def one(index,models,out):
    s=provision(draw('audit',index))
    opts=SimpleNamespace(seed=key('audit',index,'eval'),steps=12)
    tape=s.exogenous(opts.steps*STEP)
    rows=[]
    history=None
    for a,b in LEVELS:
        e=run(s,tape,models[a][0],*models[b][1:],None,0,opts)
        z=e.tape
        row=e.row
        if history is None:
            history=z['history']
        np.testing.assert_array_equal(history,z['history'])
        np.testing.assert_array_equal(z['x'],z['x'].astype(bool))
        np.testing.assert_array_equal(z['frames'][:,0],history.sum((1,2)))
        if z['frames'][-1,23]!=0 or z['frames'][:,1].sum()!=row['requests']:
            raise ArithmeticError('drain')
        n=s.n
        u=z['exposure']
        costs=np.stack([u[:,:n].sum(1),u[:,n:-33].sum(1),u[:,-33:-1].sum(1),u[:,-1]],1)
        np.testing.assert_allclose(costs.sum(0)/row['requests'],[*row['cpu_wire_radio'],row['startup']],
                                   rtol=2.e-8,atol=1.e-8)
        row.update(actor=UPDATES[a],sensors=UPDATES[b],costs=[costs[0],costs[1:].sum(0)])
        np.savez_compressed(out/f'{index}_{a}_{b}.npz',**z)
        rows.append(row)
    if len({(r['requests'],r['hash']) for r in rows})!=1:
        raise ArithmeticError('different tapes')
    write(out/f'{index}.json',rows)
    print(index,flush=True)
    return rows


def trial(rows):
    def array(k):
        return np.array([[r[k] for r in v] for v in rows])
    n=array('requests')[:,0]
    area=array('total')
    costs=array('costs')
    np.testing.assert_allclose(area,costs.sum((2,3)),rtol=1.e-8)
    hot=array('backlog')>10000
    long=array('elapsed_physical')>87300
    stable=~(hot|long)
    d=area/n[:,None]
    np.testing.assert_allclose(array('delay'),d)
    def compare(i,j,s):
        chosen=np.flatnonzero(s)
        if not len(chosen):
            return dict(systems=0,positive=False,material=False)
        w=n[chosen]
        x,y=area[chosen,i],area[chosen,j]
        med=np.median(d[chosen][:,[i,j]],axis=0)
        rate=1-y.sum()/x.sum()
        mrate=1-med[1]/med[0]
        pair=1-y/x
        ix=np.random.default_rng(19290571).integers(0,len(w),(4000,len(w)))
        gain=1-y[ix].sum(1)/x[ix].sum(1)
        ci=np.quantile(gain,[.025,.975])
        worse=hot[chosen,j]&~hot[chosen,i]
        later=long[chosen,j]&~long[chosen,i]
        ok=bool((x>y).sum()*2>len(w) and rate>0 and not (worse|later).any())
        change=costs[chosen,i]-costs[chosen,j]
        effect=change.sum(0)/w.sum()
        np.testing.assert_allclose(effect.sum(),(x.sum()-y.sum())/w.sum(),rtol=1.e-7,atol=1.e-9)
        loo=None
        if len(w)>1:
            v=1-(y.sum()-y)/(x.sum()-x)
            loo=[v.min(),v.max()]
        return dict(systems=len(w),requests=w.sum(),means=[x.sum()/w.sum(),y.sum()/w.sum()],
            medians=med,hot=hot[chosen][:,[i,j]].sum(0),long=long[chosen][:,[i,j]].sum(0),
            new_hot=worse.sum(),new_long=later.sum(),wins=(pair>0).sum(),gain=rate,median_gain=mrate,
            ci=ci,omitting_one=loo,positive=ok,material=bool(ok and rate>=.10 and mrate>=.10),
            contributions_s=effect)
    full=np.ones(len(n),bool)
    contrasts={'all':(0,3),'actor_old':(0,2),'actor_new':(1,3),'physics_old':(0,1),
               'physics_new':(2,3)}
    info={}
    for name,(i,j) in contrasts.items():
        data={}
        for label,mask in [('all',full),('both',stable[:,i]&stable[:,j]),
                        ('strict',stable[:,i]&stable[:,j]&(array('backlog')[:,[i,j]].max(1)<=20))]:
            halves=[compare(i,j,mask&v) for v in (np.arange(len(n))<len(n)//2,np.arange(len(n))>=len(n)//2)]
            total=compare(i,j,mask)
            enough=all(z['systems']>=12 for z in halves)
            valid=enough and total['ci'][0]>0
            data[label]=dict(total=total,halves=halves,
                positive=bool(valid and all(z['positive'] for z in halves)),
                material=bool(valid and all(z['material'] for z in halves)))
        info[name]=data
    first=info['all']
    a,b,c,d=area.sum(0)/n.sum()
    delta_actor=.5*((a-c)+(b-d))
    delta_physics=.5*((a-b)+(c-d))
    np.testing.assert_allclose(delta_actor+delta_physics,a-d,atol=1e-9)
    return dict(better=first['all']['material'] and first['both']['material'],
        actor=all(info[name]['all']['positive'] for name in ('actor_old','actor_new')),
        means_s=[a,b,c,d],actor_saving=delta_actor,physics_saving=delta_physics,
        change_in_actor_saving=(b-d)-(a-c),comparison=info)


def main(argv):
    parser=argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('--run',required=True)
    parser.add_argument('--workers',type=int,choices=(1,2),required=True)
    args=parser.parse_args(argv)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    records=[frozen('h6_joint',u) for u in UPDATES]
    models=[r[0] for r in records]
    out=start(args)
    src=json.loads((OUT/'h6_joint'/'run.json').read_bytes())
    now=json.loads((out/'run.json').read_bytes())
    if now['dll']!=src['dll'] or any(now['hashes'].get(k)!=v for k,v in src['hashes'].items()):
        raise ValueError('source mismatch')
    ix=list(range(19290000,19290048))
    write(out/'design.json',dict(systems=ix,updates=UPDATES,levels=LEVELS,
        protocol=sha256(Path('research/REBUILD192/RETAIN.md').read_bytes()).hexdigest(),
        costs=['cpu','wire','radio','startup'],checkpoints=[r[1] for r in records]))
    t=time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        data=[pool.submit(one,i,models,out) for i in ix]
        report=trial([j.result() for j in data])
    write(out/'summary.json',dict(seconds=time.perf_counter()-t,**report))
    print('complete',report['better'],report['actor'],flush=True)
