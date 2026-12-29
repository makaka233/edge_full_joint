"""Paired open-loop sensitivity of predicted workload, never an Actor label."""
import argparse
import json
from time import monotonic
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch

from simulation.catalog185 import table185
from simulation.build185 import engine, ROOT, sha
from training.flow185 import World
from training.run178 import uniform_seed
from training.eval180 import _publish, _directory
from agents.policy185 import Actor

SETTINGS={'main':{}, 'four':{'candidates':4},'async':{},'group':{},'long':{'candidates':8},
          'p25':{'quantile':'p25'},'p75':{'quantile':'p75'},
          'scalar':{'eligibility':0.},'fallback':{'eligibility':.5}}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--run',required=True)
    p.add_argument('--count',type=int,default=8)
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--modes',nargs='+',choices=SETTINGS,default=list(SETTINGS))
    a=p.parse_args()
    assert 1<=a.count<=32 and len(a.modes)==len(set(a.modes))
    dll=engine()
    path=_directory(ROOT,a.run)
    path.mkdir()
    torch.set_num_threads(1)
    torch.manual_seed(185062)
    actor=Actor('graph','uniform')
    origin=monotonic()
    results=[]
    with (path/'rows.jsonl').open('x',encoding='utf8') as file,ThreadPoolExecutor(a.workers) as pool:
        for seed in range(185101,185101+a.count):
            signature=None
            layouts=None
            for mode in a.modes:
                with World(dll,seed,1,mode={'async':8,'group':9}.get(mode,7),table=table185(**SETTINGS[mode])) as w:
                    s=w.observe()
                    if layouts is None:
                        layouts=[actor.draw(s,uniform_seed(185,seed,j,0))['x'] for j in range(4)]
                    branches=[w.fork() for x in layouts]
                    try:
                        rows=list(pool.map(lambda v:v[0].step(v[1]),zip(branches,layouts)))
                        for j,(b,y,x) in enumerate(zip(branches,rows,layouts)):
                            fp=(seed,w.network_digest,w.ids_digest,int(b.fingerprint()[0]),int(y['arrived']))
                            if signature is None:
                                signature=fp
                            if fp[:3]!=signature[:3] or fp[4]!=signature[4] or y['completed']!=y['arrived'] or y['pending']:
                                raise ArithmeticError('mismatched demand or unfinished case')
                            n=y['arrived']
                            z=y['dwell']
                            totals=[sum(z[:704]),sum(z[704:2992]),sum(z[2992:])]
                            service=y['served'].sum(0)/7200
                            q=y['queue'].sum(0)
                            r=dict(seed=seed,mode=mode,lane=j,fingerprint=fp[3],network=fp[1],
                                   x=np.packbits(x).tobytes().hex(),n=n,ms=1000*y['cost']/n,
                                   parts_ms=(1000*np.asarray(totals)/n).tolist(),
                                   sharing_ms=[1000*q[:32].sum()/n,1000*q[32:].sum()/n],
                                   copies=int(x.sum()),peak=y['boundary_pending'],
                                   duty=[service[:32].max(),service[32:].max()])
                            results.append(r)
                            file.write(json.dumps(r,allow_nan=False)+'\n')
                        file.flush()
                        print(seed,mode,[(round(r['ms'],1),r['peak']) for r in results[-4:]],flush=True)
                    finally:
                        for b in branches:
                            b.close()
    stats={}
    for mode in a.modes:
        rows=[r for r in results if r['mode']==mode]
        m=np.array([r['ms'] for r in rows])
        n=[r['n'] for r in rows]
        stats[mode]=dict(ms=np.average(m,weights=n),median_ms=np.median(m),
                         median_spread_ms=np.median(np.ptp(m.reshape(-1,4),axis=1)),
                         parts_ms=np.average([r['parts_ms'] for r in rows],weights=n,axis=0).tolist(),
                         peak=max(r['peak'] for r in rows),over_10k=sum(r['peak']>10000 for r in rows),
                         scored=sum(n),median_peak_duty=np.median([r['duty'] for r in rows],axis=0).tolist())
    _publish(path/'summary.json',dict(config=vars(a),dll=dll.name,sha=sha(dll),parameters=SETTINGS,
                                      seconds=monotonic()-origin,stats=stats))
    print(stats,flush=True)


if __name__=='__main__':
    main()
