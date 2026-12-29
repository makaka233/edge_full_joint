"""Paired asynchronous deployment costs on real forked simulator states."""
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from time import monotonic
import argparse
import json

import numpy as np
import torch
from agents.policy185 import Actor
from simulation.catalog185 import table185
from training.flow185 import World, engine
from training.run178 import uniform_seed
from training.run186 import ROOT, provenance
from training.eval180 import _directory, _publish


def assess(b, x):
    with b:
        start=b.metrics()
        y=b.step(x)
        n=y['arrived']-start['arrived']
        den=n+start['pending']
        z=y['dwell']
        assert den>0 and y['done'] and y['pending']==0
        parts=[float(v.sum()*1000/den) for v in (z[:704],z[704:2992],z[2992:])]
        return dict(initial=start['pending'],arrived=n,fp=int(b.fingerprint()[0]),peak=y['boundary_pending'],
                    ms=1000*y['cost']/den,parts=parts,cohort=den)


def summarize(raw, cutoff):
    pairs=both=opposite=0
    details=[]
    for scene in raw:
        for i,j in combinations(range(4),2):
            seq=[]
            for t,rows in scene['outcomes'].items():
                a,b=rows[i],rows[j]
                if cutoff is None or max(a['initial'],b['initial'],a['peak'],b['peak'])<=cutoff:
                    seq.append((int(t),a['ms']-b['ms']))
            if len(seq)>=2:
                pairs+=1
                diffs=[q[1] for q in seq]
                both+=int(max(map(abs,diffs))>=2.)
                rev=max(diffs)>=2. and min(diffs)<=-2.
                opposite+=int(rev)
                details.append(dict(seed=scene['seed'],slots=[i,j],diff_ms=seq,reversal=rev))
    return dict(pairs=pairs,any_two_ms=both,reversals=opposite,details=details)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--run',default='rank')
    p.add_argument('--workers',type=int,default=1)
    args=p.parse_args()
    dest=_directory(ROOT,args.run)
    dest.mkdir()
    torch.set_num_threads(1)
    torch.manual_seed(186140)
    actor=Actor('graph','uniform')
    dll=engine()
    raw=[]
    started=monotonic()
    with ThreadPoolExecutor(args.workers) as pool:
        for seed in range(186101,186109):
            with World(dll,seed,12,mode=8,table=table185()) as world:
                layouts=[actor.draw(world.observe(),uniform_seed(186,seed,i,0))['x'] for i in range(4)]
                assert len({x.tobytes() for x in layouts})==4
                data=dict(seed=seed,network=world.network_digest,ids=world.ids_digest,
                          xs=[np.packbits(x).tobytes().hex() for x in layouts],outcomes={})
                for t in range(12):
                    s=world.observe()
                    carry=actor.draw(s,uniform_seed(186,seed,t,1))['x']
                    if t in (0,3,6,9,11):
                        results=list(pool.map(assess,[world.fork(t+1) for _ in layouts],layouts))
                        assert len({(r['fp'],r['initial'],r['arrived']) for r in results})==1
                        assert np.ptp([r['parts'][2] for r in results])<1.e-4
                        data['outcomes'][str(t)]=results
                    world.step(carry)
                    if t in (0,3,6,9,11):
                        assert int(world.fingerprint()[0])==results[0]['fp']
                _publish(dest/f'{seed}.json',data)
                raw.append(data)
                print(seed,round(monotonic()-started),flush=True)
    summary={str(c):summarize(raw,c) for c in (None,10000,300)}
    _publish(dest/'summary.json',dict(meta=provenance(dll),seconds=monotonic()-started,stats=summary))
    for k,v in summary.items():
        print(k,v['pairs'],v['reversals'],flush=True)


if __name__=='__main__':
    main()
