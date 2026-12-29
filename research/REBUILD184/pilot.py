"""Check dynamic inventory, continuity, reaction to hardware and full settlement."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from agents.policy184 import Actor
from simulation.build184 import ROOT, engine, sha
from simulation.catalog184 import table184
from training.eval180 import _directory, _publish
from training.flow184 import World
from training.run178 import uniform_seed


def equal(y,z):
    for key in y:
        np.testing.assert_array_equal(y[key],z[key],err_msg=key)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--run', required=True)
    p.add_argument('--count', type=int,default=8)
    p.add_argument('--repeat', action='store_true')
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--fraction',type=float,default=1.)
    args=p.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(184061)
    dll=engine()
    net=Actor('graph','uniform')
    path=_directory(ROOT,args.run)
    path.mkdir()
    table=table184(fraction=args.fraction)
    start=monotonic()
    rows=[]
    with (path/'rows.jsonl').open('x',encoding='utf8') as out, ThreadPoolExecutor(args.workers) as pool:
        for seed in range(184101,184101+args.count):
            with World(dll,seed,3,table=table) as w:
                s=w.observe()
                x=[net.draw(s,uniform_seed(184,seed,k,0))['x'] for k in range(4)]
                b=[w.fork(periods=1) for _ in x]
                try:
                    futures=[pool.submit(f.step,a) for f,a in zip(b,x)]
                    results=[f.result() for f in futures]
                    assert len({(int(f.fingerprint()[0]),y['arrived']) for f,y in zip(b,results)})==1
                    for j,(y,f) in enumerate(zip(results,b)):
                        assert y['arrived']==y['completed']==f.latencies()['count']
                        d=y['dwell']
                        q=y['queue'].sum(0)
                        u=y['served'].sum(0)
                        r=dict(seed=seed,lane=j,mean_s=y['cost']/y['arrived'],arrival=y['arrived'],
                               frame=[w.network_digest,w.factor_digest],fp=int(f.fingerprint()[0]),
                               peak=y['boundary_pending'],tail_s=y['tail'],copies=int(x[j].sum()),
                               parts_ms=(1000*np.array([d[:704].sum(),d[704:2992].sum(),d[2992:].sum()])/y['arrived']).tolist(),
                               duty=[u[:32].max()/7200,u[32:].max()/7200],
                               wait_ms=(1000*np.array([q[:32].sum(),q[32:].sum()])/y['arrived']).tolist(),
                               x=np.packbits(x[j]).tobytes().hex())
                        out.write(json.dumps(r,allow_nan=False)+'\n')
                        rows.append(r)
                finally:
                    for f in b:
                        f.close()
                out.flush()
                print(seed,[(round(r['mean_s'],3),r['peak']) for r in rows[-4:]],flush=True)
                if seed==184101 and args.repeat:
                    ordinary=w.step(x[0])
                    for key in ['boundary_pending','od','served','boundary_dwell','queue','windows']:
                        np.testing.assert_array_equal(ordinary[key],results[0][key])
                    with w.fork() as continuous:
                        for a in x[1:3]:
                            equal(w.observe(),continuous.observe())
                            y,z=w.step(a),continuous.step(a)
                            equal(y,z)
                        assert w.latencies()==continuous.latencies()
                        _publish(path/'repeat.json',dict(initial_pending=ordinary['pending'],**w.metrics()))
    summary=dict(config=vars(args),dll=dll.name,sha=sha(dll),clock_s=monotonic()-start,
                 requests=sum(r['arrival'] for r in rows),
                 means=np.quantile([r['mean_s'] for r in rows],[.1,.5,.9]).tolist(),
                 peak=max(r['peak'] for r in rows),over_10k=sum(r['peak']>10000 for r in rows),
                 quiet=sum(r['peak']<=500 for r in rows),table=table.tolist())
    _publish(path/'summary.json',summary)
    print({k:v for k,v in summary.items() if k!='table'},flush=True)


if __name__=='__main__':
    main()
