"""Paired, untrained distribution check. No deployment quality labels or learning."""
import argparse
from collections import defaultdict
import json
from time import monotonic

import numpy as np
import torch

from agents.policy183 import Actor
from training.flow183 import ROOT, World, engine
from training.eval180 import _digest, _publish, _directory
from training.run178 import uniform_seed


def check(seed, lane, actor, dll):
    with World(dll, seed, 3, mode=7) as w:
        totals = np.zeros(3)
        peak, copies, fps, xs = 0, [], [], []
        util = np.zeros(2)
        for j in range(3):
            s = w.observe()
            a = actor.draw(s, uniform_seed(183,seed,lane,j))
            x = a['x']
            y = w.step(x)
            xs.append(np.packbits(x).tobytes().hex())
            fps.append(int(w.fingerprint()[0]))
            copies.append(int(x.sum()))
            peak=max(peak, int(y['boundary_pending']))
            d=y['dwell']
            z=y['served'].sum(0)/7200.
            util=np.maximum(util, [z[:32].max(),z[32:].max()])
            totals += [d[:704].sum(),d[704:2992].sum(),d[2992:].sum()]
        m = w.metrics()
        assert m['done'] and not m['pending'] and m['completed']==m['arrived']
        np.testing.assert_allclose(totals.sum(), m['delay'], atol=1e-5, rtol=3e-8)
        return dict(seed=seed,lane=lane,n=m['arrived'],seconds=m['delay'],mean=m['delay']/m['arrived'],
                    peak=peak,copies=copies,parts=totals.tolist(),util=util.tolist(),
                    xs=xs,arrivals=fps,frame=[w.network_digest,w.factor_digest,w.ids_digest])


def summary(group):
    t = [x['mean'] for x in group]
    if not t:
        return {'count':0}
    n = sum(r['n'] for r in group)
    ranges = defaultdict(list)
    for r in group:
        ranges[r['seed']].append(r['mean'])
    gaps=[max(u)-min(u) for u in ranges.values() if len(u)==4]
    return dict(count=len(t), n=n, mean=sum(r['seconds'] for r in group)/n,
                parts=(np.sum([r['parts'] for r in group],0)/n).tolist(),
                all4=len(gaps),median_range=float(np.median(gaps)) if gaps else None,
                q=np.quantile(t,[.1,.5,.9]).tolist(),
                bins=np.histogram(t,[0,.3,.4,.5,1,2,5,10,np.inf])[0].tolist())


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--run', required=True)
    p.add_argument('--p3', action='store_true')
    p.add_argument('--count', type=int, default=12)
    args=p.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(183070)
    actor=Actor('pair','uniform')
    dll=engine(p3=args.p3)
    folder=_directory(ROOT,args.run)
    folder.mkdir()
    rows=[]
    started=monotonic()
    with (folder/'rows.jsonl').open('x',encoding='utf8') as out:
        for seed in range(183101,183101+args.count):
            for i in range(4):
                r=check(seed,i,actor,dll)
                rows.append(r)
                out.write(json.dumps(r)+'\n')
                out.flush()
            print(seed,[round(r['mean'],3) for r in rows[-4:]], [r['peak'] for r in rows[-4:]],flush=True)
    totals=dict(all=summary(rows), quiet=summary([r for r in rows if r['peak']<=100]),
                low=summary([r for r in rows if r['peak']<=100 and max(r['util'])<.90]))
    _publish(folder/'summary.json',dict(aggregate=totals,config=vars(args),seconds=monotonic()-started,
                 dll=dll.name,dll_sha256=_digest(dll)))
    print(totals)


if __name__=='__main__':
    main()
