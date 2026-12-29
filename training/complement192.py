"""Exhaustive physical responses around two observed deployments. No actor updates."""
import argparse
from hashlib import sha256
from itertools import combinations
import time
from pathlib import Path

import numpy as np
import torch

from simulation.world192 import OUT, World, STEP, M
from simulation.catalog192 import BUS, draw, provision
from training.management192 import config
from training.run192 import start, write
from training.admission192 import frozen
from research.REBUILD192.paired_runs import require, read

SITE = 2006916106964674459
ROW, T, U = 12, 2, 1107
ORIGIN = OUT/'h7_login'


def choices(s, pins, x, row):
    """Legal subsets of size up to two. Distinct new columns do not share capacity."""
    both = np.maximum(x, pins)
    free = (x[row] == 0)
    for a in (s.ram, s.disk):
        remaining = a[M:] - a[:M].astype('int64') @ both
        require(not (remaining < 0).any(), 'infeasible baseline')
        free &= (pins[row] == 1) | (remaining >= a[row])
    sites = list(map(int, np.flatnonzero(free)))
    return [k for n in range(3) for k in combinations(sites, n)]


def scores(cpu, x, table):
    v = (cpu*x/x.sum(1, keepdims=True)).sum(0)
    return dict(value=float(np.interp(v/(1+v), np.arange(513)/512, table).sum()),
                maximum=float(v.max()), loads=v)


def contrasts(records):
    index = {tuple(r['add']): r for r in records}
    require(len(index) == len(records), 'duplicate')
    base = index[()]
    pairs, single = [], []
    for key, r in index.items():
        if len(key) == 1:
            single.append(r)
        elif len(key) == 2:
            a, b = [index[(i,)] for i in key]
            x, y, z, w = (q['cost'] for q in (a,b,r,base))
            pairs.append(dict(add=key, interaction=z-x-y+w, reverse=x>w and y>w and z<w,
                           material=x>1.02*w and y>1.02*w and z<.98*w,
                           rescue=not (a['stable'] or b['stable']) and r['stable']))
    require(len(pairs)==len(single)*(len(single)-1)//2, 'missing pair')
    def stats(block):
        result = dict(n=len(block), stable=sum(r['stable'] for r in block),
                      wins=sum(r['cost'] < base['cost'] for r in block))
        if not block:
            return result
        for k in ('predicted', 'realized'):
            close = np.array([r[k]['value'] - base[k]['value'] for r in block])
            exact = np.array([r['cpu'] - base['cpu'] for r in block])
            result[k] = dict(minimum_change=close.min(), better=int((close<0).sum()),
                         sign_ok=int((np.sign(close)==np.sign(exact)).sum()))
        result.update(min_cpu=min(r['cpu'] for r in block),
                      cpu_better=sum(r['cpu'] < base['cpu'] for r in block),
                      min_cost=min(r['cost'] for r in block),
                      costs=np.quantile([r['cost'] for r in block],[.1,.5,.9]))
        return result
    summary = dict(base_cost=base['cost'],base_cpu=base['cpu'],base_peak=base['peak'],
                   single=stats(single),pair=stats([r for k,r in index.items() if len(k)==2]),
                   **{k:sum(r[k] for r in pairs) for k in ('reverse','material','rescue')})
    return pairs,summary


def run_arm(out, arm, table):
    s = provision(draw('fit', SITE))
    path = ORIGIN/f'e{U:05d}_{SITE}_{arm}.npz'
    with np.load(path,allow_pickle=False) as a:
        x, f, rates, history, loads = (a[k] for k in ('x','frames','rates','history','load'))
    start_at, stop_at = T*STEP,(T+1)*STEP
    require(x.shape==(12,M,s.n) and np.flatnonzero(x[T,ROW]).tolist()==[31], 'wrong sample')
    records, frames, hist, actions = [], [], [], []
    with World(s, 12*STEP, management=config(s,100.)) as w:
        for y in x[:T]:
            w.advance(y)
        np.testing.assert_array_equal(w.out[:start_at],f[:start_at])
        np.testing.assert_array_equal(w.history[:start_at],history[:start_at])
        with w.branch() as unchanged:
            unchanged.advance(x[T])
            np.testing.assert_array_equal(unchanged.out[:stop_at],f[:stop_at])
        expected = history[start_at:stop_at]
        scale = s.work/w.caps[start_at, :s.n]
        cp = scale*rates[T].sum(0)[BUS,None]
        ca = scale*(expected.sum((0,1))/7200)[BUS,None]
        np.testing.assert_allclose(scores(cp,x[T],table)['loads'],loads[T,:s.n],rtol=1.e-11,atol=1.e-11)
        for n, add in enumerate(choices(s,w.pins,x[T],ROW)):
            y = x[T].copy()
            for j in add:
                y[ROW,j] = 1
            with w.branch(stop_at) as sim:
                sim.advance(y)
                np.testing.assert_array_equal(sim.previous,y)
                np.testing.assert_array_equal(sim.history[start_at:],expected)
                report = sim.summary()
                h = report['elapsed_physical']-900*stop_at
                current = sim.out[start_at:]
                arrivals = int(expected.sum())
                require(arrivals>0 and h>=-1.e-7 and (n==0 or report['hash']==records[0]['row']['hash']),
                        'external or time')
                cost = current[:,3].sum()/arrivals
                np.testing.assert_allclose(cost,(report['total']-f[:start_at,3].sum())/arrivals,
                                           rtol=2.e-8,atol=1.e-8)
                peak=int(current[:,4].max())
                records.append(dict(add=add, predicted=scores(cp,y,table), realized=scores(ca,y,table),
                                    requests=arrivals, cost=cost, cpu=sim.exposure[-1][:s.n].sum()/arrivals,
                                    peak=peak, extra=h, stable=peak<=10000 and h<=900, row=report))
                hist.append(sim.hist.copy())
                frames.append(current.copy())
                actions.append(y)
            if n%40==0:
                print(arm,n,flush=True)
        np.savez_compressed(out/f'data_{arm}.npz',hist=hist,frames=frames,history=history[:stop_at],
                            actions=actions,pins=w.pins,previous=w.previous,caps=w.caps[:stop_at])
    pairs, summary = contrasts(records)
    write(out/f'cases_{arm}.json',dict(input_sha=sha256(path.read_bytes()).hexdigest(),
          records=records,pairs=pairs,summary=summary))
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument('--run',required=True)
    p.add_argument('--workers',type=int,choices=[1],required=True)
    args=p.parse_args(argv)
    torch.set_num_threads(1)
    started=time.perf_counter()
    out=start(args)
    cur=read(out/'run.json')
    before=read(ORIGIN/'run.json')
    require(cur['dll']==before['dll'] and all(cur['hashes'].get(k)==v for k,v in before['hashes'].items()),
            'different source')
    require(cur['argv'][1:3]==['study192','complement'],'wrong command')
    model,digest=frozen(ORIGIN.name,U-1)
    write(out/'inputs.json',dict(source=before['revision'],weight_sha=digest,system=SITE,
           episode=U,step=T,row=ROW,protocol=sha256(Path('research/REBUILD192/COMPLEMENT.md').read_bytes()).hexdigest()))
    try:
        data=[run_arm(out,j,model[2].table[0]) for j in range(2)]
    except Exception as exc:
        write(out/'error.json',dict(error=repr(exc)))
        raise
    write(out/'summary.json',dict(results=data,seconds=time.perf_counter()-started))
