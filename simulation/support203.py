"""Offline capacity diagnostics of fixed, already selected matrices.

No LP variable can change a deployment. Not called by D, S or the simulator.
"""
import json

import numpy as np
from scipy.optimize import linprog
from training.physical203 import ROOT, make, observation
from simulation.whole203 import options
from simulation.control203 import verify


def pressure(x, work, rates, capacity):
    # f[i,j] nominal completed stages per second, t peak CPU fraction.
    # No paths, no release times, arbitrary divisible splitting.
    i, j = np.nonzero(x)
    m = len(i)
    allocation = np.zeros((x.shape[0], m+1))
    cpu = np.zeros((x.shape[1], m+1))
    allocation[i, np.arange(m)] = 1
    cpu[j, np.arange(m)] = work[i, j]
    cpu[:, -1] = -capacity
    opt = linprog(np.eye(1, m+1, m)[0], A_ub=cpu, b_ub=np.zeros(len(cpu)),
                  A_eq=allocation, b_eq=rates, method="highs")
    if not opt.success:
        raise RuntimeError(opt.message)
    f = np.zeros_like(work, dtype=float)
    f[i,j] = opt.x[:-1]
    np.testing.assert_allclose(f.sum(1), rates, atol=1e-7)
    assert np.max((f*work).sum(0)/capacity) <= opt.fun + 1e-7
    return float(opt.fun), f


def diagnose(w, x):
    verify(w, x)
    lo = w['offset'][:-1]
    full = np.array_equal(x, x[lo][w['biz']])
    row = {}
    for f in range(-2,16):
        frames = slice(0,48) if f == -1 else slice(0,1) if f == -2 else slice(3*f,3*f+3)
        arrivals = w['demand'][:16].mean(0) if f == -1 else w['demand'][max(f,0)]
        freq = arrivals.sum(0)
        cap = w['cpu'][frames].mean(0)
        rho, _ = pressure(x,w['work'],freq[w['biz']],cap)
        out = dict(flexible_cpu=rho)
        if full:
            # Construct one feasible fractional routing keeping every
            # service on a single site, then charge the actual entry paths.
            cost = np.add.reduceat(w['work'],lo,axis=0)
            site, routed = pressure(x[lo],cost,freq,cap)
            shares = routed / np.maximum(freq[:,None],1e-16)
            entry = (arrivals*w['inputs']) @ shares
            loads = entry.ravel() @ w['routes'].reshape(entry.size,-1)
            wire = float(np.max(loads / w['bw'][frames].mean(0)))
            out.update(same_site_cpu=site,entry=wire,achievable_fluid=max(site,wire))
        row['open' if f == -2 else 'average' if f == -1 else str(f)] = out
    return row


def main():
    for name, start in [('portfolio_full',2034401),('check_full',2034501)]:
        d = ROOT / name
        rows = {}
        for seed in range(start,start+8):
            w = make(seed,1,'portfolio')
            for arm in ['whole_service','layers']:
                stem = d / f'{seed}_{arm}'
                trace = json.loads(stem.with_suffix('.progress').read_text())
                if stem.with_suffix('.npz').exists():
                    x = np.load(stem.with_suffix('.npz'))['target'][0]
                    source = 'execution'
                else:
                    assert arm == 'whole_service'
                    selected = trace['open_probe_ms']['selected']
                    obs = observation(w)
                    choices = options(obs)
                    assert selected < len(choices)
                    x = choices[selected]
                    source = 'deterministic reconstruction from recorded choice'
                row = diagnose(w,x)
                rows[stem.name] = dict(source=source,loads=row,layout=x.tolist())
                print(stem.name,source[:3],*[round(r,3) for r in (
                      row['open']['flexible_cpu'],row['average']['flexible_cpu'],
                      max(row[str(i)]['flexible_cpu'] for i in range(16)),
                      max(row[str(i)].get('achievable_fluid',0.) for i in range(16)))],flush=True)
        (d/'fixed_support.json').write_text(json.dumps(rows,indent=2),encoding='utf8')


if __name__ == '__main__':
    main()
