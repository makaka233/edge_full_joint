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


def fluid(w, x):
    """Exact minimax load for divisible nominal traffic along the allowed paths.

    One variable per adjacent origin/destination pair and service stage.
    Source constraints fix arrival rates and each intermediate balances flow.
    """
    from scipy.sparse import coo_matrix
    n = len(w['ram'])
    nresources = n + len(w['nominal_bw'])
    offers = w['demand'][:16].transpose(0,2,1).reshape(16,-1)
    rhs = list(offers.T)
    rows, cols, weights = [], [], []
    cons, variables, coeff = [], [], []
    column = 0
    for b, (lo, hi) in enumerate(zip(w['offset'][:-1],w['offset'][1:])):
        previous = {node:b*n+node for node in range(n)}
        for i in range(lo,hi):
            current = {}
            volume = w['inputs'][b] if i == lo else w['data'][i-1]
            for target in np.flatnonzero(x[i]):
                if i + 1 < hi:
                    current[target] = len(rhs)
                    rhs.append(np.zeros(16))
                for origin, left in previous.items():
                    rows.append(left)
                    cols.append(column)
                    weights.append(1.)
                    if i + 1 < hi:
                        rows.append(current[target])
                        cols.append(column)
                        weights.append(-1.)
                    cons.append(target)
                    variables.append(column)
                    coeff.append(w['work'][i,target])
                    for edge in np.flatnonzero(w['routes'][origin,target]):
                        cons.append(n+edge)
                        variables.append(column)
                        coeff.append(volume)
                    column += 1
            previous = current
    A = coo_matrix((weights,(rows,cols)),shape=(len(rhs),column+1)).tocsr()
    rhs = np.asarray(rhs).T
    obj = np.zeros(column+1)
    obj[-1] = 1.
    capacities = np.hstack((w['cpu'][:48],w['bw'][:48])).reshape(16,3,-1).mean(1)
    loads = []
    for cap, demand in zip(capacities,rhs):
        B = coo_matrix((np.r_[coeff,-cap], (np.r_[cons,np.arange(nresources)],
                       np.r_[variables,np.full(nresources,column)])),
                       shape=(nresources,column+1)).tocsr()
        sol = linprog(obj,A_ub=B,b_ub=np.zeros(nresources),A_eq=A,b_eq=demand,method='highs')
        if not sol.success:
            raise RuntimeError(sol.message)
        assert (B@sol.x).max() < 1.e-6 and abs(A@sol.x-demand).max() < 1.e-6
        loads.append(float(sol.fun))
    return loads


def investigate():
    from simulation.control203 import choose
    d = ROOT / 'check_full'
    data = json.loads((d/'fixed_support.json').read_text())
    all_results = {}
    for seed in [2034506,2034507]:
        w = make(seed,1,'portfolio')
        obs = observation(w)
        group = data[f'{seed}_whole_service']
        selected = np.asarray(group['layout'])
        candidates = options(obs)+[choose('topo',obs)]
        candidates.append(np.asarray(data[f'{seed}_layers']['layout']))
        all_results[seed] = []
        for j, x in enumerate(candidates):
            verify(w, x)
            load = fluid(w,x)
            cpu = diagnose(w,x)
            floors = [cpu[str(i)]['flexible_cpu'] for i in range(16)]
            assert np.min(np.subtract(load,floors)) >= -1.e-6
            if j < 6:
                assert np.allclose(x,x[w['offset'][:-1]][w['biz']])
                assert min(cpu[str(i)]['achievable_fluid']-load[i] for i in range(16)) > -1.e-6
            same = np.array_equal(x,selected)
            print(seed,j,same,round(max(floors),4),round(max(load),4),np.round(load,3) if same else '',flush=True)
            all_results[seed].append(dict(index=j,selected_whole=same,combined=load,cpu=floors))
    (d/'incident_support.json').write_text(json.dumps(all_results,indent=2),encoding='utf8')


if __name__ == '__main__':
    main()
    investigate()
