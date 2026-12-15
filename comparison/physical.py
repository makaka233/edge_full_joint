"""Paired FD, SS and SD experiment. Invoked only by main.py physical."""
import argparse
import ctypes as C
from hashlib import sha256
import json
from itertools import product
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from simulation.native.configuration import validate_configuration
from simulation.native.inputs import ENVIRONMENT as E, SERVICES as S
from simulation.native.paths import PROJECT, RESULTS

H = 7200
# Historical tape prefix for offline replay and a matched observation time only.
# It never cancels a request or releases a score.
TAPE_PREFIX = 1.50001
GROUPS = ((0, 1, 7), (2, 6, 8), (3, 4), (5, 9))
CHAINS = S['services']
NODE = np.array([E['ram_node'], E['ssd_node']], dtype=float).T.copy()
STAGE = np.array([S['ram_stage'], S['ssd_stage']]).T.copy()
BUDGET = np.ascontiguousarray(np.concatenate((NODE.T.ravel(), STAGE.T.ravel())), dtype='d')
ARR = np.dtype([('t', 'd'), ('id', 'i4'), ('user', 'i8'), ('src', 'i4'), ('svc', 'i4')], align=True)
PLAN = np.dtype([('t', 'd'), ('src', 'i4'), ('svc', 'i4')])
ARMS = ['FD', 'SS', 'SD']


def build(out, *, acceptance=False):
    audit = validate_configuration()
    phys = audit['effective_configuration']['compiled_tables']
    # Independently check hop minimization and every routing cost, including ties.
    hops = np.full((32, 32), 1000)
    np.fill_diagonal(hops, 0)
    for a, b, w in E['edges']:
        hops[a, b] = hops[b, a] = w
    for j in range(32):
        hops = np.minimum(hops, hops[:, j, None] + hops[j, :])
    if not np.array_equal(hops, phys['ROUTE_L']):
        raise ValueError('Route length mismatch')
    for a, row in enumerate(phys['ROUTE']):
        for b, path in enumerate(row):
            cost = sum(1/phys['BANDWIDTH'][e] for e in path[:hops[a,b]])
            if abs(cost-phys['PATH_TIME'][a][b]) > 1e-12:
                raise ValueError('Path cost mismatch')
    zig = RESULTS / 'NATIVE_7200S_WINDOWS/toolchain/ziglang/zig.exe'
    cc = [str(zig), 'c++'] if zig.exists() else [os.environ.get('CXX', 'g++')]
    target = out / ('physical.dll' if os.name == 'nt' else 'physical.so')
    source = 'comparison/env_acceptance.cpp' if acceptance else 'comparison/physical.cpp'
    cmd = cc + ['-std=c++17', '-O3', '-shared', source, '-o', str(target)]
    if os.name != 'nt':
        cmd.append('-fPIC')
    subprocess.run(cmd, check=True)
    lib = C.CDLL(str(target))
    v, i, d = C.c_void_p, C.c_int, C.c_double
    for name, ret, args in [
        ('fast_create', v, [i]), ('fast_destroy', None, [v]), ('fast_set_layout', i, [v,v]),
        ('fast_use_bounded',i,[v]), ('fast_score',i,[v,i,v]),
        ('fast_add_arrivals', i, [v,v,i]), ('fast_advance', i, [v,d]),
        ('fast_verify', i, [v,v,v]), ('diagnostic_rows', i, [v,i,i,v]),
        ('diagnostic_load', None, [v,v]),
        ('diagnostic_load_aware',None,[v]),
        ('diagnostic_stages', i, [v,i,v]),
        ('joint_search', d, [v,v,v,i,i,i,i]),
        ('capacity_search', d, [v,v,v,i,i,i,i,v]),
        ('service_bounds', d, [v,v,v]),
        ('fast_score_detail', i, [v,i,v]), ('improve',d,[v,v,v,i,i,i,i])]:
        fn = getattr(lib, name)
        fn.argtypes, fn.restype = args, ret
    return lib, dict(compiler=cmd, dll_sha256=sha256(target.read_bytes()).hexdigest(),
                     sources=audit['source_sha256'])


def demand(seed, planning=False):
    rng = np.random.default_rng(seed)
    rows, base = [], 0
    for state, group in enumerate(GROUPS):
        n = 400 if planning else rng.poisson(H*18)
        a = np.zeros(n, dtype=PLAN if planning else ARR)
        a['t'] = np.sort(rng.uniform(0, n/18 if planning else H, n))
        a['src'] = np.where(rng.random(n)<.6, 8*state+rng.integers(8,size=n), rng.integers(32,size=n))
        a['svc'] = np.where(rng.random(n)<.45, rng.choice(group,size=n), rng.integers(10,size=n))
        if not planning:
            a['t'] += state*H
            a['id'] = a['user'] = np.arange(base,base+n)
        rows.append(a)
        base += n
    return rows


def validate(x, whole, nodes=NODE):
    if (x.shape != (28,32) or x.dtype != np.uint8 or not x.flags.c_contiguous
            or (x>1).any() or not x.any(1).all() or np.any(x.T@STAGE > nodes+1e-7)):
        raise ValueError('Infeasible placement')
    if whole and any(not np.all(x[c]==x[c[0]]) for c in CHAINS):
        raise ValueError('Incomplete service copy')


def initial(seed, nodes=NODE):
    rng = np.random.default_rng(seed)
    size = np.stack([STAGE[c].sum(0) for c in CHAINS])
    order = sorted(range(10), key=lambda s: np.all(nodes>=size[s],axis=1).sum())
    for _ in range(500):
        left = nodes.copy()
        x = np.zeros((28,32),dtype=np.uint8)
        for s in order:
            good = np.flatnonzero(np.all(left>=size[s],axis=1))
            if not len(good):
                break
            n = rng.choice(good)
            left[n] -= size[s]
            x[CHAINS[s],n] = 1
        else:
            validate(x, True, nodes)
            return x
    raise ValueError('No feasible full-service starting point found')


def solve(lib, arm, iteration, incumbents):
    draws = demand(700+iteration, True)
    whole, dynamic = arm[0]=='F', arm[1]=='D'
    masks = []
    for j in range(4 if dynamic else 1):
        pilot = draws[j] if dynamic else np.concatenate(draws)
        seed = 800+iteration*11+j
        starts = {'FD':(), 'SS':(), 'SD':('FD','SS')}[arm]
        x = incumbents[starts[iteration%len(starts)]][j].copy() if starts else initial(seed)
        lib.improve(x.ctypes.data,BUDGET.ctypes.data,pilot.ctypes.data,len(pilot),seed,whole,3000)
        validate(x,whole)
        masks.append(x)
    return np.stack(masks if dynamic else masks*4)


def check(code):
    if code:
        raise RuntimeError(f'Native operation failed ({code})')


def stats(rows, services):
    done = rows[:,0]==2
    if not done.all():
        raise ValueError('Unsettled requests')
    latency = rows[done,1]*1000
    parts = rows[done,2:]*1000
    if len(latency)==0 or not np.allclose(latency, parts.sum(1),rtol=0,atol=1e-6):
        raise ValueError('Delay accounting mismatch')
    valid = len(latency)
    mean = latency.mean()
    missed = len(rows)-valid
    elapsed = mean  # historical field names now both refer to full completion
    return dict(arrivals=len(rows), completed=valid, timeout=missed,
                mean=mean, p95=np.percentile(latency,95), p99=np.percentile(latency,99),
                capped=elapsed, native=elapsed,
                wireless=parts[:,0].mean(), first=parts[:,1].mean(),
                between=parts[:,2].mean(), cpu=parts[:,3].mean(),
                crossed=int(np.count_nonzero(parts[:,2]>0)),
                share=parts[:,2].mean()/mean,
                services=[dict(n=int((services==s).sum()),timeout=int(((services==s)&~done).sum()),
                               parts_ms=parts[services[done]==s].sum(axis=0).tolist(),
                               completed_ms=float(rows[(services==s)&done,1].sum()*1000)) for s in range(10)])


def finish_tape(lib, engine, periods, end):
    """Drain a finite offline input tape without discarding late requests."""
    detail = np.empty(3)
    step = 1.
    while True:
        check(lib.fast_advance(engine,end))
        for period in periods:
            check(lib.fast_score_detail(engine,period,detail.ctypes.data))
            if detail[1]:
                break
        else:
            return
        end += step
        step *= 2


def run(lib, demands, layouts):
    # Full trajectory in one Engine. Previously dispatched jobs keep their destination.
    engine = lib.fast_create(0)
    if not engine:
        raise MemoryError()
    size = sum(map(len,demands))
    data = np.empty((size,6),dtype='d')
    try:
        for j,(x,a) in enumerate(zip(layouts,demands,strict=True)):
            check(lib.fast_set_layout(engine,x.ctypes.data))
            check(lib.fast_add_arrivals(engine,a.ctypes.data,len(a)))
            check(lib.fast_advance(engine,H*(j+1)))
        finish_tape(lib,engine,range(len(demands)),len(demands)*H)
        err = np.empty(2)
        check(lib.fast_verify(engine,err.ctypes.data,err[1:].ctypes.data))
        check(lib.diagnostic_rows(engine,0,size,data.ctypes.data))
        groups = []
        off = 0
        for j,a in enumerate(demands):
            g = stats(data[off:off+len(a)],a['svc'])
            detail = np.empty(3)
            check(lib.fast_score_detail(engine,j,detail.ctypes.data))
            if not np.allclose(detail,[len(a),0,g['mean']*g['completed']/1000],rtol=1e-10,atol=1e-7):
                raise ValueError('Native GS accounting mismatch')
            off += len(a)
            groups.append(g)
        return dict(gs=groups,overall=stats(data,np.concatenate([a['svc'] for a in demands])),
                    conservation=err[0],capacity=err[1])
    finally:
        lib.fast_destroy(engine)

def capacity_check(archive):
    """Diagnostic for the original SSD allocation. Keep the other seven chains."""
    with np.load(archive) as f:
        x = f['FD'].copy()
    pair = (1, 4)
    eligible = [np.flatnonzero((NODE>=STAGE[CHAINS[s]].sum(0)).all(1)) for s in pair]
    hosts = eligible[0]
    if not np.array_equal(hosts, eligible[1]) or len(hosts)!=4:
        raise ValueError('Expected the four original shared sites')
    cpu = np.array(E['cpu'])[hosts]
    for j, group in enumerate(GROUPS):
        work = np.array([sum(S['work'][k] for k in CHAINS[s]) *
                         18*(.055+.45*(s in group)/len(group)) for s in pair])
        def pressure(ids):
            cap = np.bincount(ids,weights=cpu,minlength=2)
            return np.max(work/cap)
        alloc = min((z for z in product(range(2), repeat=4) if len(set(z))==2),key=pressure)
        x[j][:,hosts] = 0
        for n,idx in zip(hosts,alloc):
            x[j,CHAINS[pair[idx]],n] = 1
        validate(x[j],True)
        print('min possible max load',j,pressure(alloc),alloc)
    return {'FD_capacity':x}


def select(lib, out, reference=None):
    d = demand(41)
    pool, chosen, history = {}, {}, {}
    def pilot(name,x):
        r = run(lib,d,x)
        history[name] = r
        pool[name] = x
        print('pilot',name,round(r['overall']['mean'],2),r['overall']['timeout'],flush=True)

    def key(r):
        return r['capped']

    for arm in ARMS:
        if reference:
            with np.load(reference,allow_pickle=False) as previous:
                old = previous[arm]
            if old.shape != (4,28,32) or (arm=='SS' and not np.all(old==old[0])):
                raise ValueError('Invalid reference layout schedule')
            for x in old:
                validate(x,arm=='FD')
            pilot(arm+'-previous',old)
        for trial in range(3):
            pilot(arm+str(trial),solve(lib,arm,trial,chosen))
        allowed = {'FD':['FD'],'SS':['SS'],'SD':ARMS}[arm]
        names = [n for n in pool if n[:2] in allowed]
        if arm[1]=='S':
            winner = min(names,key=lambda n:key(history[n]['overall']))
            chosen[arm] = pool[winner]
        else:
            winners = [min(names,key=lambda n:key(history[n]['gs'][j])) for j in range(4)]
            chosen[arm] = np.stack([pool[n][j] for j,n in enumerate(winners)])
    # Challenge each static incumbent with every state-specialized optimum.
    for a,b in [('SS','SD'),('SS','FD')]:
        for j,x in enumerate(chosen[b]):
            pilot(a+'-challenge-'+b+str(j),np.stack([x]*4))
        names = [n for n in pool if n[:2]=='SS']
        chosen[a] = pool[min(names,key=lambda n:key(history[n]['overall']))]
    # Include the final static challenger for each state.
    for a in ['SD']:
        names = list(pool)
        chosen[a] = np.stack([pool[min(names,key=lambda n:key(history[n]['gs'][j]))][j]
                              for j in range(4)])
    (out/'pilot.json').write_text(json.dumps(history))
    np.savez_compressed(out/'masks.npz',**pool,**chosen)
    return chosen


DAYS = (0, 1, 3, 5, 7)
SEEDS = (1401, 1402, 1403)
REGIONAL_SEEDS = (3401, 3402, 3403)
BALANCED_SEEDS = (4401, 4402, 4403)
MATCH_SEEDS = (5401, 5402, 5403)


def trace_study(out):
    from simulation.demand import EvolvingDemand

    manifest = dict(sha=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                    sources=validate_configuration()['source_sha256'], seeds=SEEDS,
                    numpy=np.__version__, days=DAYS)
    (out/'manifest.json').write_text(json.dumps(manifest, indent=2))
    windows = [12*d+1 for d in DAYS]
    for seed in SEEDS:
        model = EvolvingDemand(seed)
        counts, samples = [], {}
        for p in range(56*12):
            a = model.read(p*H, (p+1)*H)
            counts.append(model.counts)
            if p+1 in windows:
                samples[f'pilot{p+1}'] = a[:400].copy()
            if p in windows:
                samples[f'window{p}'] = a
            if p-1 in windows:
                n = a['t'].searchsorted(p*H+TAPE_PREFIX)
                samples[f'tail{p-1}'] = a[:n].copy()
            model.advance()
        counts = np.stack(counts)
        np.savez(out/f'trace-{seed}.npz', counts=counts, **samples)
        y = counts.reshape(len(counts), -1)/H
        total = y.sum(1)
        shares = y/total[:, None]
        forecasts = dict(calendar=np.tile(y[:336].reshape(4,84,-1).mean(0), (4,1)),
                         last=y[335:-1], recent=(y[333:-3]+y[334:-2]+y[335:-1])/3)
        error = {name:float(abs(y[336:]-f).sum()/y[336:].sum()) for name,f in forecasts.items()}
        work = np.array([sum(S['work'][i] for i in chain) for chain in CHAINS])
        load = counts.sum(1)@work/H/sum(E['cpu'])
        report = dict(seed=seed, identity=model.identity, requests=int(counts.sum()),
                      rate_quantiles=np.quantile(total,[0,.1,.5,.9,1]).tolist(),
                      cpu_quantiles=np.quantile(load,[0,.1,.5,.9,1]).tolist(),
                      mean_by_service=(counts.sum((0,1))/len(counts)/H).tolist(),
                      error=error, tv={h:float(abs(shares[h:]-shares[:-h]).sum(1).mean()/2)
                                       for h in (1,12,36,60,84)},
                      sha256=sha256((out/f'trace-{seed}.npz').read_bytes()).hexdigest())
        (out/f'stats-{seed}.json').write_text(json.dumps(report,indent=2))
        print(seed, error, report['rate_quantiles'], flush=True)



def load_windows(folder, seed, *, verify_replay=False):
    meta = json.loads((folder/'manifest.json').read_text())
    reports = [json.loads((folder/f'stats-{s}.json').read_text()) for s in SEEDS]
    for report in reports:
        err = report['error']
        if err['calendar'] <= min(err['last'], err['recent']):
            raise ValueError('Calendar forecast sufficient, stop')
    current = validate_configuration()['source_sha256']
    if meta['sources'] != current:
        inputs = ('configs/environment.yaml','simulation/demand.py','simulation/native/native_exact.cpp')
        if not verify_replay or any(current[k] != meta['sources'][k] for k in inputs):
            raise ValueError('Demand or physics changed since trace generation')
        if current['configs/services.yaml'] != meta['sources']['configs/services.yaml']:
            # Compare only with the registered pre-scaling service definition.
            raw = subprocess.check_output(['git','show','2d994b6c1fb5bb70e13efea0c833d9ffaa24d1b1:configs/services.yaml'])
            if sha256(raw).hexdigest()!=meta['sources']['configs/services.yaml']:
                raise ValueError('Unrecognized reference service file')
            before = json.loads(raw)
            if dict(before,work=S['work']) != S:
                raise ValueError('Service changes beyond CPU work')
    path = folder/f'trace-{seed}.npz'
    digest = sha256(path.read_bytes()).hexdigest()
    if digest != reports[SEEDS.index(seed)]['sha256']:
        raise ValueError('Trace changed')
    windows = []
    with np.load(path, allow_pickle=False) as f:
        for day in DAYS:
            p = 12*day+1
            pilot = np.zeros(400, PLAN)
            prior = f[f'pilot{p}']
            for key in PLAN.names:
                pilot[key] = prior[key]
            pilot['t'] -= (p-1)*H
            a, tail = f[f'window{p}'], f[f'tail{p}']
            merged = np.concatenate((a,tail))
            rows = np.zeros(len(merged), ARR)
            for key in merged.dtype.names:
                rows[key] = merged[key]
            rows['t'] -= p*H
            rows['id'] = np.arange(len(rows))
            windows.append((pilot, rows, len(a), f['counts'][p-1].sum(0)/H))
    return windows, digest


def forecast_layouts(lib, windows, nodes=NODE, *, joint=False, pressure=None,
                     staged_candidates=None):
    pilots = [w[0] for w in windows]
    pooled = np.concatenate(pilots)
    limits = {}
    if pressure is not None:
        limits = {id(p):rate_forecast([b]) for p,b in zip(pilots,pressure,strict=True)}
        limits[id(pooled)] = rate_forecast(pressure)
    budget = np.ascontiguousarray(np.concatenate((nodes.T.ravel(), STAGE.T.ravel())), dtype='d')

    def score(x, data, whole=False, steps=0, seed=0):
        solver = lib.joint_search if joint else lib.improve
        args = (x.ctypes.data,budget.ctypes.data,data.ctypes.data,len(data),seed,whole,steps)
        value = (lib.capacity_search(*args,limits[id(data)].ctypes.data) if limits
                 else solver(*args))
        validate(x, whole, nodes)
        return value

    def search(data, whole, starts, record=None):
        candidates = []
        for i,start in enumerate(starts):
            x = start.copy()
            score(x, data, whole, 4500 if joint else 3000, 310+i)
            candidates.append(x)
        ordered = sorted(candidates,key=lambda x:score(x,data,whole))
        if record is not None:
            record.append(ordered)
        return ordered[0]

    starts = [initial(41,nodes), initial(42,nodes)]
    if joint:
        starts.append(initial(43,nodes))
    fixed = search(pooled, False, starts)
    full, staged = [], []
    for pilot in pilots:
        fd = search(pilot, True, starts)
        sd = search(pilot, False, [fd, *starts[:2]] if joint else [fd, fixed],staged_candidates)
        full.append(fd)
        staged.append(sd)
    return fixed, full, staged


def replay_window(lib, window, x, seconds=H, *, regional=False):
    _, rows, count, _ = window
    engine = lib.fast_create(0)
    if not engine:
        raise MemoryError()
    try:
        check(lib.fast_set_layout(engine, x.ctypes.data))
        check(lib.fast_add_arrivals(engine, rows.ctypes.data, len(rows)))
        check(lib.fast_advance(engine,H))
        load = np.empty(168)
        lib.diagnostic_load(engine,load.ctypes.data)
        load *= H/seconds
        finish_tape(lib,engine,[0],H + TAPE_PREFIX)
        data = np.empty((count,6))
        check(lib.diagnostic_rows(engine,0,count,data.ctypes.data))
        detail, err = np.empty(3), np.empty(2)
        check(lib.fast_score_detail(engine,0,detail.ctypes.data))
        check(lib.fast_verify(engine,err.ctypes.data,err[1:].ctypes.data))
        g = stats(data, rows['svc'][:count])
        if regional:
            stage = np.zeros((4,28,5))
            check(lib.diagnostic_stages(engine,count,stage.ctypes.data))
            cells = 10*(rows['src'][:count]//8)+rows['svc'][:count]
            missed = data[:,0]==3
            values = (None, missed, 1000*data[:,1])
            cohort = np.stack([np.bincount(cells, weights=w, minlength=40).reshape(4,10)
                               for w in values],axis=-1)
            if (not np.isclose(cohort[:,:,2].sum(),g['capped']*count)
                    or not np.allclose(stage[:,:,1:3].sum((0,1)),
                                       np.array([g['cpu'],g['first']+g['between']])*g['completed'])
                    or any((stage[:,chain,0]!=(cohort[:,s,0]-cohort[:,s,1])[:,None]).any()
                           for s,chain in enumerate(CHAINS))):
                raise ValueError('Region or stage accounting mismatch')
            g.update(cohort=cohort.tolist(), stage=stage.tolist())
        if not np.allclose(detail, [count,0,g['mean']*g['completed']/1000], rtol=1e-10,atol=1e-7):
            raise ValueError('Misassigned window or unsettled request')
        return dict(**g, conservation=err[0], capacity=err[1], offered=load.tolist())
    finally:
        lib.fast_destroy(engine)


def aggregate(groups):
    n = sum(g['arrivals'] for g in groups)
    done = sum(g['completed'] for g in groups)
    if done!=n or any(g['completed']!=g['arrivals'] for g in groups):
        raise ValueError('Cannot pool incomplete or cancelled cohorts')
    ms = sum(g['completed']*g['mean'] for g in groups)
    return dict(mean=ms/done, timeout=(n-done)/n, arrivals=n,
                capped=ms/n,
                share=sum(g['completed']*g['between'] for g in groups)/ms)


def swap_ssd():
    nodes = NODE.copy()
    cpu = np.asarray(E['cpu'])
    for region in np.arange(32).reshape(4,8):
        a, = region[cpu[region] == 20]
        b, = region[(cpu[region] == 5) & (NODE[region,0] == 80) & (NODE[region,1] == 12800)]
        nodes[[a,b],1] = NODE[[b,a],1]
    if not np.array_equal(np.sort(nodes,axis=0),np.sort(NODE,axis=0)):
        raise ValueError('Storage budget changed')
    return nodes


def stratified_pilot(a, rng, block=20):
    # Uniform circular block per equal-count stratum. Preserve observed gaps
    # except when the circular block wraps, or another block begins.
    if len(a) < 20*block:
        raise ValueError('Insufficient planning history')
    edges = np.linspace(0,len(a),21,dtype=int)
    indices = np.concatenate([lo+(rng.integers(hi-lo)+np.arange(block))%(hi-lo)
                              for lo,hi in zip(edges[:-1],edges[1:])])
    sub = a[indices]
    pilot = np.empty(len(indices), PLAN)
    pilot['src'], pilot['svc'] = sub['src'], sub['svc']
    gaps = np.diff(sub['t'])
    gaps[np.diff(indices)!=1] = H/len(a)
    gaps[block-1::block] = H/len(a)
    pilot['t'] = np.r_[0.,gaps.cumsum()]
    return pilot


def history_windows(folder, seed):
    from simulation.demand import EvolvingDemand
    windows, digest = load_windows(folder, seed, verify_replay=True)
    model = EvolvingDemand(seed)
    rng = np.random.default_rng(8000+seed)
    plan = []
    with np.load(folder/f'trace-{seed}.npz',allow_pickle=False) as f:
        for p in range(12*max(DAYS)+3):
            a = model.read(p*H,(p+1)*H)
            if not np.array_equal(model.counts,f['counts'][p]):
                raise ValueError('Replayed counts differ')
            model.advance()
            if p%12 == 0 and p//12 in DAYS:
                if not np.array_equal(a[:400],f[f'pilot{p+1}']):
                    raise ValueError('Replayed pilot differs')
                j = DAYS.index(p//12)
                pilot, rows, n, rates = windows[j]
                sample = stratified_pilot(a,rng)
                windows[j] = (sample,rows,n,rates)
                def shares(z):
                    return np.bincount(z['src']*10+z['svc'],minlength=320)/len(z)
                target = shares(rows[:n])
                plan.append(dict(previous=len(a), arrivals=n,
                                 positions=sha256(sample.tobytes()).hexdigest(),
                                 tv={k:float(abs(shares(z)-target).sum()/2) for k,z in
                                     [('first',pilot),('stratified',sample),('full',a)]}))
            if p%12 == 1 and p//12 in DAYS and not np.array_equal(a,f[f'window{p}']):
                raise ValueError('Unmatched evaluation trace')
            if p%12 == 2 and p//12 in DAYS:
                tail = a[a['t']<p*H+TAPE_PREFIX]
                if not np.array_equal(tail,f[f'tail{p-1}']):
                    raise ValueError('Unmatched tape prefix')
    return windows,digest,plan



def rate_forecast(observed):
    """Pack completed snapshots with long-run moments. No future sample input."""
    c = E['evolving']
    nominal = (np.asarray(c['active_fraction'])*c['population_by_primary_service']
               * c['registered_fraction']*c['arrival_intensity_multiplier']/c['mean_interval_s'])
    pref = np.array(c['preference_alpha'])
    nominal[c['personal_services']] = nominal[0]*pref/pref.sum()
    local = c['regional_log_sd']**2+c['local_log_sd']**2
    variance = c['service_log_sd']**2+np.log1p(np.expm1(local)/4)
    observed = np.asarray(observed,dtype='d')
    if (observed.ndim!=2 or observed.shape[1]!=10 or not len(observed)
            or not np.isfinite(observed).all() or (observed<0).any()):
        raise ValueError('Expected one or more snapshots of ten service rates')
    p = -np.expm1(-48/c['service_hours'])
    return np.r_[p,np.sqrt(variance),len(observed),nominal,observed.ravel()]


def joint_windows(seed, seconds, *, days=DAYS, access=None, continuation=None):
    """Planning uses only the previous GS. Test dates are fixed before sampling."""
    from simulation.demand import EvolvingDemand
    model = EvolvingDemand(seed)
    rng = np.random.default_rng(8000+seed)
    digest = sha256()
    windows, plan = [], []
    work = np.array([sum(S['work'][i] for i in chain) for chain in CHAINS])
    for p in range(12*max(days)+3):
        a = model.read(p*H,(p+1)*H)
        model.advance()
        if p//12 not in days:
            continue
        if p%12==0:
            if access is not None:
                access.append(model.history[-1]/H)
            pilot = stratified_pilot(a,rng,block=40)
            prev = np.bincount(a['svc'],minlength=10)/H
        elif p%12==1:
            # Screening takes a suffix so the same next-GS traffic settles it.
            test = a[a['t']>=(p+1)*H-seconds]
        elif p%12==2:
            tail = a[:a['t'].searchsorted(p*H+TAPE_PREFIX)]
            joined = np.concatenate((test,tail))
            rows = np.zeros(len(joined),ARR)
            for key in joined.dtype.names:
                rows[key] = joined[key]
            rows['t'] -= (p-1)*H
            rows['id'] = np.arange(len(rows))
            if continuation is not None:
                # Preserve the exact historical prefix. Admit more genuine traffic
                # only if the original cohort still has work at the end of the tail.
                remaining = a[len(tail):]
                extra = np.zeros(len(remaining), ARR)
                for key in remaining.dtype.names:
                    extra[key] = remaining[key]
                extra['t'] -= (p-1)*H
                extra['id'] = np.arange(len(rows),len(rows)+len(extra))
                continuation.append(extra)
            rates = np.bincount(test['svc'],minlength=10)/seconds
            plan.append(dict(day=p//12, seconds=seconds, n=len(test),
                             requested=float(rates@work/sum(E['cpu'])),
                             prior_rps=prev.tolist(),
                             observed_rps=rates.tolist(),
                             pilot_sha=sha256(pilot.tobytes()).hexdigest()))
            digest.update(rows.tobytes())
            windows.append((pilot, rows, len(test), prev))
    return windows,digest.hexdigest(),plan



def rotate_equivalent_sites(x):
    """Move whole site contents to the same capacity class in the next region."""
    spec = np.column_stack((E['cpu'],NODE))
    destinations = []
    for j,row in enumerate(spec):
        region = np.arange(32)//8 == (j//8+1)%4
        dest, = np.flatnonzero(region & (spec==row).all(1))
        destinations.append(dest)
    if len(set(destinations)) != 32:
        raise ValueError('Host mapping is not a permutation')
    y = np.empty_like(x)
    y[:,destinations] = x
    validate(y,False)
    return y


def window_study(lib, folder, out, *, nodes=NODE, stratified=False, joint=None, prepared=None,
                 regional_seeds=REGIONAL_SEEDS,match=False):
    out.mkdir(exist_ok=True)
    seconds = 120 if joint=='screen' else H
    seeds = (2401,2402,2403) if joint=='holdout' else SEEDS
    if joint=='regional':
        seeds = regional_seeds
    for seed in seeds:
        if prepared is not None:
            windows,digest,plan = prepared[seed]
            plan = [dict(p) for p in plan]
        elif joint:
            windows,digest,plan = joint_windows(seed,seconds)
        elif stratified:
            windows, digest, plan = history_windows(folder,seed)
        else:
            windows, digest = load_windows(folder, seed)
            plan = []
        pressure = [v['prior_rps'] for v in plan] if match else None
        fixed, full, staged = forecast_layouts(lib, windows, nodes, joint=bool(joint),pressure=pressure)
        if match:
            for x,p in zip(staged,plan):
                p.update(service_capacity(lib,x,p))
        np.savez(out/f'layouts-{seed}.npz', SS=fixed, FD=full, SD=staged)
        arms = {'SS':[fixed]*len(DAYS), 'FD':full}
        arms.update({f'keep{d}':[x]*len(DAYS) for d,x in zip(DAYS,staged)})
        scores = {}
        for name, masks in arms.items():
            for x in masks:
                validate(x, name=='FD', nodes)
            scores[name] = [replay_window(lib,w,x,seconds,regional=joint=='regional')
                            for w,x in zip(windows,masks)]
        totals = {k:aggregate(v) for k,v in scores.items()}
        static = min((k for k in totals if k!='FD'), key=lambda k:totals[k]['capped'])
        scores['SD'] = [scores[f'keep{d}'][j] for j,d in enumerate(DAYS)]
        scores['offline'] = [min(g, key=lambda z:z['capped']) for g in zip(*scores.values())]
        totals.update({k:aggregate(scores[k]) for k in ('SD','offline')})
        if joint=='holdout':
            shifted = [rotate_equivalent_sites(x) for x in staged]
            scores['shifted'] = [replay_window(lib,w,x) for w,x in zip(windows,shifted)]
            totals['shifted'] = aggregate(scores['shifted'])
        result = dict(seed=seed, trace=digest, scores=scores, totals=totals, strongest_fixed=static,
                      node_capacity=nodes.tolist(), planning=plan)
        (out/f'windows-{seed}.json').write_text(json.dumps(result,indent=2))
        print(seed, static, {k:round(totals[k]['capped'],2) for k in (static,'FD','SD','offline')},flush=True)
    if joint:
        cohorts, by_seed = {}, {}
        for seed in seeds:
            record = json.loads((out/f'windows-{seed}.json').read_text())
            info, arms = value_summary(record['scores'])
            if 'shifted' in record['scores']:
                arms['shifted'] = record['scores']['shifted']
            by_seed[seed] = info
            for arm,rows in arms.items():
                cohorts.setdefault(arm,[]).extend(rows)
        metrics = {k:aggregate(v) for k,v in cohorts.items()}
        for k,v in cohorts.items():
            crossed = sum(g['crossed'] for g in v)
            done = sum(g['completed'] for g in v)
            components = {p:sum(g[p]*g['completed'] for g in v)/done
                          for p in ('wireless','first','between','cpu')}
            metrics[k].update(components=components, crossed=crossed/done,
                              conditional_between=components['between']*done/crossed if crossed else None)
        (out/'aggregate.json').write_text(json.dumps(dict(seconds=seconds,
                         seeds=by_seed,metrics=metrics),indent=2))
        print(json.dumps(metrics),flush=True)


def scheduling_study(folder, out, layouts, frozen=None):
    """Locked layout. One original StrictS update/GS, then no test-time updates."""
    import torch
    from copy import deepcopy
    from agents.scheduling.policy import StrictS
    from simulation.demand import EvolvingDemand
    from simulation.environment import Runner, LIB, Arrival
    from simulation.topology import STAGE_SERVICE, WORK

    def admit(runner, a):
        if a.dtype != ARR or not a.flags.c_contiguous or C.sizeof(Arrival) != ARR.itemsize:
            raise ValueError('Invalid native arrival layout')
        check(LIB.fast_add_arrivals(runner.handle, a.ctypes.data_as(C.POINTER(Arrival)), len(a)))
        runner.allocated_arrivals += len(a)

    def verify(runner):
        if runner.verify()['code']:
            raise RuntimeError('Physical conservation failure')

    torch.set_num_threads(1)
    windows = {s:load_windows(folder,s) for s in SEEDS[:2]}
    with np.load(layouts, allow_pickle=False) as f:
        x = f['SS']
    validate(x,False)
    seed = 13
    agent = StrictS(seed)
    initial_model = deepcopy(agent.online)
    model = EvolvingDemand(1404)
    report = dict(model_seed=seed, demand=1404, layout_sha=sha256(x.tobytes()).hexdigest(),
                  training=[], evaluation={})
    path = out/'scheduler.json'
    if frozen:
        saved = json.loads((frozen/'scheduler.json').read_text())
        if (any(saved[k] != report[k] for k in ('layout_sha','model_seed','demand'))
                or saved['training'][-1]['total_S_updates'] != 4):
            raise ValueError('Incompatible scheduler study')
        weights = torch.load(frozen/'S.pt',map_location='cpu',weights_only=True)
        initial_model.load_state_dict(weights['initial'])
        agent.online.load_state_dict(weights['updated'])
        report.update(training=saved['training'], frozen_sha=sha256((frozen/'S.pt').read_bytes()).hexdigest())
    else:
        learn_scheduler(agent,model,x,seed,admit,verify,report,path)
        torch.save(dict(initial=initial_model.state_dict(), updated=agent.online.state_dict()),out/'S.pt')
    for s,(data,digest) in windows.items():
        _,rows,n,rates = data[0]
        scores = report['evaluation'][s] = dict(trace=digest)
        for name,network in [('deterministic',None), ('raw',initial_model),
                             ('initial',initial_model), ('updated',agent.online)]:
            if frozen and s == SEEDS[0] and name == 'deterministic':
                # Identical fixed mask and arrivals already scored by window_study.
                prior = json.loads((layouts.parent/f'windows-{s}.json').read_text())
                if prior['trace'] != digest or layouts.name != f'layouts-{s}.npz':
                    raise ValueError('Cannot reuse unmatched deterministic result')
                g = prior['scores']['SS'][0]
                scores[name] = dict(arrived=n,completed=g['completed'],timed_out=g['timeout'],
                                    mean=g['mean'],capped=g['capped'],pending=0)
                continue
            runner = Runner()
            try:
                runner.set_layout(x)
                if network is not None:
                    runner.set_native_s24(network,0.,seed+711,resource_q_prior=name!='raw')
                    runner.set_stage_collection(False)
                runner.set_stage_work_rates(rates[STAGE_SERVICE]*WORK)
                admit(runner,rows[:n])
                runner.advance(H)
                admit(runner,rows[n:])
                runner.advance(H+TAPE_PREFIX)
                while runner.macro(0)['pending']:
                    runner.advance(runner.time+1.)
                verify(runner)
                g = runner.macro(0)
                if g['pending'] or g['arrived'] != n:
                    raise ValueError('Unsettled test cohort')
                total = runner.macro_detail(0)[2]*1000
                g.update(mean=total/n, capped=total/n)
                scores[name] = g
                print('S',s,name,g['mean'],g['capped'],flush=True)
                path.write_text(json.dumps(report,indent=2))
            finally:
                runner.close()


def learn_scheduler(agent,model,x,seed,admit,verify,report,path):
    from simulation.environment import Runner
    from simulation.topology import STAGE_SERVICE, WORK
    from training.trainer import original_p6_s_epsilon
    runner = Runner()
    try:
        runner.set_layout(x)
        cursor = 0
        for p in range(4):
            runner.set_native_s24(agent.online, original_p6_s_epsilon(p), seed+711 if not p else 0,
                                  resource_q_prior=True)
            runner.set_training_clock(agent.version,p)
            rates = model.node_demand(p*H,(p+1)*H).sum(0)
            runner.set_stage_work_rates(rates[STAGE_SERVICE]*WORK)
            a = model.read(p*H,(p+1)*H)
            rows = np.zeros(len(a),ARR)
            for key in a.dtype.names:
                rows[key] = a[key]
            rows['id'] = np.arange(cursor,cursor+len(rows))
            cursor += len(rows)
            admit(runner,rows)
            runner.advance((p+1)*H)
            verify(runner)
            receipt = agent.advance_macro(runner,p)
            report['training'].append(receipt)
            model.advance()
            path.write_text(json.dumps(report,indent=2))
            print('S',p,len(rows),agent.updates,flush=True)
    finally:
        runner.close()
    if agent.updates != 4:
        raise RuntimeError('Unexpected S updates')



def value_summary(scores):
    """Separate candidate quality, changing service mix and within-service effects."""
    fixed = {k:v for k,v in scores.items() if k=='SS' or k.startswith(('keep','old'))}
    best = min(fixed,key=lambda k:aggregate(fixed[k])['capped'])
    chosen = [min(fixed, key=lambda k:fixed[k][j]['capped']) for j in range(len(DAYS))]
    oracle = [fixed[k][j] for j,k in enumerate(chosen)]
    groups = dict(static=fixed[best],planned=scores['SD'],whole=scores['FD'],oracle=oracle)
    # Per-request service costs averaged with the true service-specific window weights.
    def costs(rows):
        return np.array([[s['completed_ms'] for s in g['services']] for g in rows])
    counts = np.array([[s['n'] for s in g['services']] for g in fixed[best]])
    n = counts.sum(1)
    mix = counts/n[:,None]
    global_mix = counts.sum(0)/n.sum()
    decomposition = []
    for j,k in enumerate(chosen):
        diff = costs(fixed[best])-costs(fixed[k])
        service = np.divide(diff.sum(0),counts.sum(0),out=np.zeros(10),where=counts.sum(0)>0)
        baseline = global_mix@service
        change = (mix[j]-global_mix)@service
        gain = diff[j].sum()/n[j]
        decomposition.append([baseline,change,gain-baseline-change])
    parts = np.average(decomposition,axis=0,weights=n)
    totals = {k:aggregate(v) for k,v in groups.items()}
    gain = totals['static']['capped']-totals['oracle']['capped']
    if not np.isclose(parts.sum(),gain,atol=1.e-8) or max(z[0] for z in decomposition)>1.e-8:
        raise ValueError('Static challenge or decomposition inconsistent')
    return dict(best=best, winners=chosen, totals=totals, components=parts.tolist(),
                per_window=decomposition, per_service=(costs(groups['static']).sum(0)/n.sum()).tolist()),groups


def fast_node_diagnostic(counts, nodes):
    """Relaxed CPU-only calculation; not a bound on physical redeployment gains.

    Assume one available 10 CU/s replica of each stage, and a single optional
    20 CU/s copy. Pool fast-site RAM, screen individual fit only, and ignore
    queues and links. The DP maximizes accumulated milliseconds saved.
    """
    cpu = np.asarray(E['cpu'])
    fast = nodes[cpu==20]
    fits = (STAGE[:,None,:]<=fast).all(2).any(1)
    owners = np.empty(28,dtype=int)
    for s,chain in enumerate(CHAINS):
        owners[chain] = s
    ram = STAGE[:,0].astype(int)
    if not np.array_equal(ram,STAGE[:,0]):
        raise ValueError('DP requires integer GiB')
    def savings(freq):
        gain = freq[owners]*np.array(S['work'])*1000*(1/10-1/20)
        values = np.zeros(int(fast[:,0].sum())+1)
        for i in np.flatnonzero(fits):
            m = ram[i]
            values[m:] = np.maximum(values[m:],values[:-m]+gain[i])
        return values[-1]
    freq = counts.sum(1)
    work = np.array([sum(S['work'][i] for i in chain) for chain in CHAINS])
    shares = counts/counts.sum((1,2))[:,None,None]
    return dict(static_ms=savings(freq.sum(0))/freq.sum(),
                adaptive_ms=sum(map(savings,freq))/freq.sum(),
                cpu=(freq@work/H/cpu.sum()).tolist(),
                tv_from_first=(abs(shares-shares[:1]).sum((1,2))/2).tolist(),
                service_tv_from_first=(abs(shares.sum(1)-shares[:1].sum(1)).sum(1)/2).tolist())



def deployment_report(old, paired):
    records = {}
    for label,folder in [('original',old/'windows'),('baseline',paired/'baseline'),('swap',paired/'swap')]:
        rows, cohorts = {}, {}
        for seed in SEEDS:
            result = json.loads((folder/f'windows-{seed}.json').read_text())
            prior = json.loads((old/'windows'/f'windows-{seed}.json').read_text())
            if prior['trace']!=result['trace']:
                raise ValueError('Cannot compare unmatched requests')
            scores = result['scores']
            info, groups = value_summary(scores)
            if label=='baseline':
                enlarged = {**scores,**{'old'+k:v for k,v in prior['scores'].items()
                                       if k=='SS' or k.startswith('keep')}}
                info['including_old'] = value_summary(enlarged)[0]
            if label!='original':
                load = np.array([g['offered'] for g in groups['static']])
                info['max_cpu'] = load[:,:32].max(1).tolist()
                info['max_link'] = load[:,32:136].max(1).tolist()
                info['traffic'] = result['planning']
                with np.load(folder/f'layouts-{seed}.npz') as f:
                    name = info['best']
                    x = f['SS'] if name=='SS' else f['SD'][DAYS.index(int(name[4:]))]
                    nodes = np.array(result['node_capacity'])
                    info['replicas'] = int(x.sum())
                    info['storage'] = ((x.T@STAGE).sum(0)/nodes.sum(0)).tolist()
                    info['fast_ram_used'] = (x.T@STAGE)[np.array(E['cpu'])==20,0].tolist()
                    info['fast_offered'] = load[:,:32][:,np.array(E['cpu'])==20].mean(1).tolist()
                with np.load(old/'traces'/f'trace-{seed}.npz') as f:
                    info['relaxed'] = fast_node_diagnostic(f['counts'][np.array(DAYS)*12+1],nodes)
            rows[seed] = info
            for k,v in groups.items():
                cohorts.setdefault(k,[]).extend(v)
        totals = {k:aggregate(v) for k,v in cohorts.items()}
        weights = [r['totals']['static']['arrivals'] for r in rows.values()]
        parts = np.average([r['components'] for r in rows.values()],axis=0,weights=weights)
        for key,v in cohorts.items():
            totals[key]['parts_ms'] = {k:float(np.average([g[k] for g in v],
                                      weights=[g['completed'] for g in v]))
                                      for k in ('wireless','first','between','cpu')}
        records[label] = dict(totals=totals,seeds=rows,components=parts.tolist())
    return records



def communication_study(lib, reference, out):
    """Paired volume sensitivity on discovery data only. No layout search."""
    original = subprocess.check_output(['git','show','c5704b12:configs/services.yaml'])
    original = json.loads(original)
    first = [c[0] for c in CHAINS]
    ratio = np.array(S['input'])/original['input']
    scale = float(ratio[1])
    expected = np.full(28,scale)
    expected[first] = 1.
    if (dict(original,input=S['input'])!=S or scale not in (.5,1.,2.)
            or not np.allclose(ratio,expected,rtol=0,atol=1e-12)):
        raise ValueError('Only the intermediate payload may differ')
    scores = {'planned':[], 'shifted':[]}
    sources = {}
    for seed in SEEDS:
        windows,digest,_ = joint_windows(seed,120)
        ref = json.loads((reference/f'windows-{seed}.json').read_text())
        if digest!=ref['trace']:
            raise ValueError('Development requests changed')
        masks = reference/f'layouts-{seed}.npz'
        sources[seed] = dict(trace=digest, layouts=sha256(masks.read_bytes()).hexdigest())
        with np.load(masks,allow_pickle=False) as f:
            for j,(x,w) in enumerate(zip(f['SD'],windows,strict=True)):
                validate(x,False)
                for name,layout in [('planned',x),('shifted',rotate_equivalent_sites(x))]:
                    g = replay_window(lib,w,layout,120)
                    if scale==1 and name=='planned' and abs(g['capped']-ref['scores']['SD'][j]['capped'])>1e-7:
                        raise ValueError('Control replay differs from C')
                    scores[name].append(g)
    metrics = {k:aggregate(v) for k,v in scores.items()}
    for k,v in scores.items():
        n = sum(g['completed'] for g in v)
        crossed = sum(g['crossed'] for g in v)
        ms = sum(g['completed']*g['between'] for g in v)
        metrics[k].update(between=ms/n,crossed=crossed/n,
                          conditional_ms=ms/crossed if crossed else None)
    result = dict(scale=scale, sources=sources, metrics=metrics, scores=scores)
    (out/'volume.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(metrics))



def regional_nodes(ram, ssd):
    nodes = NODE.copy()
    cpu = np.asarray(E['cpu'])
    for region in np.arange(32).reshape(4,8):
        a, = region[cpu[region]==13]
        b, = region[(cpu[region]==6) & (NODE[region,0]>32)]
        for k,swap in enumerate((ram,ssd)):
            if swap:
                nodes[[a,b],k] = NODE[[b,a],k]
    return nodes


def regional_screen(lib, out):
    prepared = {s:joint_windows(s,120) for s in SEEDS}
    results = {}
    for ram,ssd in product(range(2),repeat=2):
        key = f'ram{ram}-ssd{ssd}'
        folder = out/key
        window_study(lib,None,folder,nodes=regional_nodes(ram,ssd),
                     joint='screen',prepared=prepared)
        results[key] = json.loads((folder/'aggregate.json').read_text())['metrics']['planned']
    eligible = [k for k,v in results.items() if v['mean']<=400]
    selected = min(eligible or results,key=lambda k:results[k]['capped'])
    interaction = sum((-1)**(r+s)*results[f'ram{r}-ssd{s}']['capped']
                      for r,s in product(range(2),repeat=2))
    (out/'screen.json').write_text(json.dumps(dict(results=results,eligible=eligible,
        selected=selected,interaction_ms=interaction),indent=2))


def signed_runs(delta):
    """Contiguous paired sample signs, in GS units. Zero separates runs."""
    from itertools import groupby
    return [int(sign)*sum(1 for _ in g) for sign,g in groupby(np.sign(delta)) if sign]


def regional_persistence(lib, out, seeds=REGIONAL_SEEDS):
    from simulation.demand import EvolvingDemand
    for seed in seeds:
        model = EvolvingDemand(seed)
        with np.load(out/f'layouts-{seed}.npz') as f:
            layouts = f['SD'][[0,DAYS.index(3)]]
        work = np.array([sum(S['work'][k] for k in chain) for chain in CHAINS])
        counts, cohorts, stages = [], [], []
        digest = sha256()
        for p in range(97):
            a = model.read(p*H,(p+1)*H)
            model.advance()
            if p<96:
                counts.append(np.bincount(10*(a['src']//8)+a['svc'],minlength=40).reshape(4,10))
            if p>=2:
                tail = a[:a['t'].searchsorted(p*H+TAPE_PREFIX)]
                rows = np.zeros(len(test)+len(tail),ARR)
                for key in a.dtype.names:
                    rows[key][:len(test)] = test[key]
                    rows[key][len(test):] = tail[key]
                rows['t'] -= (p-1)*H
                rows['id'] = np.arange(len(rows))
                digest.update(rows.tobytes())
                pair = [replay_window(lib,(None,rows,len(test),None),x,60,regional=True)
                        for x in layouts]
                cohorts.append([g['cohort'] for g in pair])
                stages.append([g['stage'] for g in pair])
            test = a[a['t']>=(p+1)*H-60].copy()
        # cohort = arrivals, timeouts, all-request ms. stage = completions,
        # CPU ms, incoming wired ms, nonlocal execution count, idle CPU ms.
        c = np.array(cohorts)
        if not np.array_equal(c[:,0,:,:,0],c[:,1,:,:,0]):
            raise ValueError('Unpaired regional arrivals')
        regional = c.sum(axis=3)
        totals = np.concatenate((regional,regional.sum(axis=2,keepdims=True)),axis=2)
        if np.any(totals[:,:,:,0]==0):
            raise ValueError('Empty regional sample')
        ms = totals[:,:,:,2]/totals[:,:,:,0]
        delta = ms[:,0]-ms[:,1]
        requested = np.asarray(counts)@work/H
        np.savez_compressed(out/f'regions-{seed}.npz',counts=counts,cohorts=c,stages=stages,
                            requested_cu_s=requested,old_minus_later_ms=delta)
        info = dict(trace=digest.hexdigest(),seed=seed,mean=float(requested.sum(1).mean()/sum(E['cpu'])),
                    before=[signed_runs(d) for d in delta[:36].T],
                    after=[signed_runs(d) for d in delta[36:].T])
        (out/f'regions-{seed}.json').write_text(json.dumps(info,indent=2))
        print(seed,'8-day offered fraction',info['mean'],flush=True)


def cpu_bound(x, demand, cpu):
    """Maximize work(K)/capacity(hosts(K)) via parametric min-cut."""
    import networkx as nx
    graph = nx.DiGraph()
    n = len(demand)
    # Integer residual capacities avoid floating-point ties in minimum_cut.
    units = [int(round(v*1e9)) for v in demand]
    total = sum(units)
    for k,r in enumerate(units):
        graph.add_edge('s',k,capacity=r)
        for j in np.flatnonzero(x[k]):
            graph.add_edge(k,n+int(j),capacity=total+1)
    subset = np.arange(n)
    while True:
        mask = x[subset].any(0)
        ratio = demand[subset].sum()/cpu[mask].sum()
        for j,f in enumerate(cpu):
            graph.add_edge(n+j,'t',capacity=int(round(ratio*f*1e9)))
        cut,(side,_) = nx.minimum_cut(graph,'s','t')
        if total-cut<=n+len(cpu):
            return dict(ratio=float(ratio),stages=subset.tolist(),hosts=np.flatnonzero(mask).tolist())
        subset = np.array([k for k in range(n) if k in side])


def overloaded_intervals(x, intervals, owner, work, cpu, seconds):
    """Count intervals whose new work exceeds capacity. Backlog can clear later."""
    ratios = [cpu_bound(x,counts[owner]*work/seconds,cpu)['ratio'] for counts in intervals]
    return dict(intervals=sum(int(r>1.+1.e-8) for r in ratios),peak_ratio=max(ratios))


def flow_bound(x,rates,tables):
    """Offline fluid lower bound at fixed placement. No feedback to a policy."""
    from scipy.optimize import linprog
    from scipy.sparse import coo_matrix
    # Row 0..319 represents source + service. Later rows are (stage, host).
    # An edge routes part of a service to one host of the next stage.
    validate(x,False)
    rhs = np.zeros(320+28*32)
    rhs[:320] = rates.ravel()
    balance,resources = [],[]
    columns = 0
    for s,chain in enumerate(CHAINS):
        for j,k in enumerate(chain):
            origins = range(32) if not j else np.flatnonzero(x[chain[j-1]])
            hosts = np.flatnonzero(x[k])
            for a in origins:
                row = 10*a+s if not j else 320+32*chain[j-1]+a
                for b in hosts:
                    balance.append((row,columns,1.))
                    if j+1<len(chain):
                        balance.append((320+32*k+b,columns,-1.))
                    resources.append((b,columns,S['work'][k]/E['cpu'][b]))
                    if not j:
                        resources.append((136+a,columns,S['input'][k]/E['ap_mbps']))
                    length = tables['ROUTE_L'][a][b]
                    for e in tables['ROUTE'][a][b][:length]:
                        resources.append((32+e,columns,S['input'][k]/tables['BANDWIDTH'][e]))
                    columns += 1
    resources.extend((i,columns,-1.) for i in range(168))

    def matrix(entries,rows):
        r,c,v = zip(*entries)
        return coo_matrix((v,(r,c)),shape=(rows,columns+1)).tocsr()

    peak = np.zeros(columns+1)
    peak[-1] = 1.
    result = linprog(peak,A_ub=matrix(resources,168),b_ub=np.zeros(168),
                     A_eq=matrix(balance,len(rhs)),b_eq=rhs,method='highs')
    if not result.success:
        raise ValueError(result.message)
    return float(result.fun)


def paired_resource_report(folder,prior):
    """Replay arrival generation only. Compare the same 15 cohorts on both layouts."""
    tables = validate_configuration()['effective_configuration']['compiled_tables']
    records = []
    for seed in BALANCED_SEEDS:
        old = json.loads((prior/f'windows-{seed}.json').read_text())
        new = json.loads((folder/f'recheck-{seed}.json').read_text())
        windows,digest,_ = joint_windows(seed,H)
        if digest!=old['trace'] or digest!=new['trace']:
            raise ValueError('Unmatched cohorts')
        for name,path,groups in [('prior',prior/f'layouts-{seed}.npz',old['scores']['SD']),
                                 ('current',folder/f'recheck-{seed}.npz',new['scores'])]:
            with np.load(path) as f:
                layouts = f['SD']
            for day,x,g,(_,rows,count,_) in zip(DAYS,layouts,groups,windows,strict=True):
                cells = rows['src'][:count]*10+rows['svc'][:count]
                rates = np.bincount(cells,minlength=320).reshape(32,10)/H
                used = x.T@STAGE
                colocated = sum(bool((x[k]&x[h]).any()) for chain in CHAINS
                                for k,h in zip(chain,chain[1:]))
                s5 = g['services'][5]
                records.append(dict(seed=seed,day=day,arm=name,arrivals=count,missed=g['timeout'],
                    s5_missed=s5['timeout'],s5_count=s5['n'],s5_supply=float(x[15]@E['cpu']),
                    s5_required=rates[:,5].sum()*S['work'][15],
                    joint_peak=flow_bound(x,rates,tables),replicas=int(x.sum()),
                    ram=used[:,0].sum(),ssd=used[:,1].sum(),colocated=colocated,
                    completed=g['completed'],between_ms=g['between'],first_ms=g['first'],
                    crossed=g['crossed'],cpu_ms=g['cpu'],max_link=max(g['offered'][32:136])))
    return records


def regional_report(folder,seeds=REGIONAL_SEEDS):
    """Post hoc capacity bounds. No changes to the layouts or dispatch."""
    tables = validate_configuration()['effective_configuration']['compiled_tables']
    cpu,work = np.asarray(E['cpu']),np.asarray(S['work'])
    owner = np.empty(len(work),int)
    for s,chain in enumerate(CHAINS):
        owner[chain] = s
    records = []
    for seed in seeds:
        src = json.loads((folder/f'windows-{seed}.json').read_text())
        windows,digest,_ = joint_windows(seed,H)
        if digest!=src['trace']:
            raise ValueError('Analysis did not recover physical arrivals')
        intervals,access = [],[]
        for _,rows,count,_ in windows:
            cells = rows['src'][:count]*10+rows['svc'][:count]
            access.append(np.bincount(cells,minlength=320).reshape(32,10)/H)
            bins = (rows['t'][:count]//120).astype(int)
            intervals.append(np.bincount(bins*10+rows['svc'][:count],
                                         minlength=H//120*10).reshape(-1,10))
        del windows
        with np.load(folder/f'layouts-{seed}.npz') as f:
            name = src['strongest_fixed']
            fixed = f['SS'] if name=='SS' else f['SD'][DAYS.index(int(name[4:]))]
            arms = dict(FD=f['FD'],SD=f['SD'],static=[fixed]*len(DAYS))
        nodes = np.array(src['node_capacity'])
        for arm,layouts in arms.items():
            for day,x,g in zip(DAYS,layouts,src['scores'][name if arm=='static' else arm]):
                cohort = np.array(g['cohort'])
                totals = cohort.sum(0)
                required = totals[owner,0]*work/H
                delivered = (totals[owner,0]-totals[owner,1])*work/H
                short = overloaded_intervals(x,intervals[DAYS.index(day)],owner,work,cpu,120)
                load = np.array(g['offered'])
                used = x.T@STAGE
                # bit 0 = RAM shortage, bit 1 = SSD shortage. Exclude existing copies.
                blocked = (nodes-used+1e-7<STAGE[:,None,:]) @ np.array([1,2])
                reasons = np.stack([((blocked==b)&(x==0)).sum(1) for b in range(4)],axis=1)
                bound = cpu_bound(x,required,cpu)
                joint_peak = flow_bound(x,access[DAYS.index(day)],tables)
                if joint_peak+1.e-6<bound['ratio']:
                    raise ValueError('Joint load below CPU lower bound')
                records.append(dict(seed=seed,day=day,arm=arm,capped=g['capped'],
                    n=g['arrivals'],short=short,missed=g['timeout'],
                    timeout=g['timeout']/g['arrivals'],requested=required.sum()/cpu.sum(),
                    submitted=load[:32]@cpu/cpu.sum(),delivered=delivered.sum()/cpu.sum(),
                    bound=bound,joint_peak=joint_peak,used_fraction=(used.sum(0)/nodes.sum(0)).tolist(),
                    replicas=x.sum(1).tolist(),absent=reasons.tolist(),max_cpu=load[:32].max(),
                    max_link=load[32:136].max()))
    return records


def persistence_report(folder,seed):
    """Positive milliseconds mean the day-3 layout helped."""
    with np.load(folder/f'regions-{seed}.npz') as f:
        c = f['cohorts']
        stage = f['stages']
        regional_cpu = f['requested_cu_s']
        delta = f['old_minus_later_ms']
    info = json.loads((folder/f'regions-{seed}.json').read_text())
    periods = {}
    for name,start,end in [('early',1,12),('late',84,95),('available',37,95)]:
        sl = slice(start-1,end)
        groups = c[sl].sum(0)
        times = stage[sl].sum(0)
        rows = []
        for r in range(5):
            a = groups[:,r] if r<4 else groups.sum(1)
            b = times[:,r] if r<4 else times.sum(1)
            n = a[0,:,0].sum()
            gain = (a[0,:,2]-a[1,:,2])/n
            contributions = (b[0]-b[1])/n
            runs = signed_runs(delta[sl,r])
            rows.append(dict(ms=gain.sum(),per_service=gain.tolist(),
                cpu_ms=contributions[:,1].tolist(),wired_ms=contributions[:,2].tolist(),
                remote=(b[:,:,3].sum(1)/b[:,:,0].sum(1)).tolist(),
                positive=int((delta[sl,r]>0).sum()),runs=runs,
                requested_cu_s=regional_cpu[start:end+1].mean(0)[r] if r<4
                              else regional_cpu[start:end+1].sum(1).mean()))
        periods[name] = rows
    return dict(seed=seed,mean=info['mean'],periods=periods,
                peak=regional_cpu.sum(1).max()/sum(E['cpu']))


def continuous_check(lib,out):
    """Two live engines share the same source. No drain between decisions."""
    from simulation.demand import EvolvingDemand
    seed = BALANCED_SEEDS[0]
    model = EvolvingDemand(seed)
    with np.load(out/f'layouts-{seed}.npz') as f:
        first = f['SD'][0].copy()
    rng = np.random.default_rng(8000+seed)
    warm = model.read(0,H)
    model.advance()
    pilot = stratified_pilot(warm,rng,block=40)
    src = json.loads((out/f'windows-{seed}.json').read_text())
    if sha256(pilot.tobytes()).hexdigest()!=src['planning'][0]['pilot_sha']:
        raise ValueError('First decision history mismatch')
    del warm
    digest = sha256()
    engines = {name:lib.fast_create(0) for name in ('keep','change')}
    counts = []
    report = {name:dict(pending=[],cohorts=[]) for name in engines}
    dtype = np.dtype([('arrived','i4'),('completed','i4'),('missed','i4'),
                      ('pending','i4'),('penalty','d')],align=True)

    def read(engine,j):
        row = np.zeros(1,dtype=dtype)
        check(lib.fast_score(engine,j,row.ctypes.data))
        return row[0]

    try:
        for engine in engines.values():
            if not engine:
                raise MemoryError()
            check(lib.fast_use_bounded(engine))
            check(lib.fast_set_layout(engine,first.ctypes.data))
        for p in range(1,6):
            end = (p+1)*H if p<5 else p*H+TAPE_PREFIX
            a = model.read(p*H,end)
            if p<5:
                model.advance()
            rows = np.zeros(len(a),ARR)
            for key in a.dtype.names:
                rows[key] = a[key]
            rows['t'] -= H
            rows['id'] = sum(counts)+np.arange(len(a))
            digest.update(rows.tobytes())
            counts.append(len(a))
            for name,engine in engines.items():
                check(lib.fast_add_arrivals(engine,rows.ctypes.data,len(rows)))
                check(lib.fast_advance(engine,end-H))
                if p<5:
                    row = read(engine,p-1)
                    if row['arrived']!=len(rows):
                        raise ValueError('Unassigned boundary arrivals')
                    report[name]['pending'].append(int(row['pending']))
            if p==2:
                history = stratified_pilot(a,rng,block=40)
                _,_,staged = forecast_layouts(lib,[(history,None,0,None)],joint=True)
                check(lib.fast_set_layout(engines['change'],staged[0].ctypes.data))
                np.savez(out/f'continuous-{seed}.npz',first=first,later=staged[0])
        for name,engine in engines.items():
            finish_tape(lib,engine,range(4),4*H+TAPE_PREFIX)
            err = np.empty(2)
            check(lib.fast_verify(engine,err.ctypes.data,err[1:].ctypes.data))
            report[name]['errors'] = err.tolist()
            for j,n in enumerate(counts[:4]):
                row = read(engine,j)
                detail = np.empty(3)
                check(lib.fast_score_detail(engine,j,detail.ctypes.data))
                missed = int(row['missed'])
                if row['pending'] or row['completed']+missed!=n or tuple(detail[:2])!=(n,0):
                    raise ValueError('Unsettled continuous cohort')
                report[name]['cohorts'].append(dict(n=n,missed=missed,
                    mean=1000*detail[2]/n,capped=1000*detail[2]/n))
        if report['keep']['cohorts'][0]!=report['change']['cohorts'][0]:
            raise ValueError('Identical prefix diverged')
        (out/'continuous.json').write_text(json.dumps(dict(seed=seed,trace=digest.hexdigest(),
            arms=report,tail_count=counts[-1]),indent=2))
    finally:
        for engine in engines.values():
            if engine:
                lib.fast_destroy(engine)


def balanced_audit(folder,seeds=BALANCED_SEEDS):
    """Summarize failure concentration and history value without any new simulation."""
    raw = [json.loads((folder/f'windows-{s}.json').read_text()) for s in seeds]
    groups = [g for r in raw for g in r['scores']['SD']]
    stages = sum(np.array(g['stage']) for g in groups).sum(0)
    arms = json.loads((folder/'aggregate.json').read_text())['metrics']
    sd = arms['planned']
    vs_full,vs_static = (1-sd['capped']/arms[k]['capped'] for k in ('whole','static'))
    checks = dict(completion=sd['mean']<=400,
                  communication=.1<=sd['share']<=.3,
                  whole=.1<=vs_full<=.2,static=.15<=vs_static<=.25)
    services = []
    for i,chain in enumerate(CHAINS):
        n = sum(g['services'][i]['n'] for g in groups)
        missed = sum(g['services'][i]['timeout'] for g in groups)
        if not np.all(stages[chain,0]==n-missed):
            raise ValueError('Stage totals do not match the arrival cohort')
        times = np.divide(stages[chain,1:],stages[chain,:1],
                          out=np.zeros((len(chain),4)),where=stages[chain,:1]>0)
        services.append(dict(service=i,n=n,missed=missed,stages=chain,
            cpu_ms=times[:,0].tolist(),wired_ms=times[:,1].tolist(),
            remote=times[:,2].tolist(),idle_ms=times[:,3].tolist()))
    counts = []
    for seed in seeds:
        with np.load(folder/f'regions-{seed}.npz') as f:
            counts.append(f['counts'])
    history = demand_history_audit(np.stack(counts))
    return dict(checks=checks,vs_full=vs_full,vs_static=vs_static,history=history,
                worst_timeout=max(g['timeout']/g['arrivals'] for g in groups),services=services)


def demand_history_audit(counts):
    """Paired errors on days 2-8: previous GS vs the same slot a day ago."""
    work = np.array([sum(S['work'][k] for k in chain) for chain in CHAINS])
    load = counts*work/H
    actual = load[:,12:]
    def error(past):
        return float(np.abs(actual-past).sum()/actual.sum())
    offered = load.sum((2,3))/sum(E['cpu'])
    return dict(previous=error(load[:,11:-1]),daily=error(load[:,:-12]),
                mean=float(offered.mean()),by_seed=offered.mean(1).tolist(),
                maximum=float(offered.max()),minimum=float(offered.min()),
                over_half=int((offered>=.5).sum()),over_capacity=int((offered>=1).sum()))


def balanced_nodes():
    """Reconstruct the three registered hardware alternatives per region."""
    cpu = np.array(E['cpu'])
    a = match_nodes()['original']
    fast = cpu==13
    large = (cpu==6)&(a[:,0]==64)
    a[fast,1],a[large,1] = 11520,8960
    a[cpu==5.5] = 48,2560
    a[cpu==10] = 64,12800
    b = a.copy()
    b[large,1] += 1984
    b[cpu==5.5,1] -= 1280
    b[cpu==10,1] -= 704
    c = b.copy()
    c[cpu==5.5,0] -= 16
    c[cpu==10,0] += 16
    return dict(A=a,B=b,C=c)


def balanced_screen(lib,out):
    samples = {s:joint_windows(s,120) for s in SEEDS}
    scores = {}
    for key,nodes in balanced_nodes().items():
        window_study(lib,None,out/key,nodes=nodes,joint='screen',prepared=samples)
        m = json.loads((out/key/'aggregate.json').read_text())['metrics']
        sd = m['planned']
        gains = [100*(1-sd['capped']/m[k]['capped']) for k in ('whole','static')]
        gap = sum(max(0,lo-g,g-lo-10) for g,lo in zip(gains,(10,15)))
        scores[key] = dict(**sd,gains=gains,gap=gap)
    eligible = [k for k,v in scores.items() if v['mean']<=400 and .1<=v['share']<=.3]
    selected = min(eligible or scores,key=lambda k:(
        scores[k]['gap' if eligible else 'capped'],scores[k]['capped']))
    (out/'selection.json').write_text(json.dumps(dict(selected=selected,
        eligible=eligible,scores=scores),indent=2))


def service_capacity(lib,x,p):
    rates = rate_forecast([p['prior_rps']])
    out = np.empty(10)
    cost = lib.service_bounds(x.ctypes.data,rates.ctypes.data,out.ctypes.data)
    return dict(upper_rps=out.tolist(),shortfall_s=cost)


def match_nodes():
    """The two profiles differ only in where regional RAM and SSD are held."""
    cpu = np.array(E['cpu'])
    old = NODE.copy()
    old[np.isin(cpu,[5.5,6.5])|((cpu==6)&(NODE[:,0]<48))] = 32,1280
    old[(cpu==6)&(NODE[:,0]>=48)] = 64,10944
    old[cpu==8] = 64,11520
    old[cpu==10] = 80,12096
    old[cpu==7.5] = 48,5120
    new = old.copy()
    new[old[:,0]==32] = 40,1024
    new[old[:,0]>=64,0] -= 8
    new[cpu==10,1] -= 256
    new[cpu==7.5,1] += 1024
    return dict(original=old,distributed=new)


def match_screen(lib,out):
    samples = {s:joint_windows(s,120) for s in SEEDS}
    results = {}
    for key,nodes in match_nodes().items():
        window_study(lib,None,out/key,nodes=nodes,joint='screen',prepared=samples,match=True)
        results[key] = json.loads((out/key/'aggregate.json').read_text())['metrics']['planned']
    eligible = [k for k in match_nodes() if results[k]['mean']<=400 and .1<=results[k]['share']<=.3]
    selected = min(eligible or match_nodes(),key=lambda k:results[k]['capped'])
    (out/'selection.json').write_text(json.dumps(dict(selected=selected,
        eligible=eligible,scores=results),indent=2))


def match_recheck(lib,out,prior):
    """Verify old failure cases without using their outcomes to plan."""
    cohorts = []
    for seed in BALANCED_SEEDS:
        windows,digest,plan = joint_windows(seed,H)
        if prior is not None:
            old = json.loads((prior/f'windows-{seed}.json').read_text())
            if old['trace']!=digest:
                raise ValueError('Previous arrivals or tail differ')
        _,_,layouts = forecast_layouts(lib,windows,joint=True,
                                        pressure=[p['prior_rps'] for p in plan])
        np.savez(out/f'recheck-{seed}.npz',SD=layouts)
        scores = []
        for w,x,p in zip(windows,layouts,plan):
            p.update(service_capacity(lib,x,p))
            demand = np.zeros(28)
            for s,chain in enumerate(CHAINS):
                demand[chain] = np.array(S['work'])[chain]*p['observed_rps'][s]
            p['bound'] = cpu_bound(x,demand,np.array(E['cpu']))
            scores.append(replay_window(lib,w,x,regional=True))
        cohorts.extend(scores)
        record = dict(seed=seed,trace=digest,verified=prior is not None,
                      planning=plan,scores=scores,totals=aggregate(scores))
        (out/f'recheck-{seed}.json').write_text(json.dumps(record,indent=2))
        print('recheck',seed,record['totals'],flush=True)
    (out/'recheck.json').write_text(json.dumps(aggregate(cohorts),indent=2))


def match_holdout(lib,out,screen,prior,meta):
    ref = json.loads((screen/'manifest.json').read_text())
    decision = json.loads((screen/'selection.json').read_text())
    key = decision['selected']
    if (ref['study']!='match-screen' or ref['services']!=S or
            any(ref['physical_config'][k]!=E[k] for k in set(E)-{'ram_node','ssd_node'}) or
            not np.array_equal(NODE,match_nodes()[key])):
        raise ValueError('Active environment differs from the screen decision')
    meta.update(study='holdout',days=DAYS,seeds=MATCH_SEEDS,screen_sha=ref['sha'],
                profile=key,numpy=np.__version__,physical_config=E,services=S,
                recheck=BALANCED_SEEDS,reference=str(prior) if prior else None)
    (out/'manifest.json').write_text(json.dumps(meta,indent=2))
    match_recheck(lib,out,prior)
    window_study(lib,None,out,joint='regional',regional_seeds=MATCH_SEEDS,match=True)
    regional_persistence(lib,out,MATCH_SEEDS)


def capacity_choice(peaks):
    """Candidates are already sorted by planning cost. Preserve all feasible ties."""
    if not peaks or not np.isfinite(peaks).all():
        raise ValueError('Missing or nonfinite capacity estimate')
    return min(range(len(peaks)),key=lambda j:max(1.+1.e-7,peaks[j]))


def final_check(lib,out,prior,meta):
    ref = json.loads((prior/'manifest.json').read_text())
    if (ref['sha']!='d0e827f9d9d1a4990b3e3709976ff6fe1a0b3548' or ref['sources']!=meta['sources']
            or ref['physical_config']!=E or ref['services']!=S or tuple(ref['seeds'])!=MATCH_SEEDS):
        raise ValueError('Previous physics or planning version differs')
    tables = validate_configuration()['effective_configuration']['compiled_tables']
    fresh = (6401,6402,6403)
    meta.update(reference=ref['sha'],seeds=MATCH_SEEDS+fresh,physical_config=E,services=S)
    (out/'manifest.json').write_text(json.dumps(meta,indent=2))
    totals = {}
    new_gs = 0
    for seed in MATCH_SEEDS+fresh:
        reuse = seed in MATCH_SEEDS
        access = []
        windows,digest,plan = joint_windows(seed,H,days=DAYS if reuse else (0,),access=access)
        if reuse:
            old = json.loads((prior/f'windows-{seed}.json').read_text())
            with np.load(prior/f'layouts-{seed}.npz') as f:
                layouts = f['SD']
            if digest!=old['trace'] or any(
                    p['pilot_sha']!=q['pilot_sha'] or p['prior_rps']!=q['prior_rps']
                    for p,q in zip(plan,old['planning'],strict=True)):
                raise ValueError('Different traffic or decision history')
        decisions,selected = [],[]
        for j,(w,p,rates) in enumerate(zip(windows,plan,access,strict=True)):
            choices,peaks = [],[]
            if not np.allclose(rates.sum(0),p['prior_rps']):
                raise ValueError('History mismatch')
            if reuse:
                before = layouts[j]
                validate(before,False)
                peaks = [flow_bound(before,rates,tables)]
            if not peaks or peaks[0]>1.+1.e-7:
                candidates = []
                forecast_layouts(lib,[w],joint=True,pressure=[p['prior_rps']],
                                 staged_candidates=candidates)
                choices = candidates[0]
                if reuse and not np.array_equal(choices[0],before):
                    raise ValueError('Search failed to reproduce prior placement')
                before = choices[0]
                peaks = [flow_bound(x,rates,tables) for x in choices]
            index = capacity_choice(peaks)
            after = choices[index] if index else before
            a = old['scores']['SD'][j] if reuse else replay_window(lib,w,before,regional=True)
            b = replay_window(lib,w,after,regional=True) if index else a
            new_gs += int(not reuse)+int(index!=0)
            if a['arrivals']!=w[2] or b['arrivals']!=w[2]:
                raise ValueError('Different arrival cohorts')
            arms = {'old':a,'new':b}
            if reuse:
                arms.update(whole=old['scores']['FD'][j],static=old['scores'][old['strongest_fixed']][j])
            for name,g in arms.items():
                key = ('prior_' if reuse else 'fresh_')+name
                totals.setdefault(key,[]).append(g)
            decisions.append(dict(day=p['day'],prior_peaks=peaks,choice=index,
                                  reused=bool(reuse and not index),old=a,new=b))
            selected.append(after)
        np.savez(out/f'layouts-{seed}.npz',SD=selected)
        result = dict(seed=seed,trace=digest,planning=plan,decisions=decisions)
        (out/f'check-{seed}.json').write_text(json.dumps(result,indent=2))
        print(seed,[g['choice'] for g in decisions],new_gs,flush=True)
        del windows
    report = dict(new_gs=new_gs,metrics={k:aggregate(v) for k,v in totals.items()})
    (out/'summary.json').write_text(json.dumps(report,indent=2))


def _final_physics_identity(manifest, sources):
    """Pin the pre-change ledger and require identical demand, scheduling and physical inputs."""
    archived = manifest['sources']
    changed = {'configs/training.yaml', 'simulation/native/configuration.py',
               'simulation/native/contract.json', 'simulation/native/native_exact.cpp',
               'training/checkpoint.py', 'training/evaluation.py'}
    return (manifest['sha']=='b667af9c9e1e7d6ff63430731e0eb7d3e9479297'
            and sha256(json.dumps(archived,sort_keys=True).encode()).hexdigest()
            == 'e7b3276cda563c753171a2aa7deb86d675c47e222544dfd1419cfc85643a4f17'
            and manifest['physical_config']==E and manifest['services']==S
            and sources.keys()==archived.keys()
            and all(sources[k]==archived[k] for k in archived.keys()-changed))


def _deployment_scores(g):
    """Read-only verifier for FINAL_PHYSICS_20261214, including its retired native score."""
    n, t = g['arrivals'], g['timeout']
    if not 0 <= t < n or n-t != g['completed']:
        raise ValueError('Unsettled or invalid cohort')
    done = sum(s['completed_ms'] for s in g['services'])
    if sum(s['n'] for s in g['services']) != n or sum(s['timeout'] for s in g['services']) != t:
        raise ValueError('Service totals differ')
    capped = (done + 1500*t)/n
    native = capped + 10000*t/n  # archival surcharge only, never used for new scores
    np.testing.assert_allclose([done/(n-t),capped,native],
                               [g['mean'],g['capped'],g['native']],rtol=1e-8,atol=1e-6)
    return dict(n=n, timeout=t, completed_ms=done/(n-t), capped_ms=capped, native_ms=native)


def observe_latency(lib, out, source, meta):
    """One isolated 7200 s cohort. Continue real background traffic until settlement."""
    import csv
    from simulation.reward import holding_cost, system_reward

    seed = 6401
    prior = json.loads((source/'manifest.json').read_bytes())
    ledger = (source/'check-6401.json').read_bytes()
    record = json.loads(ledger)
    # Original seed and deployment, explicitly different intensity and CPU law.
    expected = dict(prior['physical_config'])
    expected.pop('deadline_seconds')
    expected.pop('scoring_tail_seconds')
    expected.update(cpu_allocation='finish_pf',settlement='until_completion',
                    evolving=dict(expected['evolving'],arrival_intensity_multiplier=.90))
    if (prior['sha']!='b667af9c9e1e7d6ff63430731e0eb7d3e9479297' or expected!=E
            or prior['services']!=S or record['seed']!=seed
            or record['trace']!='908b289507b077f7737d35ac98a3cabcbdb3f2e8e87d1e049c9900ebffbaa0b2'):
        raise ValueError('Unexpected reference experiment')
    reference = RESULTS/'LATENCY_OBSERVATION_20261214/observe01'
    old = json.loads((reference/'observation.json').read_bytes())
    original = json.loads((reference/'manifest.json').read_bytes())
    with np.load(source/'layouts-6401.npz',allow_pickle=False) as f:
        x = f['SD'][0]
    validate(x,False)
    matrix_sha = sha256(x.tobytes()).hexdigest()
    if matrix_sha != 'e5d088c1a9367211f907f46bbe8c922588b3480e4dd356926a62317bcea6a51e':
        raise ValueError('Wrong reference deployment')
    if (original['matrix_sha256']!=matrix_sha or original['trace']!=record['trace']
            or original['sha']!='38ed9b642b2ca85e7662ef9dc8fbbe62fe442b6b'
            or old['completed']!=record['decisions'][0]['new']['arrivals']):
        raise ValueError('Mismatched completion reference')
    following = []
    windows,digest,plan = joint_windows(seed,H,days=(0,),continuation=following)
    _,rows,n,_ = windows[0]
    extra, = following
    if digest==record['trace'] or plan[0]['n']!=n:
        raise ValueError('Expected a new, rate-adjusted arrival cohort')
    meta.update(original_trace=record['trace'],arrival_intensity_multiplier=E['evolving']['arrival_intensity_multiplier'],
                cpu=E['cpu_allocation'],reference_work=min(S['work']),settlement=E['settlement'],
                cohort_sha256=sha256(rows[:n].tobytes()).hexdigest())
    meta.update(seed=seed,study='observe-until-completion',training_gs=0,physical_gs=1,
                source_sha=prior['sha'],ledger_sha256=sha256(ledger).hexdigest(),
                trace=digest,matrix_sha256=matrix_sha,replicas=int(x.sum()),
                scheduler='Engine A default',numpy=np.__version__,planning=plan)
    (out/'manifest.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    print('New demand trace and unchanged deployment',digest,matrix_sha,flush=True)
    engine = lib.fast_create(0)
    if not engine:
        raise MemoryError()
    detail,err = np.empty(3),np.empty(2)
    def advance(t):
        check(lib.fast_advance(engine,t))
        check(lib.fast_score_detail(engine,0,detail.ctypes.data))
        return int(detail[1])

    try:
        check(lib.fast_set_layout(engine,x.ctypes.data))
        check(lib.fast_add_arrivals(engine,rows.ctypes.data,len(rows)))
        pending = [advance(t) for t in range(60,H+1,60)]
        end = H+TAPE_PREFIX
        tail_pending = advance(end)
        used = 0
        step = 1
        while detail[1] and end<2*H:
            end = min(2*H,end+step)
            step *= 2
            last = int(extra['t'].searchsorted(end,side='right'))
            if last>used:
                check(lib.fast_add_arrivals(engine,extra[used:last].ctypes.data,last-used))
            used = last
            advance(end)
        data = np.empty((n,6))
        check(lib.diagnostic_rows(engine,0,n,data.ctypes.data))
        check(lib.fast_verify(engine,err.ctypes.data,err[1:].ctypes.data))
        np.save(out/'requests.npy',data)
        if detail[1] or not np.all(data[:,0]==2):
            raise ValueError(f'Incomplete cohort at {end} s, {detail[1]} pending. No complete mean.')
    finally:
        lib.fast_destroy(engine)
    g = stats(data,rows['svc'][:n])
    np.testing.assert_allclose(detail,[n,0,data[:,1].sum()],rtol=1e-10,atol=1e-7)
    times = rows['t'][:n]
    finish = times+data[:,1]
    ms = data[:,1]*1000
    with (out/'minutes.csv').open('w',newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['end_s','arrivals','pending_at_end','mean_ms','p99_ms','max_ms','s7_arrivals'])
        ends = np.arange(60,H+1,60)
        indices = times.searchsorted(ends,side='right')
        np.testing.assert_array_equal(indices-np.sort(finish).searchsorted(ends,side='right'),pending)
        start = 0
        for t,j,k in zip(ends,indices,pending,strict=True):
            a = ms[start:j]
            writer.writerow([t,len(a),k,a.mean(),np.percentile(a,99),a.max(),int((rows['svc'][start:j]==7).sum())])
            start = j
    cost = holding_cost(x)
    def reward(delay_ms):
        return system_reward(delay_ms/1000,cost)
    result = dict(reference_sha=original['sha'],reference={k:old[k] for k in
                  ('completed','mean_ms','p50_ms','p95_ms','p99_ms','max_ms','reward')},
                  holding=cost,switch=0,completed=n,mean_ms=g['mean'],p50_ms=np.median(ms),
                  p95_ms=g['p95'],p99_ms=g['p99'],p999_ms=np.percentile(ms,99.9),max_ms=ms.max(),
                  reward=reward(g['mean']),by_service=g['services'],
                  components_ms={k:g[k] for k in ('wireless','first','between','cpu')},
                  above_former_deadline=int((data[:,1]>1.5).sum()),
                  pending_at_7200=pending[-1],pending_after_original_tail=tail_pending,
                  peak_minute_boundary_pending=max(pending),last_completion_s=finish.max(),
                  stop_s=end,background_arrivals=len(rows)-n+used,
                  additional_trace_sha256=sha256(extra[:used].tobytes()).hexdigest(),
                  requests_sha256=sha256((out/'requests.npy').read_bytes()).hexdigest(),
                  conservation_error=err[0],capacity_error=err[1])
    (out/'observation.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    print('Completed, mean ms, p99 ms, max ms',n,g['mean'],g['p99'],ms.max())


def _supply(matrix, rates):
    """Necessary CPU condition only. It is never passed to the actor."""
    work = np.zeros(28)
    for chain, rate in zip(CHAINS,rates,strict=True):
        work[chain] = np.asarray(S['work'])[chain]*rate
    return cpu_bound(matrix,work,np.asarray(E['cpu']))


def _pooled_d_scores(rows):
    n = sum(r['n'] for r in rows)
    t = sum(r['timeout'] for r in rows)
    return dict(arrivals=n, timeout=t, timeout_fraction=t/n,
                completed_ms=sum((r['n']-r['timeout'])*r['completed_ms'] for r in rows)/(n-t),
                **{k:sum(r['n']*r[k] for r in rows)/n for k in ('capped_ms','native_ms')})


def _d_probes(demand, plan, seed, bias_ablation=False):
    import torch
    from agents.timing.policy import StrictP8
    from agents.deployment.policy import decode_scores_original
    from simulation.topology import placement_features
    from simulation.reward import legal
    agent = StrictP8(seed)
    with torch.no_grad():
        empty = np.zeros((28,32),bool)
        boot = agent.d(placement_features(empty,demand[0]))
        old = decode_scores_original(boot.numpy())
        features = placement_features(old,demand[1])
        scores = agent.d(features)
        mean = decode_scores_original(scores.numpy())
        sampled = agent.propose(features,1)
        if bias_ablation:
            # Intervention only on the next proposal. Keep the true bootstrap
            # and reproduce the exact exploration vector from its seeded stream.
            from copy import deepcopy
            noise = agent.sigma*torch.randn(scores.shape,generator=torch.Generator().manual_seed(seed))
            if not torch.equal(scores+noise,agent.proposals[1].latent):
                raise ValueError('Exploration stream mismatch')
            local = deepcopy(agent.d)
            local.cell_bias.zero_()
            scores = local(features)
            mean = decode_scores_original(scores.numpy())
            sampled = decode_scores_original((scores+noise).numpy())
    if agent.d_updates or not all(legal(x) for x in (old,mean,sampled)):
        raise ValueError('Unexpected update or invalid matrix')
    def measure(x):
        return dict(sha256=sha256(x.tobytes()).hexdigest(), replicas=int(x.sum()),
                    prior=_supply(x,plan['prior_rps']), observed=_supply(x,plan['observed_rps']))
    return dict(init=seed, bootstrap=measure(old), mean=measure(mean), sampled=measure(sampled),
                sample_flips=int((sampled!=mean).sum()), mean_flips_from_boot=int((old!=mean).sum()),
                bias_sd=0. if bias_ablation else float(agent.d.cell_bias.detach().std()),
                feature_sd=float((scores if bias_ablation else scores-agent.d.cell_bias.detach().flatten()).std())), (old,mean,sampled)


def deployment_audit(source, holdout, out, *, bias_ablation=False):
    """Reprice archived outcomes and measure the first real D proposal. No simulator steps."""
    import torch
    from simulation.demand import EvolvingDemand
    from simulation.native.inputs import TRAINING
    torch.set_num_threads(1)
    inputs, probes, matrices, cohorts = {}, [], {}, []
    def get(name, root=source):
        data = (root/name).read_bytes()
        inputs[root.name+'/'+name] = sha256(data).hexdigest()
        return json.loads(data)
    manifest = get('manifest.json')
    previous = get('manifest.json',holdout)
    seeds = (*MATCH_SEEDS,6401,6402,6403)
    if (not _final_physics_identity(manifest,validate_configuration()['source_sha256'])
            or previous['sha']!=manifest['reference'] or previous['sources']!=manifest['sources']
            or previous['physical_config']!=E or previous['services']!=S
            or tuple(manifest['seeds'])!=seeds):
        raise ValueError('Unexpected physics, source or cohort')
    for seed in seeds:
        data = get(f'check-{seed}.json')
        prior = seed in MATCH_SEEDS
        days = DAYS if prior else (0,)
        if data['seed']!=seed or len(data['trace'])!=64:
            raise ValueError('Wrong archived demand')
        if prior:
            # final_check records only old/new. The other two arms are in its source ledger.
            old = get(f'windows-{seed}.json',holdout)
            if old['seed']!=seed or old['trace']!=data['trace']:
                raise ValueError('Unmatched archived traffic')
            matches = zip(data['planning'],old['planning'],data['decisions'],strict=True)
            for j,(p,q,d) in enumerate(matches):
                if any(q[k]!=v for k,v in p.items()) or old['scores']['SD'][j]!=d['old']:
                    raise ValueError('Unmatched archived window')
                d.update(static=old['scores'][old['strongest_fixed']][j],whole=old['scores']['FD'][j])
        for day,p,d in zip(days,data['planning'],data['decisions'],strict=True):
            if (p['day']!=day or d['day']!=day or p['seconds']!=H or d['choice']!=0
                    or d['old']!=d['new']):
                raise ValueError('Unexpected archived selection')
            for arm in (('new','static','whole') if prior else ('new',)):
                g = d[arm]
                if g['arrivals']!=p['n']:
                    raise ValueError('Different arrival cohort')
                np.testing.assert_allclose([s['n']/H for s in g['services']],p['observed_rps'])
                cohorts.append(dict(seed=seed, day=day, arm=arm, **_deployment_scores(g)))
        plan = data['planning'][0]
        history = EvolvingDemand(seed)
        requests = history.read(0,H)
        history.advance()
        pilot = stratified_pilot(requests,np.random.default_rng(8000+seed),block=40)
        if sha256(pilot.tobytes()).hexdigest()!=plan['pilot_sha']:
            raise ValueError('Mismatch in previous GS stratified sample')
        np.testing.assert_array_equal(history.history[-1].sum(0)/H,plan['prior_rps'])
        del requests
        for init in TRAINING['seeds']:
            probe, values = _d_probes((EvolvingDemand(seed),history),plan,init,bias_ablation)
            probes.append(dict(demand=seed,**probe))
            matrices[f'i{init}_d{seed}'] = np.stack(values)
    comparisons = []
    from itertools import combinations
    for init in TRAINING['seeds']:
        for x,y in combinations(seeds,2):
            a,b = (matrices[f'i{init}_d{s}'] for s in (x,y))
            if not np.array_equal(a[0],b[0]):
                raise ValueError('Different initial matrix within a pair')
            comparisons.append(dict(init=init, pair=[x,y], mean_bits=int((a[1]!=b[1]).sum()),
                                    sampled_bits=int((a[2]!=b[2]).sum())))
    pooled = {arm:_pooled_d_scores([r for r in cohorts if r['seed'] in MATCH_SEEDS and r['arm']==arm])
              for arm in ('new','static','whole')}
    fresh = _pooled_d_scores([r for r in cohorts if r['seed'] not in MATCH_SEEDS])
    report = dict(commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                  source=manifest['sha'], inputs=inputs, torch=torch.__version__, numpy=np.__version__,
                  prior_15=pooled, fresh_3=fresh, strong_static_source=previous['sha'],
                  bias_ablation=bias_ablation, physical_gs=0, training_gs=0, cohort_scores=cohorts, proposals=probes,
                  demand_changes=comparisons)
    np.savez_compressed(out/'actions.npz',**matrices)
    (out/'audit.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print('Checked',len(cohorts),'archived scores and',len(probes),'paired D probes; 0 physical GS')


PF_SEEDS = (7401,7402,7403)
PF_DAYS = (0,3,7)


def pf_replay(lib,x,rows,n,extra,seconds,aware=False,*,progress=None):
    """Evaluate exactly the first n arrivals. Continue genuine arrivals across H."""
    validate(x,False)
    engine = lib.fast_create(0)
    if not engine:
        raise MemoryError()
    detail,err = np.empty(3),np.empty(2)
    try:
        if aware:
            lib.diagnostic_load_aware(engine)
        check(lib.fast_set_layout(engine,x.ctypes.data))
        check(lib.fast_add_arrivals(engine,rows.ctypes.data,len(rows)))
        pending = []
        for t in range(H-seconds+30,H+1,30):
            check(lib.fast_advance(engine,t))
            check(lib.fast_score_detail(engine,0,detail.ctypes.data))
            pending.append(int(detail[1]))
            if progress is not None:
                progress.append((t-H+seconds,int(detail[0]),int(detail[1])))
            if pending[-1]>2500:
                return dict(complete=False,reason='budget',arrivals=n,admitted=int(detail[0]),
                            elapsed=t-H+seconds,pending=pending[-1])
        if int(detail[0])!=n:
            raise ValueError('Arrival boundary mismatch')
        used,end,step = 0,H+TAPE_PREFIX,1
        while True:
            last = int(extra['t'].searchsorted(end,side='right'))
            if last>used:
                check(lib.fast_add_arrivals(engine,extra[used:last].ctypes.data,last-used))
                used = last
            check(lib.fast_advance(engine,end))
            check(lib.fast_score_detail(engine,0,detail.ctypes.data))
            if progress is not None:
                progress.append((end-H+seconds,int(detail[0]),int(detail[1])))
            if not detail[1] or end>=2*H:
                break
            end = min(2*H,end+step)
            step *= 2
        if detail[1]:
            return dict(complete=False,reason='tail',arrivals=n,admitted=n,
                        pending=int(detail[1]),elapsed=end-H+seconds)
        data = np.empty((n,6))
        check(lib.diagnostic_rows(engine,0,n,data.ctypes.data))
        check(lib.fast_verify(engine,err.ctypes.data,err[1:].ctypes.data))
        g = stats(data,rows['svc'][:n])
        np.testing.assert_allclose(detail,[n,0,data[:,1].sum()],rtol=1e-10,atol=1e-7)
        return dict(complete=True,arrivals=n,mean=g['mean'],p95=g['p95'],p99=g['p99'],
                    maximum=data[:,1].max()*1000,above_1500=int((data[:,1]>1.5).sum()),
                    pending=pending[-1],max_pending=max(pending),extra_count=used+len(rows)-n,
                    last_after_boundary=max(0.,float((rows['t'][:n]+data[:,1]).max()-H)),
                    errors=err.tolist(),**{k:g[k] for k in ('wireless','first','between','cpu','share')})
    finally:
        lib.fast_destroy(engine)


def pf_total(groups):
    if not all(g['complete'] for g in groups):
        return None
    n = sum(g['arrivals'] for g in groups)
    result = {k:sum(g[k]*g['arrivals'] for g in groups)/n
              for k in ('mean','wireless','first','between','cpu')}
    return dict(**result,arrivals=n,share=result['between']/result['mean'],
                above_1500=sum(g['above_1500'] for g in groups),
                worst_p99=max(g['p99'] for g in groups))


def pf_timing(lib,seed,before,after):
    from simulation.demand import EvolvingDemand
    from simulation.reward import holding_cost,switch_cost,system_reward
    model = EvolvingDemand(seed)
    charge = switch_cost(before.astype(bool),after.astype(bool))
    hold = [holding_cost(x) for x in (before,after)]
    pairs = []
    for p in range(62):
        a = model.read(p*H,(p+1)*H)
        model.advance()
        if p>=38:
            rows = np.zeros(len(test)+len(a),ARR)
            for k in a.dtype.names:
                rows[k][:len(test)],rows[k][len(test):] = test[k],a[k]
            rows['t'] -= (p-1)*H
            rows['id'] = np.arange(len(rows))
            last = int(rows['t'].searchsorted(H+TAPE_PREFIX))
            obs = [pf_replay(lib,x,rows[:last],len(test),rows[last:],60) for x in (before,after)]
            gain = None
            if all(g['complete'] for g in obs):
                rewards = [system_reward(g['mean']/1000,h) for g,h in zip(obs,hold)]
                gain = rewards[1]-rewards[0]
            pairs.append(dict(gs=p-1,keep=obs[0],change=obs[1],running_gain=gain,
                              trace=sha256(rows[:last].tobytes()).hexdigest()))
        if 37<=p<=60:
            test = a[a['t']>=(p+1)*H-60].copy()
    gains = [g['running_gain'] for g in pairs]
    net = {str(i*2):sum(gains[:i])-charge if None not in gains[:i] else None for i in (1,12,24)}
    best = None
    if None not in gains:
        options = [sum(gains[i:])-charge for i in range(24)]+[0.]
        j = int(np.argmax(options))
        best = dict(delay_hours=j*2 if j<24 else None,net=options[j])
    return dict(switch=charge,holding=hold,net=net,best_in_hindsight=best,pairs=pairs)


def pf_value(lib,out,meta):
    meta.update(study='pf-value',days=PF_DAYS,seeds=PF_SEEDS,physical_config=E,services=S)
    (out/'manifest.json').write_text(json.dumps(meta,indent=2))
    for seed in PF_SEEDS:
        tails = []
        windows,digest,plan = joint_windows(seed,H,days=PF_DAYS,continuation=tails)
        fixed,whole,staged = forecast_layouts(lib,windows,joint=True,
                                              pressure=[p['prior_rps'] for p in plan])
        shifted = [rotate_equivalent_sites(x) for x in staged]
        np.savez(out/f'layouts-{seed}.npz',fixed=fixed,whole=whole,staged=staged,shifted=shifted)
        audit = dict(seed=seed,trace=digest,plan=plan,full={},short=[])
        for j,(_,rows,n,_) in enumerate(windows):
            validate(whole[j],True)
            if j==0:
                for k,x in [('planned',staged[0]),('fixed',fixed),('whole',whole[0]),
                            ('aware',staged[0])]:
                    g = pf_replay(lib,x,rows,n,tails[0],H,k=='aware')
                    audit['full'][k] = g
                    print(seed,k,g.get('mean',g.get('reason')),g['pending'],flush=True)
            start = int(rows['t'].searchsorted(H-120))
            short = rows[start:].copy()
            short['id'] -= start
            more = tails[j].copy()
            more['id'] -= start
            arms = dict(fixed=fixed,whole=whole[j],shifted=shifted[j])
            arms.update({f'keep{d}':x for d,x in zip(PF_DAYS,staged)})
            pair = {}
            for mode in ('default','aware'):
                pair[mode] = {k:pf_replay(lib,x,short,n-start,more,120,mode=='aware')
                              for k,x in arms.items()}
                pair[mode]['planned'] = pair[mode][f'keep{PF_DAYS[j]}']
            audit['short'].append(pair)
        (out/f'paired-{seed}.json').write_text(json.dumps(audit,indent=2))
        del windows,tails,more,rows
        timing = pf_timing(lib,seed,staged[0],staged[1])
        (out/f'timing-{seed}.json').write_text(json.dumps(timing,indent=2))
        print(seed,timing['net'],flush=True)


def pf_contrast(base,trial):
    """Positive means the trial is faster. Never pool a censored contrast."""
    if len(base)!=len(trial) or any(a['arrivals']!=b['arrivals'] for a,b in zip(base,trial)):
        raise ValueError('Different arrival cohorts')
    changes = [100*(1-b['mean']/a['mean']) if a['complete'] and b['complete'] else None
               for a,b in zip(base,trial)]
    ref,alt = pf_total(base),pf_total(trial)
    return dict(by_window=changes,reference=ref,trial=alt,
                gain=100*(1-alt['mean']/ref['mean']) if ref and alt else None)


def completion_floor(times,seconds):
    """Sum of minimum delays with equal work, pooled CPU and no other traffic."""
    offsets = times-np.arange(len(times))*seconds
    return float((np.maximum.accumulate(offsets)-offsets+seconds).sum())


def service_floor(x,arrivals,seconds):
    work,cpu = np.array(S['work']),np.array(E['cpu'])
    delay,loads = [],[]
    for s,chain in enumerate(CHAINS):
        # Even fractional scheduling cannot exceed this service-only throughput.
        biggest = max(work[part].sum()/cpu[x[part].any(0)].sum()
                      for mask in range(1,1<<len(chain))
                      for part in [[k for i,k in enumerate(chain) if mask & (1<<i)]])
        times = arrivals['t'][arrivals['svc']==s]
        loads.append(len(times)*biggest/seconds)
        delay.append(completion_floor(times,biggest))
    return dict(mean_floor_ms=1000*sum(delay)/len(arrivals),peak=max(loads),
                service=int(np.argmax(loads)),requests=len(arrivals))


def pf_floors(source,r,seed):
    windows,digest,_ = joint_windows(seed,H,days=PF_DAYS)
    if digest!=r['trace']:
        raise ValueError('Different physical trace')
    with np.load(source/f'layouts-{seed}.npz') as f:
        whole,staged,fixed = f['whole'],f['staged'],f['fixed']
    records = []
    for j,(_,rows,n,_) in enumerate(windows):
        for scope,seconds in ([('full',H),('short',120)] if j==0 else [('short',120)]):
            cohort = rows[rows['t'].searchsorted(H-seconds):n]
            masks = dict(planned=staged[j],whole=whole[j],fixed=fixed)
            obs = r['full'] if scope=='full' else r['short'][j]['default']
            if scope=='short':
                masks.update({f'keep{k}':x for k,x in zip(PF_DAYS,staged)})
            for key,x in masks.items():
                b = service_floor(x,cohort,seconds)
                g = obs[key]
                if g['arrivals']!=len(cohort) or (g['complete'] and b['mean_floor_ms']>g['mean']+.001):
                    raise ValueError('Inconsistent cohort or completion bound')
                records.append(dict(seed=seed,scope=scope,day=PF_DAYS[j],arm=key,**b))
    return records


def pf_winner(rows,keys,floors):
    """Certify a winner only when any missing outcomes cannot change it."""
    complete = [k for k in keys if all(r[k]['complete'] for r in rows)]
    if not complete:
        return None
    def total(k):
        return sum(r[k]['arrivals']*(r[k]['mean'] if r[k]['complete'] else f[k])
                   for r,f in zip(rows,floors,strict=True))
    winner = min(complete,key=total)
    if any(total(k)<=total(winner) for k in keys if k not in complete):
        return None
    return winner


def pf_summary(source,out):
    meta = json.loads((source/'manifest.json').read_text())
    if meta['study']!='pf-value' or meta['sources']!=validate_configuration()['source_sha256']:
        raise ValueError('Physical results version mismatch')
    full,short,timing,missing = [],{'default':[],'aware':[]},{},[]
    bounds = []
    for seed in meta['seeds']:
        r = json.loads((source/f'paired-{seed}.json').read_text())
        t = json.loads((source/f'timing-{seed}.json').read_text())
        if len(r['short'])!=3 or len(t['pairs'])!=24:
            raise ValueError('Incomplete paired study')
        full.append(r['full'])
        bounds.extend(pf_floors(source,r,seed))
        for mode,groups in short.items():
            rows = [v[mode] for v in r['short']]
            keys = ['fixed']+[f'keep{day}' for day in PF_DAYS]
            bounds_by_day = [{b['arm']:b['mean_floor_ms'] for b in bounds if
                             b['seed']==seed and b['day']==day and b['scope']=='short'}
                             for day in PF_DAYS]
            fixed = pf_winner(rows,keys,bounds_by_day)
            for j,g in enumerate(rows):
                if fixed:
                    g['static'] = g[fixed]
                winner = pf_winner([g],keys,[bounds_by_day[j]])
                if winner:
                    g['oracle'] = g[winner]
                for k,v in g.items():
                    if not v['complete'] and k!='planned':
                        missing.append([seed,mode,PF_DAYS[j],k,v['pending']])
            groups.extend(rows)
            timing.setdefault(seed,{})[mode+'_static'] = fixed
        gains = [pair['running_gain'] for pair in t['pairs']]
        for pair in t['pairs']:
            for k in ('keep','change'):
                if not pair[k]['complete']:
                    missing.append([seed,'timing',pair['gs'],k,pair[k]['pending']])
        for k,v in r['full'].items():
            if not v['complete']:
                missing.append([seed,'full',0,k,v['pending']])
        timing[seed].update(net=t['net'],switch=t['switch'],holding=t['holding'],
                            best=t['best_in_hindsight'],runs=signed_runs(gains) if None not in gains else None)

    def contrast(rows,baseline,trial='planned'):
        if any(baseline not in r or trial not in r for r in rows):
            return None
        return pf_contrast([r[baseline] for r in rows],[r[trial] for r in rows])

    report = dict(sha=meta['sha'],analysis=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                  incomplete=missing,timing=timing,bounds=bounds,
                  full={k:contrast(full,k) for k in ('fixed','whole')})
    report['full']['scheduling'] = contrast(full,'planned','aware')
    for mode,rows in short.items():
        report[mode] = {k:contrast(rows,k) for k in ('whole','static','fixed','shifted','keep0')}
        report[mode]['potential'] = contrast(rows,'static','oracle')
    report['scheduling'] = {k:pf_contrast([r[k] for r in short['default']],
                                          [r[k] for r in short['aware']])
                            for k in ('planned','whole','fixed','shifted')}
    (out/'summary.json').write_text(json.dumps(report,indent=2))


def _d_response(mean, other, sigma):
    """Separate row shifts from changes in relative node preferences."""
    from math import erf, sqrt
    delta = np.asarray(mean, float).reshape(28,32)-np.asarray(other, float).reshape(28,32)
    if not np.isfinite(delta).all() or not np.isfinite(sigma) or sigma<=0:
        raise ValueError('Invalid Gaussian proposal comparison')
    shift = delta.mean(1,keepdims=True)
    norm = float(np.linalg.norm(delta))
    return dict(row_rms=float(np.sqrt(np.mean(shift**2))),
                position_rms=float(np.sqrt(np.mean((delta-shift)**2))),
                norm=norm, kl=.5*(norm/sigma)**2, tv_bound=erf(norm/(2*sqrt(2)*sigma)))


def _d_history(seed, plan):
    """Reconstruct the previous arrival cohort without advancing the physical engine."""
    from simulation.demand import EvolvingDemand
    history = EvolvingDemand(seed)
    requests = history.read(0,H)
    history.advance()
    sample = stratified_pilot(requests,np.random.default_rng(8000+seed),block=40)
    if sha256(sample.tobytes()).hexdigest()!=plan['pilot_sha']:
        raise ValueError('Previous cohort mismatch')
    np.testing.assert_array_equal(history.history[-1].sum(0)/H,plan['prior_rps'])
    return history


def _d_first_mean(agent, demand_seed, history):
    import torch
    from simulation.demand import EvolvingDemand
    from simulation.topology import placement_features
    from agents.deployment.policy import decode_scores_original
    with torch.no_grad():
        blank = placement_features(np.zeros((28,32),bool),EvolvingDemand(demand_seed))
        boot = decode_scores_original(agent.d(blank).numpy())
        features = placement_features(boot,history)
        scores = agent.d(features).numpy()
        mean = decode_scores_original(scores)
    return boot, features, scores, mean


def _d_actions(seed, case):
    """One real actor and one draw. No access to the scoring cohort."""
    from agents.timing.policy import StrictP8
    agent = StrictP8(seed)
    history = _d_history(case['seed'],case['history'])
    boot,features,scores,mean = _d_first_mean(agent,case['seed'],history)
    draw = agent.propose(features,1)
    if agent.d_updates or agent.d_proposals!=1:
        raise RuntimeError('Expected first untrained proposal')
    return dict(boot=boot,mean=mean,draw=draw,scores=scores,latent=agent.proposals[1].latent.numpy(),
                sigma=agent.sigma,logp=agent.proposals[1].behavior_log_probability)


def _d_match(result, expected):
    if not result['complete'] or not expected['complete']:
        raise ValueError('Incomplete control')
    for k in ('arrivals','pending','max_pending','above_1500','extra_count'):
        if result[k]!=expected[k]:
            raise ValueError(f'PF_VALUE control mismatch: {k}')
    for k in ('mean','p95','p99','maximum','wireless','first','between','cpu','last_after_boundary'):
        np.testing.assert_allclose(result[k],expected[k],rtol=1e-10,atol=1e-7,err_msg=k)


def _d_control(case, name):
    x = np.zeros(896,np.uint8)
    x[case['replicas'][name]] = 1
    x = x.reshape(28,32)
    validate(x,False)
    if sha256(x.tobytes()).hexdigest()!=case['hashes'][name]:
        raise ValueError('Control matrix mismatch')
    return x


def d_quality(lib, out, controls, meta):
    """Conditional D quality with T bypassed, using the same PF_VALUE engine."""
    import torch
    from simulation.native.inputs import TRAINING
    from simulation.reward import holding_cost, system_reward
    raw = controls.read_bytes()
    source = json.loads(raw)
    cases = source['cases']
    if (source['study']!='pf-value' or source['sources']!=meta['sources']
            or tuple(c['seed'] for c in cases)!=PF_SEEDS):
        raise ValueError('PF_VALUE version or demand mismatch')
    inits = TRAINING['seeds']
    meta.update(study='d-quality',source=source['sha'],controls_sha256=sha256(raw).hexdigest(),
                seeds=PF_SEEDS,inits=inits,torch=torch.__version__,numpy=np.__version__,updates=0)
    (out/'manifest.json').write_text(json.dumps(meta,indent=2))
    # Generate the actor actions before creating any test requests.
    actions = {(i,c['seed']):_d_actions(i,c) for c in cases for i in inits}
    for case,other in zip(cases,cases[1:]+cases[:1]):
        seed = case['seed']
        tails = []
        windows,digest,plan = joint_windows(seed,H,days=PF_DAYS,continuation=tails)
        if digest!=case['trace'] or plan[0]!=case['history']:
            raise ValueError('Unmatched PF_VALUE arrivals')
        _,rows,n,_ = windows[0]
        extra = tails[0]
        del windows,tails
        audit = dict(seed=seed,trace=digest,history=plan[0],swapped=other['seed'],
                     cohort=sha256(rows[:n].tobytes()).hexdigest(),
                     continuation=sha256(rows[n:].tobytes()+extra.tobytes()).hexdigest(),
                     responses={},arms={})
        matrices,cache = {},{}

        def replay(name, x, aware=True, expected=None):
            x = np.ascontiguousarray(x,dtype=np.uint8)
            validate(x,False)
            matrices[name] = x
            ident = sha256(x.tobytes()).hexdigest()
            key = (aware,ident)
            duplicate = cache.get(key)
            if duplicate is None:
                physical = pf_replay(lib,x,rows,n,extra,H,aware)
                cache[key] = name
            else:
                physical = audit['arms'][duplicate]['physical']
            holding = holding_cost(x)
            value = system_reward(physical['mean']/1000,holding) if physical['complete'] else None
            audit['arms'][name] = dict(matrix=ident,replicas=int(x.sum()),aware=aware,
                    reused=duplicate,prior=_supply(x,plan[0]['prior_rps']),
                    observed=_supply(x,plan[0]['observed_rps']),holding=holding,value=value,
                    physical=physical)
            print(seed,name,physical.get('mean',physical.get('reason')),physical['pending'],
                  'reused '+duplicate if duplicate else 'ran',flush=True)
            (out/f'quality-{seed}.json').write_text(json.dumps(audit,indent=2,allow_nan=False))
            if expected:
                _d_match(physical,case['expected'][expected])

        for k in ('fixed','planned'):
            matrix = _d_control(case,k)
            replay(k+'_default',matrix,False,k)
            replay(k,matrix,True,'aware' if k=='planned' else None)
        for init in inits:
            a,b = actions[init,seed],actions[init,other['seed']]
            np.testing.assert_array_equal(a['boot'],b['boot'])
            scores = _d_response(a['scores'],b['scores'],a['sigma'])
            audit['responses'][init] = dict(**scores,sigma=a['sigma'],logp=a['logp'],
                    history_flips=int((a['mean']!=b['mean']).sum()),
                    exploration_flips=int((a['mean']!=a['draw']).sum()))
            for k in ('scores','latent'):
                matrices[f'i{init}_{k}'] = a[k]
            for k in ('boot','mean','swap','draw'):
                replay(f'i{init}_{k}',b['mean'] if k=='swap' else a[k])
        np.savez_compressed(out/f'actions-{seed}.npz',**matrices)
        del rows,extra


def joint_binary_output(scores, stage=STAGE, node=NODE):
    """Offline maximum-score action. Only coverage and physical storage enter."""
    from scipy.optimize import Bounds, LinearConstraint, milp
    from time import perf_counter
    z = np.asarray(scores,float)
    k,n = len(stage),len(node)
    if z.shape!=(k,n) or not np.isfinite(z).all():
        raise ValueError('Expected one finite score per stage and site')
    start = perf_counter()
    # Row-major entries: all sites of one stage are consecutive.
    cover = np.kron(np.eye(k),np.ones((1,n)))
    usage = np.kron(stage.T,np.eye(n))
    result = milp(-z.ravel(),integrality=1,bounds=Bounds(0,1),
                  constraints=[LinearConstraint(cover,1,np.inf),
                               LinearConstraint(usage,-np.inf,node.T.ravel())],
                  options=dict(time_limit=8.,mip_rel_gap=0.))
    info = dict(status=result.status,message=result.message,seconds=perf_counter()-start)
    if not result.success:
        return None,info
    x = result.x.reshape(z.shape)
    rounded = np.rint(x)
    if (not np.isfinite(x).all() or np.max(abs(x-rounded))>1e-6 or
            not np.isin(rounded,[0,1]).all() or not rounded.any(1).all()
            or np.any(rounded.T@stage > node+1e-7)):
        raise ValueError('Invalid solver solution')
    score = float((rounded*z).sum())
    np.testing.assert_allclose([score,score],[-result.fun,-result.mip_dual_bound],rtol=1e-9,atol=1e-6)
    info.update(score=score,bound=-result.mip_dual_bound,gap=result.mip_gap)
    return rounded.astype(np.uint8),info


def d_score_margin(old, reference, z, mean, bias):
    """Positive favors the old matrix. Attribute the difference on a fixed pair."""
    delta = old.astype(float)-reference
    def margin(v):
        return float(np.sum(np.asarray(v,float)*delta))
    diff = margin(z)
    distance = max(0.,diff)/np.linalg.norm(delta) if delta.any() else 0.
    row = margin(z.mean(axis=1,keepdims=True))
    return dict(total=diff,bias=margin(bias),network=margin(mean-bias),noise=margin(z-mean),
                stage=row,position=diff-row,min_l2_for_reference=float(distance))


def d_output_audit(source,out):
    """Replay fixed D_QUALITY logits without running physics or choosing by CPU."""
    import scipy
    import torch
    from agents.deployment.policy import decode_scores_original
    from agents.timing.policy import StrictP8
    from simulation.reward import legal
    inputs = {}
    def read(name):
        path = source/name
        inputs[name] = sha256(path.read_bytes()).hexdigest()
        return path
    meta = json.loads(read('manifest.json').read_text())
    if (meta['study']!='d-quality' or meta['sha']!='a9c7593eae44dc8d1ad39a3d35af000aee2ec8fb'
            or meta['sources']!=validate_configuration()['source_sha256']
            or tuple(meta['seeds'])!=PF_SEEDS or meta['inits']!=[13,14] or meta['updates']):
        raise ValueError('Expected unchanged D_QUALITY inputs')
    rows,matrices = [],{}
    for seed in PF_SEEDS:
        case = json.loads(read(f'quality-{seed}.json').read_text())
        if case['seed']!=seed:
            raise ValueError('Wrong demand case')
        with np.load(read(f'actions-{seed}.npz'),allow_pickle=False) as data:
            def matrix(key):
                x = data[key]
                validate(x,False)
                if sha256(x.tobytes()).hexdigest()!=case['arms'][key]['matrix']:
                    raise ValueError('Archived matrix mismatch')
                return x
            ref = matrix('planned')
            for init in meta['inits']:
                actor = StrictP8(init)
                bias = actor.d.cell_bias.detach().numpy().astype(float)
                raw = torch.from_numpy(data[f'i{init}_scores'])
                sample = raw+actor.sigma*torch.randn(raw.shape,generator=actor.torch_rng)
                np.testing.assert_array_equal(sample.numpy(),data[f'i{init}_latent'])
                mu = raw.numpy().astype(float).reshape(28,32)
                for mode,z in [('mean',mu),('draw',sample.numpy().astype(float).reshape(28,32))]:
                    key = f'i{init}_{mode}'
                    old = matrix(key)
                    np.testing.assert_array_equal(decode_scores_original(z),old)
                    joint,solver = joint_binary_output(z)
                    row = dict(seed=seed,init=init,mode=mode,threshold_legal=bool(legal(z>0)),
                               margin=d_score_margin(old,ref,z,mu,bias),solver=solver,
                               old=case['arms'][key],reference=case['arms']['planned'],joint=None)
                    if joint is not None:
                        validate(joint,False)
                        gain = float(((joint.astype(float)-old)*z).sum())
                        if gain < -1e-6:
                            raise ValueError('Maximum below known feasible score')
                        matrices[f's{seed}_{key}'] = joint
                        row['joint'] = dict(matrix=sha256(joint.tobytes()).hexdigest(),
                            flips=int((joint!=old).sum()),replicas=int(joint.sum()),score_gain=gain,
                            prior=_supply(joint,case['history']['prior_rps']),
                            observed=_supply(joint,case['history']['observed_rps']))
                    rows.append(row)
                    print(seed,init,mode,solver['status'],round(solver['seconds'],3),flush=True)
    report = dict(sha=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                  inputs=inputs,source=meta['sha'],scipy=scipy.__version__,torch=torch.__version__,
                  numpy=np.__version__,physical_gs=0,training_gs=0,rows=rows)
    np.savez_compressed(out/'joint.npz',**matrices)
    (out/'audit.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


def _d_pressure_window(lib, x, rows):
    """Work submitted by t=60, including live jobs. Never score a partial cohort."""
    validate(x,False)
    engine = lib.fast_create(0)
    if not engine:
        raise MemoryError()
    try:
        lib.diagnostic_load_aware(engine)
        check(lib.fast_set_layout(engine,x.ctypes.data))
        check(lib.fast_add_arrivals(engine,rows.ctypes.data,len(rows)))
        check(lib.fast_advance(engine,60.))
        offered,detail,err = np.empty(168),np.empty(3),np.empty(2)
        lib.diagnostic_load(engine,offered.ctypes.data)
        check(lib.fast_score_detail(engine,0,detail.ctypes.data))
        check(lib.fast_verify(engine,err.ctypes.data,err[1:].ctypes.data))
        if detail[0]!=len(rows) or not np.isfinite(offered).all() or (offered<0).any():
            raise ValueError('Invalid pressure observation')
        return dict(arrivals=len(rows),pending=int(detail[1]),errors=err.tolist(),
                    cpu=offered[:32].tolist(),wired=offered[32:136].tolist())
    finally:
        lib.fast_destroy(engine)


def _pressure_cases(seed, source):
    from agents.deployment.policy import decode_scores_original
    if seed in PF_SEEDS:
        case = json.loads((source/f'quality-{seed}.json').read_text())
        with np.load(source/f'actions-{seed}.npz',allow_pickle=False) as data:
            for init in (13,14):
                key = f'i{init}_mean'
                x = data[key]
                if sha256(x.tobytes()).hexdigest()!=case['arms'][key]['matrix']:
                    raise ValueError('Mismatched external matrix')
                yield key,x
        return
    for j in range(4):
        x = decode_scores_original(np.random.default_rng(100*seed+j).normal(size=896))
        kept = np.arange(32)%2==j%2
        change = (np.arange(28)%2==j//2)&x[:,kept].any(1)
        y = x.copy()
        y[np.ix_(change,~kept)] = False
        yield f'{j}-base',x
        yield f'{j}-intervention',y


def pressure_errors(features, target, predicted, records):
    """Each observed site counts once. Pair only identical local inputs."""
    def average(values,mask):
        n = mask.sum(0)
        return ((values*mask).sum(0)[n>0]/n[n>0]).mean()
    out = {}
    for i,record in enumerate(records):
        seed = record['seed']
        if seed<8201 and seed not in PF_SEEDS:
            continue
        group = out.setdefault(seed,dict(node=[],change=[],null_change=[]))
        absent = features[i,:,:,11]==0
        group['node'].append(float(average(abs(predicted[i]-target[i]),absent)))
        if record['case'].endswith('-intervention'):
            if records[i-1]['trace']!=record['trace']:
                raise ValueError('Unpaired traffic')
            kept = np.arange(32)%2==int(record['case'][0])%2
            mask = absent & kept & (features[i]==features[i-1]).all(-1)
            if not np.array_equal(mask.any(0),kept):
                raise ValueError('Missing matched positions')
            change = target[i]-target[i-1]
            forecast = predicted[i]-predicted[i-1]
            group['change'].append(float(average(abs(change-forecast),mask)))
            group['null_change'].append(float(average(abs(change),mask)))
    return {s:{k:float(np.mean(v)) for k,v in g.items() if v} for s,g in out.items()}


def _pressure_probe(f, targets, records, init, peers):
    import torch
    from agents.timing.policy import StrictP8
    from agents.deployment.policy import CompetitionMatrix39
    torch.manual_seed(init)
    net = CompetitionMatrix39(StrictP8(init).d,peers=peers)
    net.base.requires_grad_(False)
    net.score.requires_grad_(False)
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params,lr=.003)
    train = np.flatnonzero([8101<=r['seed']<=8108 for r in records])
    rng = np.random.default_rng(init)
    y = torch.log1p(torch.tensor(targets,dtype=torch.float32))
    losses = []
    for _ in range(240):
        idx = rng.choice(train,8,replace=False)
        batch = f[idx]
        prediction = net.context(batch)[...,-1]
        weight = (batch[...,11]==0).float()
        loss = (((prediction-y[idx,None,:])**2*weight).sum(1)/weight.sum(1)).mean()
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite pressure loss')
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    with torch.no_grad():
        pred = torch.cat([net.context(x)[...,-1] for x in f.split(8)])
        pressure = pred.clamp_min(0).expm1().numpy()
        for features in f:
            if not torch.equal(net(features),net.base(features)):
                raise ValueError('Diagnostic labels leaked into D scores')
    return dict(parameters=sum(p.numel() for p in params),loss=losses,
                errors=pressure_errors(f.numpy(),targets,pressure,records)),pressure,net


def d_competition(lib,out,source,meta):
    import torch
    from simulation.demand import EvolvingDemand
    from simulation.topology import placement_features
    torch.set_num_threads(1)
    history,matrices,features,records = [],[],[],[]
    seeds = [*range(8101,8109),*range(8201,8205),*PF_SEEDS]
    meta.update(study='d-competition',seeds=seeds,seconds=60,torch=torch.__version__,
                numpy=np.__version__,training_gs=0)
    (out/'manifest.json').write_text(json.dumps(meta,indent=2))
    for seed in seeds:
        demand = EvolvingDemand(seed)
        past = demand.read(0,H)
        demand.advance()
        history.append(demand.history[-1])
        # Materialize every model input before reading the next arrival.
        cases = [(key,np.ascontiguousarray(x,np.uint8),placement_features(x,demand))
                 for key,x in _pressure_cases(seed,source)]
        events = demand.read(H,H+60)
        rows = np.zeros(len(events),ARR)
        for key in events.dtype.names:
            rows[key] = events[key]
        rows['t'] -= H
        rows['id'] = np.arange(len(rows))
        trace = sha256(rows.tobytes()).hexdigest()
        prior = sha256(past.tobytes()).hexdigest()
        for key,x,f in cases:
            g = _d_pressure_window(lib,x,rows)
            matrices.append(x)
            features.append(f)
            records.append(dict(seed=seed,case=key,prior=prior,trace=trace,
                                matrix=sha256(x.tobytes()).hexdigest(),**g))
        print(seed,len(events),len(cases),flush=True)
        (out/'observations.json').write_text(json.dumps(records,allow_nan=False))
    f = torch.stack(features)
    targets = np.array([r['cpu'] for r in records])
    np.savez_compressed(out/'inputs.npz',history=history,matrices=matrices,features=f.numpy())
    reports,predictions = {},{}
    for init in (13,14):
        for arm in ('local','peers'):
            key = f'{arm}-{init}'
            r,p,net = _pressure_probe(f,targets,records,init,arm=='peers')
            reports[key],predictions[key] = r,p
            torch.save(net.state_dict(),out/f'probe-{key}.pt')
            print(key,r['parameters'],flush=True)
    np.savez_compressed(out/'predictions.npz',**predictions)
    (out/'metrics.json').write_text(json.dumps(reports,indent=2,allow_nan=False))


def _decision_model(source,init,arm):
    """Reconstruct the registered sensor if the local probe was not copied."""
    import torch
    from agents.deployment.policy import CompetitionMatrix39
    from agents.timing.policy import StrictP8
    key = f'{arm}-{init}'
    path = source/f'probe-{key}.pt'
    proof = json.loads((source.parent/'verification.json').read_text())
    if proof['sha']!='8a7d0e345d79f603e94c2da8881314eb1562561a':
        raise ValueError('Wrong competition round')
    def verified(p):
        if sha256(p.read_bytes()).hexdigest()!=proof['files'][p.name]:
            raise ValueError(f'Probe input mismatch: {p.name}')
        return p
    original = StrictP8(init)
    if path.exists():
        net = CompetitionMatrix39(StrictP8(init).d,peers=arm=='peers')
        net.load_state_dict(torch.load(verified(path),map_location='cpu',weights_only=True))
    else:
        with np.load(verified(source/'inputs.npz')) as inputs:
            f = torch.from_numpy(inputs['features'])
        records = json.loads(verified(source/'observations.json').read_text())
        y = np.array([r['cpu'] for r in records])
        _,p,net = _pressure_probe(f,y,records,init,arm=='peers')
        with np.load(verified(source/'predictions.npz')) as outputs:
            np.testing.assert_array_equal(p,outputs[key])
    for k,v in original.d.state_dict().items():
        if not torch.equal(net.base.state_dict()[k],v):
            raise ValueError('Base D identity mismatch')
    if any(torch.count_nonzero(w) for w in net.score.parameters()):
        raise ValueError('Expected untouched score head')
    net.requires_grad_(False)
    net.score.requires_grad_(True)
    return net


def _decision_input(seed,models):
    from simulation.demand import EvolvingDemand
    from simulation.topology import placement_features
    from agents.deployment.policy import decode_scores_original
    demand = EvolvingDemand(seed)
    blank = placement_features(np.zeros((28,32),bool),demand)
    previous = {i:decode_scores_original(pair['local'].base(blank).detach().numpy())
                for i,pair in models.items()}
    demand.read(0,H)
    demand.advance()
    return demand,{i:placement_features(x,demand) for i,x in previous.items()}


def _decision_tape(lib,x,rows,seconds):
    """Finite input, then run every existing request to completion."""
    from simulation.reward import holding_cost,system_reward
    validate(x,False)
    engine = lib.fast_create(0)
    if not engine:
        raise MemoryError()
    try:
        lib.diagnostic_load_aware(engine)
        check(lib.fast_set_layout(engine,x.ctypes.data))
        check(lib.fast_add_arrivals(engine,rows.ctypes.data,len(rows)))
        check(lib.fast_advance(engine,seconds))
        before,after,err = np.empty(3),np.empty(3),np.empty(2)
        check(lib.fast_score_detail(engine,0,before.ctypes.data))
        finish_tape(lib,engine,[0],seconds+1.)
        check(lib.fast_score_detail(engine,0,after.ctypes.data))
        check(lib.fast_verify(engine,err.ctypes.data,err[1:].ctypes.data))
        data = np.empty((len(rows),6))
        check(lib.diagnostic_rows(engine,0,len(rows),data.ctypes.data))
        g = stats(data,rows['svc'])
        np.testing.assert_allclose(after,[len(rows),0,data[:,1].sum()],rtol=1e-10,atol=1e-7)
        if before[0]!=len(rows):
            raise ValueError('Wrong finite arrival cohort')
        hold = holding_cost(x)
        return dict(arrivals=len(rows),pending=int(before[1]),errors=err.tolist(),holding=hold,
                    reward=system_reward(g['mean']/1000,hold),maximum=float(data[:,1].max()*1000),
                    **{k:g[k] for k in ('mean','p99','cpu','between')})
    finally:
        lib.fast_destroy(engine)


def _paired_decision_loss(mu,z,rewards,sigma):
    """Two independent scores per context. Differentiate their density only."""
    import torch
    if z.shape!=(len(mu),2,896) or rewards.shape!=z.shape[:2]:
        raise ValueError('Expected two factual actions per context')
    logp = torch.distributions.Normal(mu[:,None,:],sigma).log_prob(z.detach()).sum(-1)
    difference = (rewards[:,0]-rewards[:,1]).detach()
    loss = -.5*(difference*(logp[:,0]-logp[:,1])).mean()/896
    if not torch.isfinite(loss):
        raise ValueError('Nonfinite decision gradient input')
    return loss,logp.detach()


def _decision_fit(lib,out,models):
    import torch
    from agents.deployment.policy import decode_scores_original
    from simulation.reward import legal
    batches = {}
    for seed in range(8301,8309):
        demand,f = _decision_input(seed,models)
        for index in range(24):
            t = H+index*10
            a = demand.read(t,t+10)
            rows = np.zeros(len(a),ARR)
            for k in a.dtype.names:
                rows[k] = a[k]
            rows['t'] -= t
            rows['id'] = np.arange(len(a))
            batches[seed,index] = f,rows,sha256(rows.tobytes()).hexdigest()
    for init,pair in models.items():
        for arm,net in pair.items():
            key = f'{arm}-{init}'
            opt = torch.optim.Adam(net.score.parameters(),lr=.003)
            rng = torch.Generator().manual_seed(90000+init)
            matrices = []
            with (out/f'{key}.jsonl').open('x',encoding='utf8') as ledger:
                for step in range(48):
                    seeds = [8301+4*(step%2)+i for i in range(4)]
                    batch = [batches[s,step//2] for s in seeds]
                    mu = torch.stack([net(f[init]) for f,_,_ in batch])
                    z = mu.detach()[:,None]+.5*torch.randn((4,2,896),generator=rng)
                    records = []
                    for seed,(_,rows,trace),draws in zip(seeds,batch,z,strict=True):
                        trials = []
                        for draw in draws:
                            x = decode_scores_original(draw.numpy()).astype(np.uint8)
                            if not legal(x):
                                raise ValueError('Illegal D action')
                            g = _decision_tape(lib,x,rows,10)
                            matrices.append(x)
                            trials.append(dict(matrix=sha256(x.tobytes()).hexdigest(),
                                               replicas=int(x.sum()),**g))
                        records.append(dict(seed=seed,offset=step//2*10,trace=trace,trials=trials))
                    rewards = torch.tensor([[v['reward'] for v in r['trials']] for r in records])
                    loss,logp = _paired_decision_loss(mu,z,rewards,.5)
                    opt.zero_grad()
                    loss.backward()
                    grad = torch.nn.utils.clip_grad_norm_(net.score.parameters(),5.,error_if_nonfinite=True)
                    opt.step()
                    state = torch.nn.utils.parameters_to_vector(net.score.parameters()).detach()
                    entry = dict(step=step+1,records=records,loss=loss.item(),grad=grad.item(),
                                 logp=logp.tolist(),head=state.tolist())
                    print(json.dumps(entry,allow_nan=False),file=ledger,flush=True)
                    if (step+1)%8==0:
                        print(key,step+1,flush=True)
            np.savez_compressed(out/f'{key}.npz',actions=matrices)
            torch.save(dict(net=net.state_dict(),optimizer=opt.state_dict(),rng=rng.get_state(),
                            step=48,init=init,arm=arm),out/f'{key}.pt')


def _decision_eval(lib,out,models):
    import torch
    from agents.deployment.policy import decode_scores_original
    from simulation.reward import holding_cost,system_reward
    for seed in (8401,8402,8403,*PF_SEEDS):
        history,features = _decision_input(seed,models)
        tails = []
        windows,_,plan = joint_windows(seed,H,days=(0,),continuation=tails)
        _,rows,n,_ = windows[0]
        np.testing.assert_array_equal(history.history[-1].sum(0)/H,plan[0]['prior_rps'])
        short = rows[:rows['t'].searchsorted(60.)]
        record = dict(seed=seed,plan=plan[0],cohort=sha256(rows[:n].tobytes()).hexdigest(),
                      continuation=sha256(rows[n:].tobytes()+tails[0].tobytes()).hexdigest(),
                      short_trace=sha256(short.tobytes()).hexdigest(),arms={})
        old = None
        if seed in PF_SEEDS:
            old = json.loads((RESULTS/f'D_QUALITY_20261214/run01/quality-{seed}.json').read_text())
            if any(record[k]!=old[k] for k in ('cohort','continuation')) or old['history']!=plan[0]:
                raise ValueError('Archived demand mismatch')
        matrices,shorts,fulls = {},{},{}
        for init,pair in models.items():
            noise = torch.randn(896,generator=torch.Generator().manual_seed(init))
            for arm,net in [('base',pair['local'].base),*pair.items()]:
                with torch.no_grad():
                    mu = net(features[init])
                for mode,z in [('mean',mu),('draw',mu+.5*noise)]:
                    key = f'{arm}-{init}-{mode}'
                    x = decode_scores_original(z.numpy()).astype(np.uint8)
                    ident = sha256(x.tobytes()).hexdigest()
                    matrices[key] = x
                    result = dict(matrix=ident,replicas=int(x.sum()),
                                  prior=_supply(x,plan[0]['prior_rps']),
                                  observed=_supply(x,plan[0]['observed_rps']))
                    if ident not in shorts:
                        shorts[ident] = (key,_decision_tape(lib,x,short,60))
                    result['short_source'],result['short'] = shorts[ident]
                    if mode=='mean':
                        if old and arm=='base':
                            known = old['arms'][f'i{init}_mean']
                            if ident!=known['matrix'] or not known['aware']:
                                raise ValueError('Archived control differs')
                            fulls[ident] = ('archive',known['physical'])
                        if ident not in fulls:
                            fulls[ident] = (key,pf_replay(lib,x,rows,n,tails[0],H,True))
                        result['full_source'],g = fulls[ident]
                        result['full'] = g
                        result['holding'] = holding_cost(x)
                        result['reward'] = system_reward(g['mean']/1000,result['holding']) if g['complete'] else None
                        print(seed,key,round(result['observed']['ratio'],3),g.get('mean',g.get('reason')),flush=True)
                    record['arms'][key] = result
                    (out/f'eval-{seed}.json').write_text(json.dumps(record,indent=2,allow_nan=False))
        np.savez_compressed(out/f'eval-{seed}.npz',**matrices)


def d_decision(lib,out,source,meta):
    import torch
    torch.set_num_threads(1)
    models = {i:{arm:_decision_model(source,i,arm) for arm in ('local','peers')} for i in (13,14)}
    meta.update(study='d-decision',probe='8a7d0e345d79f603e94c2da8881314eb1562561a',
                numpy=np.__version__,torch=torch.__version__,training_seconds=10,updates=48,
                train_seeds=list(range(8301,8309)),test_seeds=[8401,8402,8403],known=PF_SEEDS)
    (out/'manifest.json').write_text(json.dumps(meta,indent=2))
    _decision_fit(lib,out,models)
    _decision_eval(lib,out,models)


TRANSFER_ARCHIVE = '46676aa13c1702d09ba8d23ab5a6f89f88ebd87c'
TRANSFER_COLUMNS = ('all', 0, 5, 6, 8, 9, 11)


def _legacy_pair(pair):
    """Verify one two-window finite difference in the historical cost convention."""
    pos, neg = pair['plus'], pair['minus']
    for key in ('trace', 'requests', 'prefix'):
        if pos[key] != neg[key]:
            raise ValueError(f'Legacy pair mismatch: {key}')
    if len(pos['prefix']) != pair['opening'] - 1:
        raise ValueError('Invalid historical opening')
    masks = []
    for arm in (pos, neg):
        for key in ('trace', 'requests', 'holding', 'switching', 'penalized_ms', 'rewards_by_period'):
            if len(arm[key]) != 2:
                raise ValueError('Expected two historical windows')
        reward = -0.01*np.asarray(arm['penalized_ms']) - arm['holding'] - arm['switching']
        if not np.isfinite(reward).all() or arm['switching'][1] != 0:
            raise ValueError('Invalid historical hold')
        np.testing.assert_allclose(reward, arm['rewards_by_period'], rtol=0, atol=1e-9)
        np.testing.assert_allclose(reward.mean(), arm['reward'], rtol=0, atol=1e-9)
        mask = np.unpackbits(np.frombuffer(bytes.fromhex(arm['matrix']), np.uint8)).reshape(28, 32)
        if not mask.any(1).all():
            raise ValueError('Missing historical stage')
        masks.append(mask)
    delta = pos['reward'] - neg['reward']
    if np.array_equal(*masks) and delta != 0.:
        raise ValueError('Identical legacy actions with different rewards')
    np.testing.assert_allclose(delta, pair['reward_delta'], rtol=0, atol=1e-9)
    return dict(delta=delta, bits=int(np.count_nonzero(masks[0] != masks[1])),
                copies=int(masks[0].sum()) - int(masks[1].sum()))


def _legacy_steps():
    """Read only the pinned training receipts. Never import or execute old code."""
    files, steps, pairs, traces = {}, {}, [], set()
    for seed in range(20261113, 20261118):
        def read_rows(name):
            path = f'runs/results/DST_cold_v2_4400/training/workers/paired/{seed}/{name}.jsonl'
            data = subprocess.check_output(['git', 'show', f'{TRANSFER_ARCHIVE}:{path}'], cwd=PROJECT)
            files[path] = sha256(data).hexdigest()
            return [json.loads(line) for line in data.splitlines()]

        updates = read_rows('online_deployment')[:4]
        ledger = read_rows('direct_deployment_pairs')
        if [u['gs'] for u in updates] != [32, 64, 112, 144]:
            raise ValueError('Missing historical update')
        for u in updates:
            rows = [p for p in ledger if (p['cycle'], p['period']) == (u['cycle'], u['period'])]
            if tuple(u['directions']) != TRANSFER_COLUMNS or len(rows) != 14 or len(u['cases']) != 2:
                raise ValueError('Historical direction mismatch')
            deltas = []
            for j, row in enumerate(rows):
                opening, col = divmod(j, 7)
                feature = 'all' if row['feature'] is None else row['feature']
                if (row['case'], row['opening'], feature) != (
                        u['cases'][opening], opening+1, TRANSFER_COLUMNS[col]):
                    raise ValueError('Wrong opening or feature')
                result = _legacy_pair(row)
                for key in ('prefix', 'requests', 'trace'):
                    if row['plus'][key] != rows[7*opening]['plus'][key]:
                        raise ValueError('Inconsistent historical context')
                traces.add(tuple(row['plus']['trace']))
                pairs.append(dict(seed=seed, gs=u['gs'], case=row['case'], opening=opening+1,
                                  feature=feature, **result))
                deltas.append(result['delta'])
            np.testing.assert_allclose(np.reshape(deltas, (2, 7)), u['raw_reward_delta'], rtol=0, atol=1e-9)
        slope = np.array([u['slope_step'] for u in updates])
        finish = np.array([u['finish_step'] for u in updates])
        if (slope.shape != (4, 39) or not np.isfinite(slope).all() or not np.isfinite(finish).all()
                or np.any(slope[:, np.setdiff1d(np.arange(39), TRANSFER_COLUMNS[1:])])):
            raise ValueError('Unexpected historical step')
        steps[seed] = dict(slope=slope.sum(0).tolist(), finish=float(finish.sum()),
                           auxiliary_windows=sum(u['auxiliary_physical_windows'] for u in updates))
    summary = {}
    for column in TRANSFER_COLUMNS:
        group = [r for r in pairs if r['feature'] == column]
        delta = np.array([r['delta'] for r in group])
        summary[str(column)] = dict(positive=int((delta > 0).sum()), negative=int((delta < 0).sum()),
                                    median_delta=float(np.median(delta)),
                                    median_bits=float(np.median([r['bits'] for r in group])),
                                    median_copies=float(np.median([r['copies'] for r in group])))
    return dict(archive=TRANSFER_ARCHIVE, files=files, steps=steps, pairs=pairs,
                unique_two_window_traces=len(traces), summary=summary)


def _transfer_matrices(mean, features, steps):
    """All interventions precede decoding. No target traffic, search or action repair."""
    from agents.deployment.policy import decode_scores_original
    z = np.asarray(mean, dtype=np.float64).reshape(28, 32)
    cases = {'base': z, 'minus': z-.60, 'plus': z+.60, 'ceiling': z-z.min()+1.}
    for seed, step in steps.items():
        shift = features @ np.asarray(step['slope']) - step['finish']
        row = shift.mean(axis=1, keepdims=True)
        cases[f'full-{seed}'] = z + shift
        cases[f'row-{seed}'] = z + row
        cases[f'site-{seed}'] = z + (shift-row)
    actions = {key: decode_scores_original(value) for key, value in cases.items()}
    # At fixed order, the second pass extends the very same greedy prefix.
    for a, b in (('minus', 'base'), ('base', 'plus'), ('plus', 'ceiling')):
        if np.any(actions[a] & ~actions[b]):
            raise ValueError('Broken threshold nesting')
    return actions


def _transfer_report(actions, plans):
    from simulation.reward import holding_cost
    details, summary, cache = [], {}, {}
    for (init, seed), arms in actions.items():
        for name, x in arms.items():
            ident = sha256(x.tobytes()).hexdigest()
            others = [s for s in plans if s != seed]
            row = dict(init=init, seed=seed, arm=name, matrix=ident, copies=int(x.sum()),
                       bits=int(np.count_nonzero(x != arms['base'])), holding=holding_cost(x),
                       wrong_bits={s: int(np.count_nonzero(x != actions[init,s][name])) for s in others})
            for period in ('prior', 'observed'):
                def bound(y):
                    key = (seed, period, y.tobytes())
                    if key not in cache:
                        cache[key] = _supply(y, plans[seed][period+'_rps'])
                    return cache[key]
                match = bound(x)
                wrong = {s: bound(actions[init,s][name])['ratio'] for s in others}
                row[period] = dict(**match, wrong=wrong, excess=max(0., match['ratio']-1.),
                                   wrong_excess=float(np.mean([max(0., v-1.) for v in wrong.values()])))
            details.append(row)
    for name in sorted({r['arm'] for r in details}):
        group = [r for r in details if r['arm'] == name]
        stats = dict(n=len(group), mean_bits=float(np.mean([r['bits'] for r in group])),
                     mean_copies=float(np.mean([r['copies'] for r in group])),
                     mean_holding=float(np.mean([r['holding'] for r in group])),
                     different_histories=sum(v > 0 for r in group for v in r['wrong_bits'].values()))
        for period in ('prior', 'observed'):
            cases = [r[period] for r in group]
            stats[period] = dict(over=sum(c['ratio'] > 1+1e-8 for c in cases),
                                 mean_excess=float(np.mean([c['excess'] for c in cases])),
                                 wrong_excess=float(np.mean([c['wrong_excess'] for c in cases])))
        summary[name] = stats
    return dict(summary=summary, details=details)


def d_transfer(source, out):
    import torch
    from agents.timing.policy import StrictP8
    torch.set_num_threads(1)
    legacy = _legacy_steps()
    proof = json.loads((source.parent/'verification.json').read_bytes())
    if proof['sha'] != '38c406eb7e180e4cb770090bbe93d9481754964b':
        raise ValueError('Expected the registered D_DECISION evidence')
    plans, actions, inputs, boots = {}, {}, {}, {}
    for seed in (*PF_SEEDS, 8401, 8402, 8403):
        path = source/f'eval-{seed}.json'
        data = path.read_bytes()
        inputs[path.name] = sha256(data).hexdigest()
        case = json.loads(data)
        if case['seed'] != seed or inputs[path.name] != proof['files']['run01/'+path.name]:
            raise ValueError('Mismatched D_DECISION record')
        plans[seed] = case['plan']
        history = _d_history(seed, plans[seed])
        for init in (13, 14):
            boot, f, z, base = _d_first_mean(StrictP8(init), seed, history)
            if not np.array_equal(boots.setdefault(init, boot), boot):
                raise ValueError('Bootstrap differs across histories')
            if sha256(base.tobytes()).hexdigest() != case['arms'][f'base-{init}-mean']['matrix']:
                raise ValueError('Original deterministic action mismatch')
            actions[init, seed] = _transfer_matrices(z, f.numpy(), legacy['steps'])
    report = _transfer_report(actions, plans)
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=PROJECT, text=True).strip()
    matrices = {f'{i}-{s}-{name}': x for (i,s), arms in actions.items() for name,x in arms.items()}
    np.savez_compressed(out/'actions.npz', **matrices)
    for name, obj in [('legacy', legacy), ('audit', report)]:
        (out/f'{name}.json').write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    meta = dict(study='D_TRANSFER_20261214', sha=commit, decision_sha=proof['sha'], inputs=inputs,
                archive=TRANSFER_ARCHIVE, histories=len(plans), states=len(actions), records=len(matrices),
                unique_matrices=len({x.tobytes() for x in matrices.values()}),
                history_seconds=H*len(plans), physical_seconds=0, updates=0, torch=torch.__version__,
                numpy=np.__version__, python=sys.version, files={
                    name: sha256((out/name).read_bytes()).hexdigest()
                    for name in ('actions.npz', 'legacy.json', 'audit.json')})
    (out/'manifest.json').write_text(json.dumps(meta, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(meta, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--holdout',action='store_true')
    parser.add_argument('--reference',type=Path,help='Also score prior winners on the planning seed')
    parser.add_argument('--holdout-seeds',type=int,nargs=3,default=[404,505,606])
    checks = parser.add_mutually_exclusive_group()
    checks.add_argument('--trace-study', action='store_true')
    checks.add_argument('--pf-value',action='store_true')
    checks.add_argument('--pf-summary',type=Path,metavar='VALUE_DIR')
    checks.add_argument('--d-quality',type=Path,metavar='CONTROLS_JSON')
    checks.add_argument('--d-output',type=Path,metavar='QUALITY_DIR')
    checks.add_argument('--d-competition',type=Path,metavar='QUALITY_DIR')
    checks.add_argument('--d-decision',type=Path,metavar='COMPETITION_DIR')
    checks.add_argument('--d-transfer',type=Path,metavar='DECISION_DIR',
                        help='Replay legacy D score changes offline, without any physical steps')
    checks.add_argument('--env-math', action='store_true',
                        help='Compute capacity and lifecycle bounds from archived counts only')
    checks.add_argument('--env-acceptance', choices=['smoke','formal','paired'],
                        help='ENV_IMPLEMENT01: continuous ENV_SPEC01 controls with exact settlement')
    checks.add_argument('--env-report', type=Path, metavar='RUN',
                        help='Read and independently verify a completed ENV_IMPLEMENT01 run')
    checks.add_argument('--env-demand', choices=['pilot','check'],
                        help='ENV_DEMAND01: paired service mix and serviceability check')
    checks.add_argument('--d15-storage', choices=['audit','run','mix'],
                        help='D15: storage eligibility audit and continuous paired reference validation')
    checks.add_argument('--d15-storage-report',type=Path,
                        help='D15: independent native checkpoint and input-stream verification')
    checks.add_argument('--d15-learning-audit', action='store_true',
                        help='D15: read-only value and action-design diagnosis on recorded D14 inputs')
    checks.add_argument('--d16-check',action='store_true',
                        help='D16: canonical action and independent prefix-value mechanism checks only')
    checks.add_argument('--d17-check',action='store_true',help='D17: global allocation and complete-return value checks')
    checks.add_argument('--d17-paired',action='store_true',help='D17: anchored value and separately scaled action effects')
    checks.add_argument('--d17-bounded',action='store_true',help='D17: physically bounded workload value prototype')
    checks.add_argument('--d17-gradient-check',action='store_true',help='D17: disposable score update from real paired complete returns')
    parser.add_argument('--d17-data',type=Path,help='Reuse trusted D17 complete-return data for a documented value diagnostic')
    parser.add_argument('--d17-validation',type=Path,help='Fresh held-out complete-return data for the frozen paired critic')
    parser.add_argument('--d17-frozen',type=Path,help='Evaluate saved paired critics without optimizer steps')
    parser.add_argument('--d17-extra-data',type=Path,help='Additional declared development data')
    parser.add_argument('--d17-actions',nargs='+',help='Preregistered diagnostic actions to execute')
    parser.add_argument('--d17-traffic',type=int,nargs='+',default=[127701,127702,127703])
    parser.add_argument('--d17-global-layouts',type=int,default=2)
    parser.add_argument('--d17-collect-only',action='store_true')
    checks.add_argument('--d06',choices=['check','run'],
                        help='D06_IMPL01: parallel placement and paired credit on MixDemand')
    checks.add_argument('--d09',action='store_true',
                        help='D09: short DirectMatrix training on MixDemand with fixed scheduling')
    checks.add_argument('--d12',action='store_true',help='D12: full-state autoregressive PPO, continuous physics')
    checks.add_argument('--d13-audit',type=Path,help='D13: read-only deployment policy audit of a D12 results directory')
    checks.add_argument('--d14',choices=['baseline','relational','no-chain','no-prefix'],help='D14: controlled deployment representation experiment')
    checks.add_argument('--d14-audit',nargs='+',type=Path,help='Read-only replay and reward audit of completed D14 work units')
    checks.add_argument('--d14-recover',nargs=2,type=Path,help='Recover a paired pre-update interrupted trajectory')
    parser.add_argument('--d14-until',type=float)
    parser.add_argument('--d13-library',type=Path)
    parser.add_argument('--d12-seed',type=int,default=20261215)
    parser.add_argument('--d12-traffic',type=int,default=127201)
    parser.add_argument('--d12-periods',type=int,default=8)
    parser.add_argument('--d12-seconds',type=float,default=600.)
    parser.add_argument('--d12-library',type=Path)
    parser.add_argument('--d12-resume',type=Path)
    parser.add_argument('--d12-checkpoint',type=Path)
    parser.add_argument('--d12-eval',action='store_true')
    checks.add_argument('--d08',choices=['check','run'],
                        help='D08_IMPL01: nominal and observed load input ablation')
    checks.add_argument('--d08-report',type=Path,metavar='RUN',
                        help='D08_IMPL01: verify archived outcomes and plot learning')
    checks.add_argument('--d06-review',type=Path,metavar='RUN',
                        help='D06_IMPL01: check archived actions, input streams and feedback')
    checks.add_argument('--window-study', type=Path, metavar='TRACE_DIR')
    checks.add_argument('--deployment-value', type=Path, metavar='DEMAND_ROUND')
    checks.add_argument('--work-study', type=Path, metavar='TRACE_DIR')
    checks.add_argument('--joint-capacity', choices=['screen','holdout'])
    checks.add_argument('--regional-load', choices=['screen','holdout'])
    checks.add_argument('--balanced-screen', action='store_true')
    checks.add_argument('--match-screen',action='store_true')
    checks.add_argument('--final-check',type=Path,metavar='PRIOR_HOLDOUT')
    checks.add_argument('--observe-latency',type=Path,metavar='FINAL_CHECK',
                        help='Observe 6401 to completion without cancellation, no training')
    checks.add_argument('--audit-d',type=Path,nargs=2,metavar=('FINAL_CHECK','PRIOR_HOLDOUT'),
                        help='Reprice archived results and inspect untrained D, no simulation')
    parser.add_argument('--ablate-d-bias',action='store_true',help='Audit only, on a temporary D copy')
    checks.add_argument('--match-holdout',type=Path,metavar='SCREEN_DIR')
    parser.add_argument('--recheck',type=Path,metavar='BALANCED_HOLDOUT')
    checks.add_argument('--balanced-holdout',type=Path,metavar='SCREEN_DIR')
    checks.add_argument('--regional-report',type=Path,metavar='HOLDOUT_DIR')
    parser.add_argument('--regional-screen',type=Path,metavar='SCREEN_DIR')
    checks.add_argument('--communication', type=Path, metavar='C_SCREEN_DIR')
    checks.add_argument('--value-report', type=Path, nargs=2, metavar=('DEMAND_ROUND','PAIRED'))
    checks.add_argument('--scheduler-study', type=Path, nargs=2, metavar=('TRACE_DIR','LAYOUTS'))
    parser.add_argument('--frozen-scheduler', type=Path)
    checks.add_argument('--capacity-check',type=Path)
    checks.add_argument('--cross-check',type=Path,help='Freeze each SD layout on the first holdout seed')
    args = parser.parse_args()
    if args.ablate_d_bias and not args.audit_d:
        parser.error('--ablate-d-bias requires --audit-d')
    if args.recheck and not args.match_holdout:
        parser.error('Use --recheck with --match-holdout')
    if (args.regional_load=='holdout') != bool(args.regional_screen):
        parser.error('Use --regional-screen only and always with --regional-load holdout')
    if len(set(args.holdout_seeds + [41,101,202,303,700,701,702])) != 10:
        parser.error('Use three distinct holdouts disjoint from selection and prior seeds')
    if args.reference and (args.cross_check or args.capacity_check):
        parser.error('Reference layouts are only used in paired selection')
    out = args.output
    out.mkdir(parents=True,exist_ok=False)
    if args.d06:
        from comparison.d06 import run
        return run(out,args.d06)
    if args.d09:
        from comparison.d09 import run
        return run(out)
    if args.d13_audit:
        from comparison.d09 import audit_deployment
        if not args.d13_library:parser.error('--d13-audit requires --d13-library')
        return audit_deployment(out,args.d13_audit,args.d13_library)
    if args.d14_recover:
        from comparison.d09 import recover_paired_work_check
        if not args.d12_library or args.d14_until is None:parser.error('Recovery requires library and physical target')
        return recover_paired_work_check(out,args.d14_recover,args.d12_library,args.d14_until)
    if args.d14_audit:
        from comparison.d09 import audit_continuous_runs
        if not args.d12_library:parser.error('--d14-audit requires --d12-library')
        return audit_continuous_runs(out,args.d14_audit,args.d12_library)
    if args.d12 or args.d14:
        from comparison.d09 import run_continuous
        if args.d12_periods<1 or args.d12_seconds<=0:parser.error('Invalid D12 budget')
        return run_continuous(out,args)
    if args.d08:
        from comparison.d08 import run
        return run(out,args.d08)
    if args.d08_report:
        from comparison.d08_report import report
        return report(args.d08_report,out)
    if args.d06_review:
        from comparison.d06_review import verify
        return verify(args.d06_review,out)
    if args.env_demand:
        from comparison.env_mix import run
        return run(out,args.env_demand)
    if args.d15_storage:
        from comparison.env_mix import storage_run
        return storage_run(out,args.d15_storage)
    if args.d15_learning_audit:
        from comparison.d09 import audit_learning_design
        return audit_learning_design(out)
    if args.d15_storage_report:
        from comparison.env_mix import storage_verify
        return storage_verify(out,args.d15_storage_report)
    if args.d17_check:
        from comparison.d09 import verify_global_value
        if not args.d12_library:parser.error('--d17-check requires --d12-library')
        return verify_global_value(out,args.d12_library,args.d17_data,args.d17_traffic,args.d17_global_layouts,args.d17_collect_only,args.d17_actions)
    if args.d17_gradient_check:
        from comparison.d09 import verify_real_return_gradient
        return verify_real_return_gradient(out)
    if args.d17_bounded:
        from comparison.d09 import fit_workload_value
        if not args.d17_data:parser.error('--d17-bounded requires --d17-data')
        return fit_workload_value(out,args.d17_data,args.d17_extra_data,args.d17_validation,args.d17_frozen)
    if args.d17_paired:
        from comparison.d09 import fit_contrast_value
        if not args.d17_data:parser.error('--d17-paired requires --d17-data')
        return fit_contrast_value(out,args.d17_data,args.d17_validation,args.d17_frozen)
    if args.d16_check:
        from comparison.d09 import verify_canonical_prototype
        if not args.d12_library:parser.error('--d16-check requires --d12-library')
        return verify_canonical_prototype(out,args.d12_library)
    if args.env_report:
        from comparison.env_report import verify
        return verify(args.env_report, out)
    if args.env_acceptance:
        if args.env_acceptance == 'paired':
            from comparison.env_pairs import replay
            return replay(out)
        from comparison.env_acceptance import evaluate
        return evaluate(out, args.env_acceptance)
    if args.env_math:
        from comparison.environment_math import run as math_review
        return math_review(out, flow_bound)
    if args.audit_d:
        return deployment_audit(*args.audit_d,out,bias_ablation=args.ablate_d_bias)
    if args.d_output:
        return d_output_audit(args.d_output,out)
    if args.d_transfer:
        return d_transfer(args.d_transfer,out)
    if args.pf_summary:
        return pf_summary(args.pf_summary,out)
    if args.regional_report:
        prior = json.loads((args.regional_report/'manifest.json').read_text())
        if prior['physical_config']!=E or prior['services']!=S or prior['study']!='holdout':
            raise ValueError('Holdout configuration mismatch')
        report = dict(analysis_sha=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                      physical_sha=prior['sha'],records=regional_report(args.regional_report,prior['seeds']),
                      persistence=[persistence_report(args.regional_report,s) for s in prior['seeds']])
        if tuple(prior['seeds']) in (BALANCED_SEEDS,MATCH_SEEDS):
            report['audit'] = balanced_audit(args.regional_report,prior['seeds'])
        if tuple(prior['seeds'])==MATCH_SEEDS and prior.get('reference'):
            report['paired'] = paired_resource_report(args.regional_report,Path(prior['reference']))
        (out/'capacity.json').write_text(json.dumps(report,indent=2))
        return
    if args.value_report:
        old,paired = args.value_report
        report = deployment_report(old,paired)
        report['analysis_commit'] = subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
        report['physical_commit'] = json.loads((paired/'manifest.json').read_text())['sha']
        (out/'summary.json').write_text(json.dumps(report,indent=2))
        return
    if args.trace_study:
        return trace_study(out)
    if args.scheduler_study:
        folder, layouts = args.scheduler_study
        meta = dict(sha=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                    sources=validate_configuration()['source_sha256'], layouts=str(layouts))
        (out/'manifest.json').write_text(json.dumps(meta,indent=2))
        return scheduling_study(folder,out,layouts,args.frozen_scheduler)
    lib,meta = build(out)
    meta['sha'] = subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    if args.pf_value:
        return pf_value(lib,out,meta)
    if args.d_quality:
        return d_quality(lib,out,args.d_quality,meta)
    if args.d_competition:
        return d_competition(lib,out,args.d_competition,meta)
    if args.d_decision:
        return d_decision(lib,out,args.d_decision,meta)
    if args.observe_latency:
        return observe_latency(lib,out,args.observe_latency,meta)
    if args.balanced_holdout:
        prior = json.loads((args.balanced_holdout/'manifest.json').read_text())
        selected = json.loads((args.balanced_holdout/'selection.json').read_text())['selected']
        keys = set(E)-{'ram_node','ssd_node'}
        if (prior['study']!='balanced-screen' or prior['services']!=S or
                any(prior['physical_config'][k]!=E[k] for k in keys) or
                not np.array_equal(NODE,balanced_nodes()[selected])):
            raise ValueError('Active configuration differs from the frozen design')
        meta.update(study='holdout',days=DAYS,seeds=BALANCED_SEEDS,screen_sha=prior['sha'],
                    profile=selected,numpy=np.__version__,physical_config=E,services=S)
        (out/'manifest.json').write_text(json.dumps(meta,indent=2))
        window_study(lib,None,out,joint='regional',regional_seeds=BALANCED_SEEDS)
        regional_persistence(lib,out,BALANCED_SEEDS)
        return continuous_check(lib,out)
    if args.final_check:
        return final_check(lib,out,args.final_check,meta)
    if args.match_holdout:
        return match_holdout(lib,out,args.match_holdout,args.recheck,meta)
    if args.match_screen:
        meta.update(study='match-screen',days=DAYS,seeds=SEEDS,
                    numpy=np.__version__,physical_config=E,services=S)
        (out/'manifest.json').write_text(json.dumps(meta,indent=2))
        return match_screen(lib,out)
    if args.balanced_screen:
        meta.update(study='balanced-screen',days=DAYS,seeds=SEEDS,
                    numpy=np.__version__,physical_config=E,services=S)
        (out/'manifest.json').write_text(json.dumps(meta,indent=2))
        return balanced_screen(lib,out)
    if args.regional_load:
        screen = args.regional_load=='screen'
        if not screen:
            prior = json.loads((args.regional_screen/'manifest.json').read_text())
            if prior['physical_config']!=E or prior['services']!=S or prior['study']!='screen':
                raise ValueError('Screen configuration mismatch')
            decision = json.loads((args.regional_screen/'screen.json').read_text())
            key = decision['selected']
            variants = {f'ram{r}-ssd{s}':regional_nodes(r,s) for r,s in product(range(2),repeat=2)}
            nodes = variants[key]
            meta.update(screen_sha=prior['sha'],profile=key,node_capacity=nodes.tolist(),
                        eligible=decision['eligible'])
        meta.update(study=args.regional_load,days=DAYS,seeds=SEEDS if screen else REGIONAL_SEEDS,
                    numpy=np.__version__,physical_config=E,services=S)
        (out/'manifest.json').write_text(json.dumps(meta,indent=2))
        if screen:
            return regional_screen(lib,out)
        window_study(lib,None,out,joint='regional',nodes=nodes)
        return regional_persistence(lib,out)
    if args.communication:
        (out/'manifest.json').write_text(json.dumps(meta,indent=2))
        return communication_study(lib,args.communication,out)
    if args.joint_capacity:
        meta.update(study=args.joint_capacity,days=DAYS,seeds=(
            [2401,2402,2403] if args.joint_capacity=='holdout' else SEEDS),
            numpy=np.__version__,physical_config=E,services=S)
        (out/'manifest.json').write_text(json.dumps(meta,indent=2))
        return window_study(lib,None,out,joint=args.joint_capacity)
    if args.work_study:
        meta.update(seeds=SEEDS,days=DAYS,traces=str(args.work_study),work=S['work'])
        (out/'manifest.json').write_text(json.dumps(meta,indent=2))
        return window_study(lib,args.work_study,out,stratified=True)
    if args.deployment_value:
        folder = args.deployment_value/'traces'
        meta.update(seeds=SEEDS,days=DAYS,traces=str(folder),old_results=str(args.deployment_value/'windows'))
        (out/'manifest.json').write_text(json.dumps(meta,indent=2))
        for label,nodes in [('baseline',NODE),('swap',swap_ssd())]:
            window_study(lib,folder,out/label,nodes=nodes,stratified=True)
        return
    if args.window_study:
        meta.update(seeds=SEEDS, days=DAYS, traces=str(args.window_study))
        (out/'manifest.json').write_text(json.dumps(meta,indent=2))
        return window_study(lib,args.window_study,out)
    meta['seeds'] = [101,202,303] + (args.holdout_seeds if args.holdout else [])
    if args.cross_check:
        meta['seeds'] = args.holdout_seeds[:1]
    source = args.cross_check or args.capacity_check or args.reference
    if source:
        meta['mask_source_sha256'] = sha256(source.read_bytes()).hexdigest()
    meta['numpy'] = np.__version__
    meta['python'] = sys.version
    (out/'manifest.json').write_text(json.dumps(meta,indent=2))
    if args.cross_check:
        with np.load(args.cross_check,allow_pickle=False) as f:
            layouts = {f'fixed{j}':np.stack([x]*4) for j,x in enumerate(f['SD'])}
        for x in layouts.values():
            validate(x[0],False)
    elif args.capacity_check:
        layouts = capacity_check(args.capacity_check)
        np.savez_compressed(out/'masks.npz',**layouts)
    else:
        layouts = select(lib,out,args.reference)
        layouts['rotated'] = np.roll(layouts['SD'],1,axis=0)
    for seed in meta['seeds']:
        d = demand(seed)
        digest = sha256(b''.join(a.tobytes() for a in d)).hexdigest()
        result = dict(seed=seed,traffic=digest,arms={})
        for arm,x in layouts.items():
            r = run(lib,d,x)
            result['arms'][arm] = r
            g = r['overall']
            print(seed,arm,'mean, capped, timeout%, comm%',
                  *(round(v,3) for v in [g['mean'],g['capped'],100*g['timeout']/g['arrivals'],100*g['share']]),
                  flush=True)
        (out/f'seed-{seed}.json').write_text(json.dumps(result,indent=2))


if __name__ == '__main__':
    main()
