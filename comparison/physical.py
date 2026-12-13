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
GROUPS = ((0, 1, 7), (2, 6, 8), (3, 4), (5, 9))
CHAINS = S['services']
NODE = np.array([E['ram_node'], E['ssd_node']], dtype=float).T.copy()
STAGE = np.array([S['ram_stage'], S['ssd_stage']]).T.copy()
BUDGET = np.ascontiguousarray(np.concatenate((NODE.T.ravel(), STAGE.T.ravel())), dtype='d')
ARR = np.dtype([('t', 'd'), ('id', 'i4'), ('user', 'i8'), ('src', 'i4'), ('svc', 'i4')], align=True)
PLAN = np.dtype([('t', 'd'), ('src', 'i4'), ('svc', 'i4')])
ARMS = ['FD', 'SS', 'SD']


def build(out):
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
    cmd = cc + ['-std=c++17', '-O3', '-shared', 'comparison/physical.cpp', '-o', str(target)]
    if os.name != 'nt':
        cmd.append('-fPIC')
    subprocess.run(cmd, check=True)
    lib = C.CDLL(str(target))
    v, i, d = C.c_void_p, C.c_int, C.c_double
    for name, ret, args in [
        ('fast_create', v, [i]), ('fast_destroy', None, [v]), ('fast_set_layout', i, [v,v]),
        ('fast_add_arrivals', i, [v,v,i]), ('fast_advance', i, [v,d]),
        ('fast_verify', i, [v,v,v]), ('diagnostic_rows', i, [v,i,i,v]),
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


def validate(x, whole):
    if (x.shape != (28,32) or x.dtype != np.uint8 or not x.flags.c_contiguous
            or (x>1).any() or not x.any(1).all() or np.any(x.T@STAGE > NODE+1e-7)):
        raise ValueError('Infeasible placement')
    if whole and any(not np.all(x[c]==x[c[0]]) for c in CHAINS):
        raise ValueError('Incomplete service copy')


def initial(seed):
    rng = np.random.default_rng(seed)
    size = np.stack([STAGE[c].sum(0) for c in CHAINS])
    order = sorted(range(10), key=lambda s: np.all(NODE>=size[s],axis=1).sum())
    for _ in range(500):
        left = NODE.copy()
        x = np.zeros((28,32),dtype=np.uint8)
        for s in order:
            good = np.flatnonzero(np.all(left>=size[s],axis=1))
            if not len(good):
                break
            n = rng.choice(good)
            left[n] -= size[s]
            x[CHAINS[s],n] = 1
        else:
            validate(x, True)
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
    if not (done | (rows[:,0]==3)).all():
        raise ValueError('Unsettled requests')
    latency = rows[done,1]*1000
    parts = rows[done,2:]*1000
    if len(latency)==0 or not np.allclose(latency, parts.sum(1),rtol=0,atol=1e-6):
        raise ValueError('Delay accounting mismatch')
    valid = len(latency)
    mean = latency.mean()
    missed = len(rows)-valid
    return dict(arrivals=len(rows), completed=valid, timeout=missed,
                mean=mean, p95=np.percentile(latency,95), p99=np.percentile(latency,99),
                capped=(latency.sum()+1500*missed)/len(rows),
                native=(latency.sum()+11500*missed)/len(rows),
                wireless=parts[:,0].mean(), first=parts[:,1].mean(),
                between=parts[:,2].mean(), cpu=parts[:,3].mean(),
                share=parts[:,2].mean()/mean,
                services=[dict(n=int((services==s).sum()),timeout=int(((services==s)&~done).sum()),
                               parts_ms=parts[services[done]==s].sum(axis=0).tolist(),
                               completed_ms=float(rows[(services==s)&done,1].sum()*1000)) for s in range(10)])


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
        check(lib.fast_advance(engine,4*H+1.50001))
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
        # Guard reliability first when more than 1% of arrivals time out.
        return max(0,r['timeout']/r['arrivals']-.01),r['capped']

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
                n = a['t'].searchsorted(p*H+E['scoring_tail_seconds'])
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



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--holdout',action='store_true')
    parser.add_argument('--reference',type=Path,help='Also score prior winners on the planning seed')
    parser.add_argument('--holdout-seeds',type=int,nargs=3,default=[404,505,606])
    checks = parser.add_mutually_exclusive_group()
    checks.add_argument('--trace-study', action='store_true')
    checks.add_argument('--capacity-check',type=Path)
    checks.add_argument('--cross-check',type=Path,help='Freeze each SD layout on the first holdout seed')
    args = parser.parse_args()
    if len(set(args.holdout_seeds + [41,101,202,303,700,701,702])) != 10:
        parser.error('Use three distinct holdouts disjoint from selection and prior seeds')
    if args.reference and (args.cross_check or args.capacity_check):
        parser.error('Reference layouts are only used in paired selection')
    out = args.output
    out.mkdir(parents=True,exist_ok=False)
    if args.trace_study:
        return trace_study(out)
    lib,meta = build(out)
    meta['sha'] = subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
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
