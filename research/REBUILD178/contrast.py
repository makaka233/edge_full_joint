"""Isolated, post-training matched interventions on real 7200 s windows.

No candidate in this module is returned to the policy or to its training
loop. Controls are constructed before seeing any simulated costs. The
random walks are diagnostic perturbations, not uniform samples of feasible
matrices, single-bit effects, or tests of a globally optimal replica count.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import subprocess
from time import monotonic

import numpy as np
import torch

from agents.policy178 import Policy
from training.flow178 import ROOT, World, engine


def directory(name):
    d = ROOT / name
    if (not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', name) or
            name.endswith('.') or d.resolve().parent != ROOT.resolve()):
        raise ValueError('Expected a run name under REBUILD178')
    return d


def write(path, data):
    with path.open('x', encoding='utf8') as f:
        json.dump(data, f, allow_nan=False, indent=2)


def location(x, req, cap, rng):
    """Transpose complete columns. Preserve even the stage co-location pattern."""
    n = x.shape[1]
    used = x.T @ req
    fits = (used[:, None, :] <= cap[None, :, :]).all(2)
    different = (x.T[:, None, :] != x.T[None, :, :]).any(2)
    left, right = np.triu_indices(n, 1)
    origin = np.arange(n)
    distinct = None
    for _ in range(4*n):
        i, j = origin[left], origin[right]
        feasible = np.flatnonzero(fits[i, right] & fits[j, left] & different[i, j])
        if not len(feasible):
            break
        pos = rng.choice(feasible)
        u,v = left[pos],right[pos]
        origin[u],origin[v] = origin[v],origin[u]
        if different[origin, np.arange(n)].any():
            distinct = origin.copy()
    if distinct is None:
        return None, 'no distinct feasible column transposition'
    return x[:, distinct], distinct.tolist()


def identity(x, req, cap, rng):
    """Swap two stage identities on opposite corners of a binary rectangle."""
    a,b = np.triu_indices(x.shape[0], 1)
    same = (req[a] == req[b]).all(1)
    a,b = a[same],b[same]
    y = x.copy()
    switches = []
    last = 0
    for _ in range(int(x.sum())):
        available = y[a] > y[b]
        reverse = y[a] < y[b]
        possible = np.flatnonzero(available.any(1) & reverse.any(1))
        if not len(possible):
            break
        k = rng.choice(possible)
        u = rng.choice(np.flatnonzero(available[k]))
        v = rng.choice(np.flatnonzero(reverse[k]))
        i,j = a[k],b[k]
        y[i,u], y[j,v], y[i,v], y[j,u] = 0, 0, 1, 1
        switches.append([int(i),int(j),int(u),int(v)])
        if not np.array_equal(y, x):
            last = len(switches)
            distinct = y.copy()
    if not last:
        return None, 'no equal-resource stage pair has two exchangeable hosts'
    return distinct, switches[:last]


def validate(x, variant, original, req, cap):
    if x.shape != original.shape or not np.isin(x,[0,1]).all() or not x.any(1).all():
        raise RuntimeError('invalid placement or missing stage')
    if not np.array_equal(x.sum(1), original.sum(1)) or (x.T @ req > cap).any():
        raise RuntimeError('replicas or physical feasibility violated')
    if variant != 'policy' and np.array_equal(x, original):
        raise RuntimeError('identical control')
    if variant == 'location' and sorted(map(tuple, x.T)) != sorted(map(tuple, original.T)):
        raise RuntimeError('column multiset changed')
    if variant == 'identity':
        if not np.array_equal(x.T @ req, original.T @ req):
            raise RuntimeError('RAM/SSD occupancy changed')
        for r in np.unique(req,axis=0):
            group = (req == r).all(1)
            if not np.array_equal(x[group].sum(0), original[group].sum(0)):
                raise RuntimeError('resource equivalence class occupancy changed')


def record(directory, env, x, original, req, cap, meta, action=None):
    variant = meta['variant']
    validate(x, variant, original, req, cap)
    y = env.step(x)
    if not y['done'] or y['pending'] or not y['arrived'] or y['completed'] != y['arrived']:
        raise RuntimeError('incomplete natural settlement')
    fp = np.asarray(env.fingerprint(), dtype=np.uint64)
    counts = x.sum(1)
    used = x.T @ req
    trace = directory / f"{meta['seed']}_{variant}_{meta['repeat']:03d}.npz"
    extras = {} if action is None else {k: action[k] for k in ('actions','logp','z','logz')}
    with trace.open('xb') as f:
        np.savez_compressed(f, x=x, counts=counts, used=used, capacities=cap, requirements=req,
                            fingerprint=fp, **extras, **{k: y[k] for k in
                            ['feedback','od','completed_stage','served','boundary_dwell',
                             'dwell','cost','tail','time','arrived','completed','boundary_pending']})
    d = y['dwell']
    return dict(meta, trace=trace.name, replicas=int(x.sum()), counts=counts.tolist(),
                changed_bits=int(np.count_nonzero(x != original)),
                changed_stages=int((x != original).any(1).sum()),
                occupancy_changes=int(((original.T @ req) != used).any(1).sum()),
                input_hash=int(fp[0]), arrived=int(y['arrived']), completed=int(y['completed']),
                boundary_pending=int(y['boundary_pending']), pending=int(y['pending']),
                cpu_s=float(d[:704].sum()), wire_s=float(d[704:2992].sum()),
                access_s=float(d[2992:].sum()), request_s=float(y['cost']),
                tail_s=float(y['tail']), mean_s=float(y['cost']/y['arrived']), valid=True)

@torch.no_grad()
def scene(directory, dll, model, seed, repeats, deadline):
    draw = int(np.random.SeedSequence([178, seed, 0]).generate_state(1)[0])
    records = []
    file = directory / f'{seed}.jsonl'

    def emit(row):
        records.append(row)
        with file.open('a', encoding='utf8') as stream:
            stream.write(json.dumps(row, allow_nan=False)+'\n')

    if monotonic() >= deadline:
        emit(dict(seed=seed, valid=False, variant='policy', reason='time limit'))
        return records
    with World(dll, seed, 1) as env:
        state = env.observe()
        req,cap = state['stages'][:,6:8],state['nodes'][:,1:3]
        action = model.draw(state, draw, None)
        x = action['x']
        planned = []
        for r in range(repeats):
            for k, perturb in enumerate((location,identity),start=1):
                tag = [178,seed,0,r,k]
                p, detail = perturb(x, req, cap, np.random.default_rng(np.random.SeedSequence(tag)))
                meta = dict(seed=seed, variant=perturb.__name__, repeat=r, draw=draw, random_seed=tag)
                if p is not None:
                    validate(p, perturb.__name__, x, req, cap)
                planned.append((meta,p,detail))
        base = record(directory, env, x, x, req, cap,
                      dict(seed=seed, variant='policy',repeat=0,draw=draw),action)
        emit(base)
    for meta,p,detail in planned:
        if p is None:
            emit(dict(meta, valid=False, reason=detail))
            continue
        if monotonic() >= deadline:
            emit(dict(meta, valid=False, reason='time limit'))
            continue
        # Reinitialize from the same seed and verify every initial observable.
        with World(dll,seed,1) as branch:
            obs = branch.observe()
            if obs.keys()!=state.keys() or any(not np.array_equal(obs[key],state[key])
                                                 for key in obs):
                raise RuntimeError('initial state changed')
            other = record(directory,branch,p,x,req,cap,dict(meta, transform=detail))
            if any(base[k] != other[k] for k in ('input_hash','arrived')):
                raise RuntimeError('external requests changed')
            other['delta_s'] = other['mean_s'] - base['mean_s']
            emit(other)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',required=True)
    parser.add_argument('--step',required=True,type=int)
    parser.add_argument('--run',required=True)
    parser.add_argument('--seeds',nargs='+',required=True,type=int)
    parser.add_argument('--repeats',type=int,default=1)
    parser.add_argument('--seconds',type=int,default=600)
    parser.add_argument('--workers',type=int,choices=(1,2,3),default=1)
    a = parser.parse_args()
    if min(a.seeds+[a.step])<0 or len(set(a.seeds))!=len(a.seeds) or min(a.seconds,a.repeats)<=0:
        parser.error('Expected distinct scenario seeds, nonnegative step, positive budget and repeats')
    start = monotonic()
    source,out = directory(a.source),directory(a.run)
    checkpoint = source / f'step_{a.step:04d}.pt'
    if checkpoint.resolve().parent != source.resolve():
        raise ValueError('invalid weights')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    dll = engine()
    state = torch.load(checkpoint,map_location='cpu',weights_only=True)['net']
    policy = Policy(route='anneal' in state)
    policy.load_state_dict(state)
    policy.eval().requires_grad_(False)
    out.mkdir(exist_ok=False)
    sha = subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    write(out/'run.json',dict(args=vars(a),commit=sha,
              script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              weight_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
              dll_sha256=hashlib.sha256(dll.read_bytes()).hexdigest(),
              window_s=7200,settlement=True,
              draw='uint32 seed from SeedSequence([178, scenario, 0])',
              delta_s='control mean response time minus original mean response time',
              transform='location stores source column indices, identity stores (i,j,u,v) switches'))
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        tasks = [pool.submit(scene,out,dll,policy,seed,a.repeats,start+a.seconds) for seed in a.seeds]
        rows = [r for future in tasks for r in future.result()]
    expected=len(a.seeds)*(1+2*a.repeats)
    valid=sum(int(r['valid']) for r in rows)
    summary=dict(complete=valid==expected,expected=expected,valid=valid,
                 seconds=monotonic()-start, records=rows)
    write(out/'summary.json',summary)
    print(json.dumps({k:v for k,v in summary.items() if k!='records'}))


if __name__=='__main__':
    main()
