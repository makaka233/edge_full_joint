"""Main program handlers for the paired 181 environment study."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import hashlib
import json
import math
from pathlib import Path
import subprocess
from time import monotonic

import numpy as np
import torch

from agents.policy181 import build, load
from training.flow181 import ROOT, World, digest, engine
from training.eval180 import _directory, _digest, _publish
from training.run178 import json_data, clock, uniform_seed
from training.run180 import Trial, iterate, snapshot_sources
from training.assess178 import _check_action


def revision():
    return subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()


def provenance(dll):
    more = ['simulation/agentd175_env.py', 'agents/policy181.py', 'training/flow181.py',
            'training/run181.py', 'training/verify181.py', 'training/eval180.py']
    return dict(version=revision(), dll=dll.name, dll_sha256=_digest(dll),
                sources={**snapshot_sources(), **{n: _digest(Path(n)) for n in more}},
                native=json.loads(dll.with_suffix('.json').read_text('utf8'))['sources'],
                started=clock(), torch=str(torch.__version__))


def train(args, folder, dll):
    tag = uniform_seed(181, args.seed, 0, 2)
    trial = Trial(tag, args.variant, build)
    meta = provenance(dll)
    scenes = [uniform_seed(181, args.seed, k, 0) for k in range((args.updates+3)//4)]
    if len(set(scenes)) != len(scenes):
        raise ValueError('duplicate scenario')
    meta.update(init='random', parameters=sum(p.numel() for p in trial.net.parameters()),
                config=vars(args), initial_seed=tag, scenes=scenes)
    _publish(folder/'run.json', meta)
    trial.checkpoint(folder)
    t0 = monotonic()
    current = previous = None
    factory = partial(World, mode=args.mode)
    try:
        for k in range(1, args.updates+1):
            row, current, previous = iterate(trial, dll, folder, args, current, previous,
                                             world=factory, experiment=181)
            row.update(elapsed=monotonic()-t0, deployments=12*k, mode=args.mode)
            json_data(folder/'updates.jsonl', row, True)
            json_data(folder/'latest.json', row)
            print(k, row['mean_s'], row['pending_peak'], row['mean_k'],
                  row['replay'], int(row['elapsed']), flush=True)
    finally:
        if current is not None:
            current.close()
    _publish(folder/'complete.json', dict(steps=trial.k, deployments=12*trial.k,
                                            elapsed=monotonic()-t0, ended=clock()))


@torch.no_grad()
def flow(folder, dll, actor, mode, seed, periods, fixed):
    # A single actor is read-only. Each worker owns native physics and its own action RNG.
    t0 = monotonic()
    name = f'm{mode}_s{seed}.jsonl'
    inputs = hashlib.sha256()
    total = np.zeros(3)
    elapsed = peak = severe = replicas = 0
    previous = None
    locked = None
    with World(dll, seed, periods, mode) as env, (folder/name).open('x', encoding='utf8') as out:
        for j in range(periods):
            s = env.observe()
            draw = uniform_seed(181, seed, j, 3)
            start = monotonic()
            if locked is None:
                action = actor.draw(s, draw, previous)
                _check_action(action)
                x = action['x']
                if fixed and j == 3:
                    locked = x.copy()
            else:
                x = locked
            elapsed += monotonic()-start
            y = previous = env.step(x)
            a = y['dwell']
            parts = np.array([a[:704].sum(), a[704:2992].sum(), a[2992:].sum()])
            total += parts
            fp = int(env.fingerprint()[0])
            state_hash = digest(s['nodes'], s['stages'], s['alpha'], s['beta'])
            inputs.update(f'{seed} {mode} {j} {draw} {fp} {y["arrived"]} {state_hash} {env.network_digest}\n'.encode())
            pending = int(y['boundary_pending'])
            severe += int(pending > 10000)
            peak = max(peak, pending)
            replicas += int(x.sum())
            row = dict(index=j, seed=seed, mode=mode, draw=draw, reused=bool(fixed and j>3),
                       arrived=int(y['arrived']), completed=int(y['completed']), pending=pending,
                       fingerprint=fp, frame=state_hash, network=env.network_digest,
                       cpu_capacity=s['nodes'][:, 0].sum(), x_hex=np.packbits(x).tobytes().hex(),
                       copies=x.sum(1).tolist(), request_s=float(y['cost']), parts=parts.tolist(),
                       tail_s=float(y['tail']), done=bool(y['done']))
            out.write(json.dumps(row, allow_nan=False)+'\n')
            out.flush()
        m = env.metrics()
        if (not m['done'] or m['pending'] or m['arrived'] != m['completed']
                or not math.isclose(total.sum(), m['delay'], rel_tol=2.e-8, abs_tol=1.e-5)):
            raise RuntimeError('unsettled cohort or incorrect accounting')
        q = env.latencies()
        return dict(mode=mode, seed=seed, n=m['arrived'], request_s=m['delay'],
                    mean_s=m['delay']/m['arrived'], peak=peak, severe=severe, parts=total.tolist(),
                    mean_k=replicas/periods, inputs=inputs.hexdigest(), path=name,
                    inference_s=elapsed, network=env.network_digest, seconds=monotonic()-t0,
                    **{k:q[k] for k in ('p95_s','p99_s','p999_s')})


def evaluate(args, folder, dll):
    src = ROOT.parent/('REBUILD180' if args.reference else 'REBUILD181')
    path = _directory(src, args.source)/f'step_{args.step:04d}.pt'
    actor = load(path)
    if args.temp is not None:
        actor.set_temperature(args.temp)
    modes = args.modes
    if (len(set(modes)) != len(modes) or len(set(args.seeds)) != len(args.seeds)
            or not all(s >= 0 for s in args.seeds)):
        raise ValueError('duplicate or invalid scenes')
    report = dict(**provenance(dll), config=vars(args), weight=_digest(path),
                  temperature=float(actor.temperature), variant=actor.variant)
    _publish(folder/'run.json', report)
    t0 = monotonic()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(flow,folder,dll,actor,m,s,args.periods,args.fixed)
                for s in args.seeds for m in modes]
        rows = []
        for job in jobs:
            result = job.result()
            result['sha256'] = _digest(folder/result['path'])
            rows.append(result)
            json_data(folder/'flows.jsonl', result, True)
            print(result['mode'],result['seed'],result['mean_s'],result['severe'],flush=True)
    if any(len({r['n'] for r in rows if r['seed']==s}) != 1 for s in args.seeds):
        raise RuntimeError('exogenous counts differ')
    agg = {}
    for mode in modes:
        group = [r for r in rows if r['mode']==mode]
        n = sum(r['n'] for r in group)
        agg[str(mode)] = dict(n=n, mean_s=math.fsum(r['request_s'] for r in group)/n,
                              peak=max(r['peak'] for r in group), severe=sum(r['severe'] for r in group),
                              parts_ms=(1000*np.array([r['parts'] for r in group]).sum(0)/n).tolist())
    _publish(folder/'summary.json', dict(**report, complete=True, flows=rows, aggregate=agg,
                                           seconds=monotonic()-t0))
    print(agg,flush=True)


def main(argv):
    p = argparse.ArgumentParser()
    p.add_argument('command', choices=['train181','evaluate181','verify181'])
    p.add_argument('--run',required=True)
    if argv[0] == 'evaluate181':
        p.add_argument('--source',required=True)
        p.add_argument('--reference',action='store_true',help='frozen REBUILD180 evaluator only')
        p.add_argument('--step',required=True,type=int)
        p.add_argument('--seeds',required=True,type=int,nargs='+')
        p.add_argument('--modes',type=int,nargs='+',choices=range(8),default=[7])
        p.add_argument('--periods',type=int,default=168)
        p.add_argument('--workers',type=int,default=3)
        p.add_argument('--temp',type=float)
        p.add_argument('--fixed',action='store_true',help='hold the fourth matrix for diagnostic use')
    else:
        p.add_argument('--seed',required=True,type=int)
        if argv[0] == 'train181':
            p.add_argument('--variant',choices=['gat','shared'],required=True)
            p.add_argument('--updates',type=int,default=512)
            p.add_argument('--mode',type=int,choices=range(8),default=7)
    args = p.parse_args(argv)
    if (getattr(args,'seed',0)<0 or any(getattr(args,k,1)<1 for k in ('periods','updates','workers'))
            or (getattr(args,'fixed',False) and args.periods < 5)):
        p.error('invalid run configuration')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    target = _directory(ROOT,args.run)
    if target.exists():
        raise FileExistsError(target)
    dll = engine()
    target.mkdir()
    if args.command == 'verify181':
        from training.verify181 import verify
        verify(dll,target,args.seed)
    elif args.command == 'train181':
        train(args,target,dll)
    else:
        evaluate(args,target,dll)
