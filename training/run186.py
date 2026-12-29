"""Asynchronous open arrivals, pooled resource sharing. Fresh starts only."""
import argparse
from pathlib import Path
from functools import partial
from threading import BoundedSemaphore
from time import monotonic
import numpy as np
import torch

from simulation.catalog185 import table185
from training.eval180 import _digest, _directory, _publish
from training.flow185 import ROOT as ENGINE_ROOT, World, digest, engine
from training.run178 import clock, json_data, uniform_seed
from training.run180 import BLOCKS, HORIZON, iterate
from training.run185 import Trial, provenance as physical_provenance

ROOT = ENGINE_ROOT.parent / 'REBUILD186'
DEV_SEEDS = (186811, 186812, 186813)
MAIN_SEEDS = (186921, 186922, 186923)


def provenance(dll):
    meta = physical_provenance(dll)
    for path in ('training/run186.py', 'training/eval186.py'):
        meta['sources'][path] = _digest(Path(path))
    meta.update(arrival_process='asynchronous', physical_mode=8)
    return meta


def main(entry):
    p=argparse.ArgumentParser()
    p.add_argument('command',choices=['train186','verify186'])
    p.add_argument('--run',required=True)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--variant',choices=['graph','pair','blind'],required=True)
    p.add_argument('--updates',type=int,default=1536)
    p.add_argument('--mode',type=int,default=8,choices=[8])
    p.add_argument('--workers',type=int,default=5,
                   help='maximum simultaneous native steps (four scoring branches plus one carry)')
    args=p.parse_args(entry)
    if args.workers<1:
        p.error('workers must be positive')
    if args.seed<0 or not 1<=args.updates<=4096:
        p.error('expected positive horizon and nonnegative seed')
    check=args.command=='verify186'
    if check:
        args.updates=2
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    folder=_directory(ROOT,args.run)
    if folder.exists():
        raise FileExistsError(folder)
    dll=engine()
    folder.mkdir(parents=True)
    tag=uniform_seed(186,args.seed,0,2)
    trial=Trial(tag,args.variant)
    meta=provenance(dll)
    scenes=[uniform_seed(186,args.seed,k,0) for k in range((args.updates+BLOCKS-1)//BLOCKS)]
    reserved=set(DEV_SEEDS+MAIN_SEEDS)
    if len(set(scenes))!=len(scenes) or set(scenes)&reserved:
        raise ValueError('external seed collision')
    initial=trial.checkpoint(folder)
    meta.update(init='random',parameters=sum(z.numel() for z in trial.net.parameters()),
                config=vars(args),initial_seed=tag,scenes=scenes,rng_experiment=186,
                initial_sha256=_digest(folder/initial))
    _publish(folder/'run.json',meta)
    current=previous=None
    # The fixed four-arm experiment and independent carry are unaffected
    # by lowering the concurrency limit. All forks share this gate.
    gate=BoundedSemaphore(args.workers) if args.workers<5 else None
    table=table185()
    if digest(table)!=meta['table_sha256']:
        raise ValueError('workload changed during startup')
    factory=partial(World,mode=args.mode,work_gate=gate,table=table)
    t0=monotonic()
    try:
        for k in range(1,args.updates+1):
            row,current,previous=iterate(trial,dll,folder,args,current,previous,
                                         world=factory,experiment=186)
            if row['seed']!=scenes[(k-1)//BLOCKS] or row['length']!=4*HORIZON:
                raise ArithmeticError('unexpected scene or realized interaction budget')
            row.update(elapsed=monotonic()-t0,deployments=4*HORIZON*k,mode=args.mode,
                       checkpoint_sha256=_digest(folder/row['checkpoint']),
                       trace_sha256=_digest(folder/row['trace']))
            json_data(folder/'updates.jsonl',row,True)
            json_data(folder/'latest.json',row)
            print(k,row['mean_s'],row['pending_peak'],row['mean_k'],row['replay'],
                  int(row['elapsed']),flush=True)
            if check:
                from agents.policy185 import load
                from training.run179 import read_tracks
                model=load(folder/f'step_{k-1:04d}.pt')
                for h in read_tracks(folder/row['trace']):
                    for r in h:
                        b=model.draw(r['s'],r['seed'],r['prev'],r['sign'],categorical_seed=r['category'])
                        for key in ('logp','logz','x','z','actions'):
                            np.testing.assert_array_equal(r['action'][key],b[key])
    finally:
        if current is not None:
            current.close()
    _publish(folder/'complete.json',dict(steps=trial.k,deployments=trial.k*4*HORIZON,
                                         checkpoint_sha256=row['checkpoint_sha256'],
                                         elapsed=monotonic()-t0,ended=clock()))
