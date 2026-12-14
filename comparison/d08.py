"""D08_IMPL01. Paired input ablation via the established physical entry."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import time

import numpy as np
import torch

from agents.deployment.d06 import Actor
from comparison.d06 import check, fingerprint, rollout
from comparison.d06_physical import Tape, connect
from comparison.env_acceptance import write
from comparison.physical import PROJECT, build
from training.d06 import Learner

VARIANTS = ('base','pressure')
INITS = (13,14)
TRAIN = tuple(range(126601,126617))
VALIDATION = tuple(range(126801,126805))
CONFIRM = tuple(range(126901,126905))
EPOCHS = tuple(range(9))


def model(seed,role,variant):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed+6000*role)
        return Actor(pressure=variant=='pressure')


def read(p):
    return json.loads(p.read_text(encoding='utf8'))


def save(out,sha,variant,init,epoch,actors):
    p=out/f'{variant}-{init}-round{epoch}.pt'
    torch.save(dict(sha=sha,weights=[a.state_dict() for a in actors]),p)
    write(p.with_suffix('.json'),dict(sha=sha,variant=variant,init=init,epoch=epoch,
        actors=[fingerprint(a) for a in actors],sha256=sha256(p.read_bytes()).hexdigest()))


def frozen(out,sha,variant,init,epoch):
    p=out/f'{variant}-{init}-round{epoch}.pt'
    record=read(p.with_suffix('.json'))
    if sha256(p.read_bytes()).hexdigest()!=record['sha256']:
        raise AssertionError('checkpoint bytes')
    row=torch.load(p,map_location='cpu',weights_only=True)
    if row['sha']!=sha:
        raise AssertionError('checkpoint revision')
    pair=[model(init,r,variant).eval() for r in (0,1)]
    for a,w in zip(pair,row['weights']):
        a.load_state_dict(w)
    if [fingerprint(a) for a in pair]!=record['actors']:
        raise AssertionError('checkpoint parameters')
    return pair


def train(lib,out,sha):
    policies={(v,i):[model(i,r,v) for r in (0,1)] for v in VARIANTS for i in INITS}
    learners={k:[Learner(a) for a in aa] for k,aa in policies.items()}
    for (v,i),actors in policies.items():
        save(out,sha,v,i,0,actors)
    progress=[]
    with ThreadPoolExecutor(8) as paths,ThreadPoolExecutor(12) as physical:
        for epoch in range(8):
            tapes=list(paths.map(Tape,TRAIN[epoch*2:epoch*2+2]))
            jobs={(v,i,t.seed):paths.submit(rollout,lib,out,f'train-{v}-{i}-{t.seed}',
                    t,policies[v,i],i,physical,training=True)
                for v in VARIANTS for i in INITS for t in tapes}
            batch={key:job.result() for key,job in jobs.items()}
            if epoch==0:
                for i in INITS:
                    for t in tapes:
                        b,p=(batch[v,i,t.seed][0] for v in VARIANTS)
                        for k in ['arrivals','completed','severe','stop_s','dispatch_hash','period_data']:
                            if b[k]!=p[k]:
                                raise AssertionError('unequal initial physical paths: '+k)
            for (v,i),ll in learners.items():
                samples=[s for t in tapes for s in batch[v,i,t.seed][1]]
                roles=[ll[r].update([s for s in samples if bool(len(s.observation.counts))==bool(r)],
                                   2 if r==0 else 6) for r in (0,1)]
                row=dict(variant=v,init=i,round=epoch+1,roles=roles,states=len(samples),
                         settled=sum(not batch[v,i,t.seed][0]['severe'] for t in tapes))
                progress.append(row)
                save(out,sha,v,i,epoch+1,policies[v,i])
                print('training',v,i,epoch+1,row['states'],row['settled'],flush=True)
            write(out/'updates.json',dict(sha=sha,updates=progress))


def evaluate(lib,out,sha):
    # Fixed strong baseline predates both new evaluation sets.
    src=PROJECT/'runs/results/D06_IMPL01/run01/static.npz'
    strong=np.load(src)['strong']
    np.savez_compressed(out/'static.npz',strong=strong)
    write(out/'static.json',dict(sha=sha,source=str(src.relative_to(PROJECT)),
                                source_sha256=sha256(src.read_bytes()).hexdigest(),
                                matrix_sha256=sha256(strong.tobytes()).hexdigest()))
    result={}
    with ThreadPoolExecutor(10) as paths,ThreadPoolExecutor(12) as physical:
        for group,seeds,epochs in [('val',VALIDATION,EPOCHS),('final',CONFIRM,(0,8))]:
            for a in range(0,len(seeds),2):
                tapes=list(paths.map(Tape,seeds[a:a+2]))
                for epoch in epochs:
                    for v in VARIANTS:
                        frozen_models={i:frozen(out,sha,v,i,epoch) for i in INITS}
                        jobs={}
                        for i in INITS:
                            for t in tapes:
                                for mode in (('mean','draw','hold') if epoch==8 else ('mean','draw')):
                                    tag=f'eval-{group}-{v}-{i}-{epoch}-{mode}-{t.seed}'
                                    jobs[tag]=paths.submit(rollout,lib,out,tag,t,frozen_models[i],i,
                                                          physical,draw=mode=='draw',hold=mode=='hold')
                        for tag,f in jobs.items():
                            r=f.result()[0]
                            result[tag]={k:v for k,v in r.items() if k not in ('period_data','tapes')}
                        write(out/'summary.json',dict(sha=sha,results=result,complete=False))
                    print('evaluation',group,tuple(t.seed for t in tapes),epoch,flush=True)
                for t in tapes:
                    tag=f'eval-{group}-strong-{t.seed}'
                    r=rollout(lib,out,tag,t,strong,0,physical)[0]
                    result[tag]={k:v for k,v in r.items() if k not in ('period_data','tapes')}
                write(out/'summary.json',dict(sha=sha,results=result,complete=False))
    write(out/'summary.json',dict(sha=sha,results=result,complete=True))


def run(out,mode):
    start=time.perf_counter()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    sha=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    lib,meta=build(out,acceptance=True)
    connect(lib)
    source=['agents/deployment/d06.py','training/d06.py','comparison/d06.py',
            'comparison/d06_physical.py','comparison/d08.py','comparison/physical.py',
            'comparison/physical.cpp','comparison/env_acceptance.cpp','simulation/demand_mix.py',
            'configs/environment.yaml','configs/services.yaml','configs/training.yaml']
    write(out/'manifest.json',dict(sha=sha,mode=mode,variants=VARIANTS,initializations=INITS,
        train=TRAIN,validation=VALIDATION,confirm=CONFIRM,checkpoints=EPOCHS,
        torch=str(torch.__version__),numpy=np.__version__,
        code={p:sha256((PROJECT/p).read_bytes()).hexdigest() for p in source},**meta))
    checks=check(lib,out)
    write(out/'checks.json',checks)
    print('physical checks',checks,flush=True)
    if mode=='run':
        train(lib,out,sha)
        evaluate(lib,out,sha)
    write(out/'timing.json',dict(sha=sha,wall_seconds=time.perf_counter()-start))
