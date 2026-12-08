"""Secondary 704-GS frozen crossovers on both preregistered long holdouts.

Keep each D/T policy intact. Exchange only S, or use the unit-weight physical
dispatch rule with the candidate's D/T. All queue consequences develop freely.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack, nullcontext
import json
import os
from pathlib import Path

import torch
from tempfile import TemporaryDirectory
from unittest.mock import patch

from edge_joint import matched_service as native
from edge_joint.joint_report import physical_evaluation
from research.D_LEARNED.evaluate import restored
from research.S_LATENCY.dispatch import DispatchWeights, policy_context
from scripts import exp115_parallel, exp115_train
from scripts.prepare_joint_inputs import prepare
from .evaluate import CASES, SEEDS, Job, checksum, encode_hashes, _worker_init
from .train import restore_evaluation


def execute(task):
    root, output, seed, case_name, dt_arm, s_arm, gs = task
    identity = f'{case_name}_{seed}_{gs}_{dt_arm}DT_{s_arm}S'
    target = output/(identity+'.json')
    paths = {a:Job(root,output,a,seed,gs,case_name).checkpoint for a in ('native','candidate')}
    fingerprints = {arm:checksum(path) for arm,path in paths.items()}
    reference = root/'frozen'/f'{dt_arm}_{seed}_{gs}_{case_name}'/'summary.json'
    if target.exists():
        entry=json.loads(target.read_text())
        if fingerprints!=entry['weights']:
            raise ValueError('Changed crossover source')
        return
    with TemporaryDirectory(dir=output) as tmp, ExitStack() as stack:
        native.ROOT=Path(tmp)/'plans'
        stack.enter_context(patch.object(exp115_parallel,'plan_guard',lambda _:nullcontext()))
        policies=dict(native=restored(paths['native'])[0],candidate=restore_evaluation(paths['candidate']))
        learner=policies[dt_arm]
        if s_arm=='candidate_base':
            if dt_arm!='candidate':
                raise ValueError('Residual test uses candidate D/T')
            with torch.no_grad():
                learner.s.online.advantage[-1].weight.zero_()
                learner.s.online.freeze()
        elif s_arm=='rule':
            stack.enter_context(patch.object(learner.s,'observe_dispatch',None))
            stack.enter_context(policy_context(learner,DispatchWeights()))
        else:
            learner.s=policies[s_arm].s
        case_seed,index,count=CASES[case_name]
        case=exp115_train.make_case(case_seed,'test',index,h=168)
        out=physical_evaluation(learner,case,native.read('runs/results/EXP112/protocol.json')['candidate'],periods=count)
        m=out['metrics']
        entry=dict(case=case_name,seed=seed,gs=gs,dt=dt_arm,s=s_arm,requests=m['requests'],
                   trace=out['trace_hash'],external=encode_hashes(out['external_step_hashes']),
                   reward=m['reward'],mean_ms=m['task_penalized']*1000,p99_ms=m['p99']*1000,
                   fee=m['total'],severe=m['severe'],dropped=m['dropped'],censored=m['censored'],
                   terminal=m['terminal'],redeploy=m['redeploy'],weights=fingerprints)
        if reference.exists():
            original=json.loads(reference.read_text())
            if any(original[k]!=entry[k] for k in ('requests','trace','external')):
                raise ValueError('Frozen crossover has different requests')
        tmpfile=Path(tmp)/'summary.json'
        tmpfile.write_text(json.dumps(entry,indent=2,allow_nan=False))
        os.replace(tmpfile,target)
        print(identity, m['reward'],entry['mean_ms'],flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--base-only',action='store_true',help='Disable only the fitted S action residual in the candidate')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--gs',type=int,choices=(176,368,704),default=704)
    p.add_argument('--cases',nargs='+',choices=('923','924'),default=['923','924'])
    p.add_argument('--seeds',type=int,nargs='+',default=SEEDS)
    args=p.parse_args()
    prepare()
    root,output=args.root.resolve(),args.output.resolve()
    output.mkdir(parents=True,exist_ok=True)
    combos=(('candidate','candidate_base'),) if args.base_only else (('native','candidate'),('candidate','native'),('candidate','rule'))
    tasks=[(root,output,seed,c,dt,s,args.gs) for seed in args.seeds for c in args.cases
           for dt,s in combos]
    with ProcessPoolExecutor(max_workers=args.workers,initializer=_worker_init) as pool:
        list(pool.map(execute,tasks))


if __name__=='__main__':
    main()
