"""Production CLI. Training only starts on an explicit train/resume command."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

import torch
from edge_joint import experiment, matched_service as service, runtime, reporting
from edge_joint.runtime_io import file_lock


def main():
    repo = Path(__file__).resolve().parents[1]
    os.chdir(repo)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=['prepare','check','smoke','train','resume','evaluate','pause','report','worker'], required=True)
    parser.add_argument('--output', type=Path, default=Path('runs/results/mainline'))
    parser.add_argument('--arm', choices=['multi','mono','both'], default='both')
    parser.add_argument('--seed', type=int, choices=experiment.SEEDS)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--scenario', type=int, choices=range(4), default=0)
    parser.add_argument('--study', choices=[experiment.BOUNDED_ID])
    parser.add_argument('--lane', choices=experiment.BOUNDED_OBJECTIVES)
    parser.add_argument('--study-seed', type=int, choices=experiment.BOUNDED_SEEDS)
    args=parser.parse_args()
    root=args.output.resolve()
    if args.study:
        if root!=(repo/'runs/results'/experiment.BOUNDED_ID).resolve():
            parser.error('Use the registered study output directory')
        torch.set_num_threads(1)
        experiment.set_root(root)
        if args.phase=='pause':
            for work in root.iterdir():
                if work.is_dir() and work.name.split('.')[0] in experiment.BOUNDED_OBJECTIVES:
                    runtime.write(work/'PAUSE_REQUESTED',dict(at=runtime.now().isoformat()))
            return
        with file_lock(root/'study.lock'):
            plan=experiment.bounded_plan(root)
            if args.phase=='check':experiment.bounded_check(root,plan)
        if args.phase in ('prepare','check'):return
        if args.phase=='smoke':
            experiment.bounded_worker(root,plan,'smoke',20261204)
        elif args.phase in ('train','resume') and args.lane and (args.study_seed or args.lane=='smoke'):
            experiment.bounded_worker(root,plan,args.lane,args.study_seed,resume=args.phase=='resume')
        else:parser.error('Use a bounded study phase with its registered lane and seed')
        return
    if not root.is_relative_to((repo/'runs/results').resolve()) or root.name.upper().startswith('EXP'):
        parser.error('Use a new runs/results output directory; historical EXP outputs are read-only.')
    torch.set_num_threads(1)
    experiment.set_root(root)
    if args.phase=='pause':
        runtime.write(root/'PAUSE_REQUESTED',dict(at=runtime.now().isoformat()))
        for arm in experiment.ARMS:
            for seed in experiment.SEEDS:runtime.write(root/arm/f'seed{seed}/PAUSE_REQUESTED',dict(at=runtime.now().isoformat()))
        return
    plan=experiment.register();experiment.verify(plan)
    if args.phase=='prepare':print('Prepared. No training started. Output:',root);return
    if args.phase in ('check','smoke'):
        from edge_joint.validation import preflight,smoke
        with file_lock(root/'operation.lock'):
            preflight(plan)
            if args.phase=='smoke':smoke(plan)
    elif args.phase in ('train','resume'):
        assert (root/'preparation.json').exists(),'Run check and smoke first.'
        arms=experiment.ARMS if args.arm=='both' else (args.arm,)
        seeds=experiment.SEEDS if args.seed is None else (args.seed,)
        with file_lock(root/'supervisor.lock'):
            if args.phase=='resume':
                (root/'PAUSE_REQUESTED').unlink(missing_ok=True)
                for arm in arms:
                    for seed in seeds:(root/arm/f'seed{seed}/PAUSE_REQUESTED').unlink(missing_ok=True)
            for arm in arms:
                for seed in seeds:
                    cmd=[sys.executable,'-u','-m','edge_joint','--phase','worker','--output',str(root),'--arm',arm,'--seed',str(seed)]
                    log=root/'logs'/f'{arm}.{seed}.log';log.parent.mkdir(exist_ok=True)
                    print(runtime.now().isoformat(),'starting',arm,seed,'log',log,flush=True)
                    with log.open('a',encoding='utf-8') as stream:
                        proc=subprocess.run(cmd,stdout=stream,stderr=subprocess.STDOUT)
                    if proc.returncode:raise RuntimeError('Worker stopped. See log; no automatic retry.')
            reporting.report(root)
    elif args.phase=='worker':
        assert args.arm!='both' and args.seed is not None
        worker_root=root/args.arm/f'seed{args.seed}';worker_root.mkdir(parents=True,exist_ok=True)
        with file_lock(worker_root/'worker.lock'):
            try:experiment.worker(plan,args.seed,args.arm)
            except Exception as error:
                runtime.write(worker_root/'stopped.json',dict(at=runtime.now().isoformat(),error=str(error),trace=traceback.format_exc()))
                raise
    elif args.phase=='evaluate':
        assert args.arm!='both' and args.seed is not None and args.checkpoint
        service.install(args.arm)
        state=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
        assert state['arm']==args.arm and state['seed']==args.seed
        timing=state['state'].get('t',{})
        learner=service.Learners(args.seed,timing.get('meta',{}).get('scales'),timing_objective=timing.get('objective','normalized'))
        learner.restore(state['state'])
        engine=service.Engine(root/args.arm/f'seed{args.seed}',plan)
        case=experiment.getcase(plan,args.seed,'test',args.scenario)
        name=f'eval.{runtime.sha(args.checkpoint)[:12]}.{args.scenario}'
        with file_lock(root/'operation.lock'):engine.evaluate(learner,case,name,None if args.arm=='multi' else '2h')
        reporting.report(root)
    else:print(json.dumps(reporting.report(root),ensure_ascii=False))


if __name__=='__main__':main()
