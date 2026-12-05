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
    parser.add_argument('--phase', choices=['prepare','check','smoke','train','resume','evaluate','pause','report','worker',
                                            'admission','long','long-resume'], required=True)
    parser.add_argument('--output', type=Path, default=Path('runs/results/mainline'))
    parser.add_argument('--arm', choices=['multi','mono','both'], default='both')
    parser.add_argument('--seed', type=int, choices=experiment.SEEDS)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--scenario', type=int, choices=range(4), default=0)
    parser.add_argument('--study', choices=[experiment.BOUNDED_ID,experiment.PRESSURE_STUDY,'EXP120','EXP121'])
    parser.add_argument('--lane', choices=experiment.BOUNDED_OBJECTIVES)
    parser.add_argument('--study-seed', type=int, choices=experiment.BOUNDED_SEEDS)
    parser.add_argument('--job')
    parser.add_argument('--publish',action='store_true')
    args=parser.parse_args()
    root=args.output.resolve()
    if args.study:
        if root!=(repo/'runs/results'/args.study).resolve():
            parser.error('Use the registered study output directory')
        if args.study=='EXP121':
            from scripts.exp121_run import dispatch
            return dispatch(root,args)
        if args.study=='EXP120':
            from scripts.exp120_run import dispatch
            return dispatch(root,args)
        torch.set_num_threads(1)
        experiment.set_root(root)
        if args.phase=='pause':
            for work in root.iterdir():
                if work.is_dir() and work.name.split('.')[0] in experiment.BOUNDED_OBJECTIVES:
                    runtime.write(work/'PAUSE_REQUESTED',dict(at=runtime.now().isoformat()))
            formal=root/'formal'
            if formal.is_dir():
                for path in (formal,formal/'multi'/f'seed{experiment.FORMAL_SEED}'):
                    runtime.write(path/'PAUSE_REQUESTED',dict(at=runtime.now().isoformat()))
            return
        with file_lock(root/'study.lock'):
            plan=experiment.bounded_plan(root)
            if args.phase=='check':experiment.bounded_check(root,plan)
        if args.phase in ('prepare','check'):return
        if args.phase=='smoke':
            experiment.bounded_worker(root,plan,'smoke',20261204)
        elif args.phase in ('train','resume') and args.lane and (args.study_seed or args.lane=='smoke'):
            experiment.bounded_worker(root,plan,args.lane,args.study_seed,resume=args.phase=='resume')
        elif args.study==experiment.PRESSURE_STUDY and args.phase=='evaluate':
            experiment.pressure_development(root,plan)
        elif args.study==experiment.PRESSURE_STUDY and args.phase in ('admission','long','long-resume'):
            admission=experiment.pressure_admission(root,plan)
            print('EXP118 promotion gate:',admission['passed'],flush=True)
            if args.phase!='admission':
                if not admission['passed']:raise RuntimeError('Preregistered admission checks failed')
                experiment.set_root(root/'formal')
                formal=experiment.formal_plan()
                experiment.formal_worker(formal,resume=args.phase=='long-resume')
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
        learner=service.Learners.from_state(args.seed,state['state'])
        engine=service.Engine(root/args.arm/f'seed{args.seed}',plan)
        case=experiment.getcase(plan,args.seed,'test',args.scenario)
        name=f'eval.{runtime.sha(args.checkpoint)[:12]}.{args.scenario}'
        with file_lock(root/'operation.lock'):engine.evaluate(learner,case,name,None if args.arm=='multi' else '2h')
        reporting.report(root)
    elif args.phase=='report':print(json.dumps(reporting.report(root),ensure_ascii=False))
    else:parser.error('This phase requires a registered study')


if __name__=='__main__':raise SystemExit(main())
