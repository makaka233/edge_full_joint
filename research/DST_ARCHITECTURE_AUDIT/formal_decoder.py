"""Repeat the decoder reachability and complete physical controls on the formal 4400-GS files."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from research.DST_ARCHITECTURE_AUDIT.formal_recheck import FORMAL, FLOW_A
from scripts.prepare_joint_inputs import PROJECT


def run(args):
    snapshots=args.snapshots.resolve(strict=True)
    root=args.output.resolve()
    models={}
    for seed in args.seeds:
        model=snapshots/str(seed)/'4400.pt'
        with model.open('rb') as stream:
            if hashlib.file_digest(stream,'sha256').hexdigest()!=FORMAL[seed][0]:
                raise ValueError(f'{seed}: formal checkpoint digest mismatch')
        models[seed]=model
    root.mkdir(parents=True,exist_ok=False)
    environment=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    audit='research.DST_ARCHITECTURE_AUDIT.'
    def call(module,options,log):
        with (root/log).open('x',encoding='utf-8') as handle:
            subprocess.run([sys.executable,'-m',module,*map(str,options)],stdout=handle,stderr=subprocess.STDOUT,
                           cwd=PROJECT,env=environment,check=True)
    def trial(job):
        seed,case=job
        name=f'{seed}_{case}'
        model=models[seed]
        ref=root/'native'/name
        call('research.DST_5040.evaluate_policy_ablation',['--checkpoint',model,'--case',case,'--expected-gs',4400,
             '--expected-seed',seed,'--output',ref],f'{name}_native.log')
        if case=='A':
            flows=json.loads((ref/'flows.json').read_bytes())['external_step_hashes']
            metrics=json.loads((ref/'metrics.json').read_bytes())
            if (hashlib.sha256('\n'.join(flows).encode()).hexdigest()!=FLOW_A or metrics['requests']!=64344
                    or abs(metrics['task_penalized']*1000-FORMAL[seed][1])>.01):
                raise ValueError(f'{seed}: formal A baseline cross-check failed')
        for timing in ('replay','live'):
            call(audit+'matrix_redeployment',['--checkpoint',model,'--baseline',ref,'--timing',timing,
                 '--output',root/timing/name],f'{name}_{timing}.log')
        if args.inverse:
            call(audit+'decoder_inverse',['--checkpoint',model,'--reference',ref,'--case',case,
                 '--output',root/'inverse'/name,'--physical'],f'{name}_inverse.log')
        print(name,'finished',flush=True)
    with ThreadPoolExecutor(max_workers=args.parallel) as pool:
        list(pool.map(trial,[(seed,case) for seed in models for case in args.cases]))
    from research.DST_ARCHITECTURE_AUDIT.summarize_matrix import run as summarize
    for mode in ('replay','live'):
        summarize(mode,root/mode,[root/'live'],root/'summary'/mode,args.seeds,args.cases)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--snapshots',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--seeds',nargs='+',type=int,choices=list(FORMAL),default=list(FORMAL))
    p.add_argument('--cases',nargs='+',choices=('A','B','test2','Z','W'),default=['A','B'])
    p.add_argument('--parallel',type=int,choices=range(1,6),default=2)
    p.add_argument('--inverse',action='store_true',help='Also run finite latent search and four held-layout controls')
    run(p.parse_args())
