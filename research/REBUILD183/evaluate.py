"""Run preregistered evaluations when the corresponding atomic snapshots exist."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[2]/'runs/results/REBUILD183'
SOURCES=['G1','T1','G2','T2','B1','B2']
DEV=[0,32,128,256,512,768,1024,1536,2048]
LONG=[32,512,1024,1536,2048]


def plan(sources):
    for k in DEV:
        for source in sources:
            if not source.startswith('B') or k in (0,32,512,1024,1536,2048):
                yield 'dev', source, k, 'none', 12
            if k in LONG and (not source.startswith('B') or k in (32,2048)):
                yield 'main', source, k, 'none', 168
    for source in sources:
        if source.startswith('G'):
            for key in ['prefix','identity','history','graph']:
                yield key,source,2048,key,168
            yield 'uniform',source,0,'uniform',168


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--sources',nargs='+',default=SOURCES,choices=SOURCES)
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--watch',action='store_true')
    p.add_argument('--poll',type=int,default=45)
    args=p.parse_args()
    queue=list(plan(args.sources))
    while queue:
        pending=[]
        changed=False
        for name,source,k,ablation,horizon in queue:
            run=f'{name}_{source}_{k:04d}'
            file=ROOT/run/'summary.json'
            if not file.is_file():
                if not (ROOT/source/f'step_{k:04d}.pt').is_file():
                    pending.append((name,source,k,ablation,horizon))
                    continue
                seeds=['183921','183922','183923'] if horizon==168 else ['183811','183812','183813']
                print('evaluating',run,flush=True)
                subprocess.run([sys.executable,'-B','-u','-m','training.deployment','evaluate183',
                    '--source',source,'--run',run,'--step',str(k),'--periods',str(horizon),
                    '--ablate',ablation,'--workers',str(args.workers),'--seeds',*seeds],check=True)
                changed=True
            result=json.loads(file.read_text('utf8'))
            c=result['config']
            assert result['complete'] and c['source']==source and c['step']==k
            assert c['periods']==horizon and c['ablate']==ablation and result['temperature']==1.
        if not args.watch:
            print('pending',len(pending))
            return
        if pending and not changed:
            time.sleep(args.poll)
        queue=pending


if __name__=='__main__':
    main()
