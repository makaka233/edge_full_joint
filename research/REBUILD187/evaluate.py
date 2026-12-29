"""Run preregistered evaluations when the corresponding atomic snapshots exist."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[2]/'runs/results/REBUILD187'
SOURCES=['G1','T1','G2','T2']
DEV=[0,32,128,256,512,768,1024,1280,1536]
LONG=[32,512,1024,1536]


def plan(sources):
    for k in DEV:
        for source in sources:
            yield 'dev', source, k, 'none', 12
            if k in LONG:
                yield 'main', source, k, 'none', 168
    for source in sources:
        if source.startswith('G'):
            for key in ['prefix','history','graph']:
                yield key,source,1536,key,168
            yield 'uniform',source,0,'uniform',168
            yield 'fixed',source,1536,'none',168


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
                if (not (ROOT/source/f'step_{k:04d}.pt').is_file() or
                        (name=='uniform' and not (ROOT/source/'step_1536.pt').is_file())):
                    pending.append((name,source,k,ablation,horizon))
                    continue
                seeds=['187921','187922','187923'] if horizon==168 else ['187811','187812','187813']
                print('evaluating',run,flush=True)
                subprocess.run([sys.executable,'-B','-u','-m','training.deployment','evaluate187',
                    '--source',source,'--run',run,'--step',str(k),'--periods',str(horizon),
                    '--ablate',ablation,'--workers',str(args.workers),'--seeds',*seeds,*(['--fixed'] if name=='fixed' else [])],check=True)
                changed=True
            result=json.loads(file.read_text('utf8'))
            c=result['config']
            assert result['complete'] and c['source']==source and c['step']==k
            assert c['periods']==horizon and c['ablate']==ablation and result['temperature']==1.
            assert c['fixed']==(name=='fixed') and c['modes']==[14]
        if not args.watch:
            print('pending',len(pending))
            return
        if pending and not changed:
            time.sleep(args.poll)
        queue=pending


if __name__=='__main__':
    main()

