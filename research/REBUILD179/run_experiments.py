"""Reproducible REBUILD179 schedule. Run from project root, one coordinator at a time."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path('runs/results/REBUILD179')
ORDER = 'P1 S1 G1 L1 P2 S2 G2 L2 P3 S3'.split()
PAIRS = [ORDER[i:i+2] for i in range(0,10,2)]


def call(name, args, train=False):
    folder = ROOT/name
    last = folder/('stop.json' if train else 'summary.json')
    if last.exists() and json.loads(last.read_text('utf8')).get('complete'):
        return
    if folder.exists() and (folder/'pause').exists():
        raise RuntimeError('Pause marker present in '+name)
    cmd = [sys.executable, '-B', '-u', '-m', 'training.deployment', *args, '--run',name]
    if folder.exists():
        cmd.append('--resume')
    with (ROOT/(name+'.log')).open('a',encoding='utf8') as out:
        info = datetime.now(timezone.utc).isoformat()+' '+' '.join(cmd)
        print(info, flush=True)
        print(info,file=out,flush=True)
        subprocess.run(cmd,stdout=out,stderr=subprocess.STDOUT,check=True)
    if not last.exists() or not json.loads(last.read_text('utf8')).get('complete'):
        raise RuntimeError('Incomplete '+name+'; inspect run state before resuming')
    print(datetime.now(timezone.utc).isoformat(),name,'complete',flush=True)


def train(source):
    call(source,['train179','--seed',str(179000+int(source[1])),'--group',source[0],
                 '--seconds','7200'],True)


def evaluate(spec):
    panel,source = spec
    steps = ['--steps','0','32','64','96'] if panel in ('dev','sameT') else []
    call(panel+'_'+source,['evaluate179','--source',source,'--panel',panel,*steps])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage',choices=('train','eval','all'))
    args=parser.parse_args()
    if not Path('training/deployment.py').is_file():
        raise RuntimeError('Run from the project root')
    ROOT.mkdir(exist_ok=True, parents=True)
    os.environ.update(OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                      OPENBLAS_NUM_THREADS='1', PYTHONUTF8='1')
    with (ROOT/'schedule.lock').open('a+b') as lock:
        lock.seek(0)
        if os.name=='nt':
            import msvcrt
            msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        with ThreadPoolExecutor(max_workers=2) as pool:
            if args.stage in ('train','all'):
                for pair in PAIRS:
                    list(pool.map(train,pair))
            if args.stage in ('eval','all'):
                if not all(json.loads((ROOT/k/'stop.json').read_text())['complete'] for k in ORDER):
                    raise RuntimeError('Unfinished training')
                for panel,sources in [('main','P1 S1 P2 S2 P3 S3 178003 G1 L1 G2 L2'),
                                      ('ood','P1 S1 P2 S2 L1 L2'),
                                      ('dev','P1 P2 P3'),('sameT','P1 P2 P3')]:
                    list(pool.map(evaluate,[(panel,k) for k in sources.split()]))


if __name__=='__main__':
    main()
