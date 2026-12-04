"""Execute the four preregistered jobs in isolated processes."""
import argparse
from contextlib import ExitStack
from pathlib import Path
import subprocess
import sys

from edge_joint.experiment import BOUNDED_ID, BOUNDED_SEEDS
from edge_joint.runtime_io import file_lock


def run(phase):
    root=Path('runs/results')/BOUNDED_ID
    with file_lock(root/'batch.lock'), ExitStack() as logs:
        workers=[]
        for seed in BOUNDED_SEEDS:
            for lane in ('control','aligned'):
                log=logs.enter_context((root/f'{lane}.{seed}.console.log').open('a',encoding='utf8'))
                args=[sys.executable,'-B','-u','-m','edge_joint','--study',BOUNDED_ID,'--output',str(root),
                      '--phase',phase,'--lane',lane,'--study-seed',str(seed)]
                worker=subprocess.Popen(args,stdout=log,stderr=subprocess.STDOUT)
                print(lane,seed,worker.pid,flush=True);workers.append((lane,seed,worker))
        failures=[(lane,seed,code) for lane,seed,worker in workers if (code:=worker.wait())]
        if failures:raise SystemExit(f'EXP117 worker errors: {failures}. Check console and stopped receipts.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resume',action='store_true')
    run('resume' if parser.parse_args().resume else 'train')
