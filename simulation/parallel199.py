"""Allow free cores to take not-yet-started cells from a blocked static panel.

This is not required for reproduction. Specific to the registered exit run.
Publish complete, hash-checked cells by exclusive hard links within the same
result directory. Never change running cells. A later duplicate from the old
static queue is refused by its pre-existing FileExistsError check; retain
that transport error separately from simulation results.
"""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import subprocess
import argparse
import time

from training.physical199 import simulate, ROOT, revision
from simulation.compare199 import ARMS, MAIN

FROZEN='35af04daf72a88040c9eab30ab60cdb3abe71ee2'
LIB='6df18584b8ddaf658e8108b95cd76911429513d7c384aa4ae03cd1ec14cdffbc'
DEST=ROOT/'exit'
STAGE=ROOT/'exit_parallel'


def check():
    assert hashlib.sha256((ROOT/'exit199.dll').read_bytes()).hexdigest()==LIB
    subprocess.run(['git','diff','--exit-code',FROZEN,'--',
                    'training/physical199.py','training/deployment.py','simulation/control199.py',
                    'simulation/products199.py','simulation/world199.py','simulation/edge199.cpp'],check=True)
    # The original compiled DLL (including its solver) must be used.
    for f in DEST.glob('19*.progress'):
        v=json.loads(f.read_text())
        assert (v['sha'],v['dll'],v['seconds'],v['profile'])==(FROZEN,LIB,86400,'delivery')


def work(job):
    seed,arm=job
    name=f'{seed}_{arm}'
    # Do not start a cell if the leading queue is active here or nearby.
    if any(DEST.glob(name+'.*')) or any(STAGE.glob(name+'.*')):return
    p=STAGE/name
    claim=dict(worker_revision=revision(),engine_revision=FROZEN,engine_dll=LIB,started=time.time())
    with p.with_suffix('.claim').open('x') as f:json.dump(claim,f)
    result=simulate(seed,arm,86400,STAGE,False,'exit199.dll',FROZEN,'delivery')
    assert result['sha']==FROZEN and result['dll']==LIB and result['meta']['open']==0
    if any(DEST.glob(name+'.*')):
        print('leading queue already started; independent record only',name,flush=True)
        return
    # Publish payload first, mark complete last. Files are immutable hereafter.
    for suffix in ('.npz','.progress','.json'):
        (DEST/name).with_suffix(suffix).hardlink_to(p.with_suffix(suffix))
    print('published',name,flush=True)


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('--jobs',type=int,required=True)
    args=cli.parse_args()
    check()
    STAGE.mkdir(exist_ok=False)
    order=[(s,a) for a in ARMS for s in reversed(MAIN[3:])]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:list(pool.map(work,order))

if __name__=='__main__':
    main()
