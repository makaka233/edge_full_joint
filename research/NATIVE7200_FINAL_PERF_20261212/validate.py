"""Windows final performance run. Four additional GS after resuming the paused seed 13."""
import argparse
import ctypes as C
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from edge_joint.native7200.paths import PROJECT, RESULTS
from edge_joint.native7200.validation.profile_stability import Meter, Memory, measure_training


def memory():
    m=(C.c_uint64*8)()
    m[0]=C.sizeof(m)
    if not C.windll.kernel32.GlobalMemoryStatusEx(C.byref(m)):
        raise OSError('GlobalMemoryStatusEx failed')
    return dict(available=m[2],commit_available=m[4])


def worker(root,seed,mode):
    directory=root/mode/str(seed)
    directory.mkdir(exist_ok=False,parents=True)
    cp=root/'parallel/13/seed13_checkpoints/gs00008'
    measure_training(directory,str(seed),stop_after=8 if mode=='parallel' else None,
                     resume=cp if mode=='resume' else None)


def five(root):
    serial=root/'serial/13/metrics.jsonl'
    end=json.loads(serial.read_text().splitlines()[-1])
    before=memory()
    if (end['kind']!='end' or before['available']<5*end['peak_ws']+2**30 or
            before['commit_available']<6*2**30):
        raise RuntimeError(f'Insufficient headroom for five workers: {before}')
    folder=root/'parallel'
    folder.mkdir()
    meter=Meter()
    jobs={}
    started=time.perf_counter()
    env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    try:
        for seed in range(13,18):
            cmd=[sys.executable,'-B','-u','-m',__spec__.name,'parallel','--child',str(seed),
                 '--root',str(root)]
            with (folder/f'{seed}.log').open('x') as log:
                jobs[seed]=subprocess.Popen(cmd,cwd=PROJECT,env=env,stdout=log,
                    stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
        with (folder/'memory.jsonl').open('x') as log:
            while True:
                active={}
                for seed,p in jobs.items():
                    if p.poll() is not None:
                        continue
                    m=Memory()
                    m.cb=C.sizeof(m)
                    if meter.api.K32GetProcessMemoryInfo(int(p._handle),C.byref(m),m.cb):
                        active[seed]=m.ws
                    elif p.poll() is None:
                        raise C.WinError(C.get_last_error())
                if not active:
                    break
                log.write(json.dumps(dict(elapsed=time.perf_counter()-started,ws=active,
                                           sum_ws=sum(active.values()),**memory()))+'\n')
                log.flush()
                time.sleep(.1)
    finally:
        codes={seed:p.wait() for seed,p in jobs.items()}
        receipt=dict(before=before,codes=codes,wall=time.perf_counter()-started)
        (folder/'batch.json').write_text(json.dumps(receipt,indent=2))
        print(receipt)
    if any(codes.values()):
        raise RuntimeError('Inspect per-seed logs for failed workers')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['serial','parallel','resume'])
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--child',type=int,choices=range(13,18),help=argparse.SUPPRESS)
    args=parser.parse_args()
    root=args.root.resolve()
    if os.name!='nt' or not __debug__ or not root.is_relative_to(RESULTS.resolve()):
        parser.error('Windows, assertions and an experiment directory under runs/results required')
    if args.mode=='parallel' and not args.child:
        five(root)
    else:
        worker(root,args.child or 13,args.mode)
