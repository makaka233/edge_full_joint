"""Bounded Windows wall/CPU/memory diagnostics on the unmodified training entry."""
import argparse
import builtins
import ctypes as C
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from unittest.mock import patch

from simulation.native.paths import PROJECT, RESULTS

ORDER = ('13a','14a','14b','13b')
STEPS = 12
REFERENCE = RESULTS/'NATIVE7200_DISPATCH_20261212'/'optimized'


class Memory(C.Structure):
    # PROCESS_MEMORY_COUNTERS_EX uses pointer-sized sizes on 64-bit Windows.
    _fields_ = [('cb', C.c_uint32),('faults', C.c_uint32)] + [
        (name,C.c_size_t) for name in ('peak_ws','ws','peak_paged','paged',
        'peak_nonpaged','nonpaged','pagefile','peak_pagefile','private')]


class Meter:
    def __init__(self):
        self.api = k = C.WinDLL('kernel32', use_last_error=True)
        k.GetCurrentProcess.restype = C.c_void_p
        k.GetCurrentThread.restype = C.c_void_p
        k.K32GetProcessMemoryInfo.argtypes = [C.c_void_p,C.POINTER(Memory),C.c_uint32]
        k.QueryThreadCycleTime.argtypes = [C.c_void_p,C.POINTER(C.c_uint64)]
        k.GetSystemTimes.argtypes = [C.POINTER(C.c_uint64)]*3
        self.process = k.GetCurrentProcess()
        self.thread = k.GetCurrentThread()

    def memory(self):
        m = Memory()
        m.cb = C.sizeof(m)
        if not self.api.K32GetProcessMemoryInfo(self.process,C.byref(m),m.cb):
            raise C.WinError(C.get_last_error())
        return dict(ws=m.ws,private=m.private,peak_ws=m.peak_ws,faults=m.faults)

    def stamp(self):
        idle,kernel,user,cycles = (C.c_uint64() for _ in range(4))
        if not self.api.GetSystemTimes(C.byref(idle),C.byref(kernel),C.byref(user)):
            raise C.WinError(C.get_last_error())
        if not self.api.QueryThreadCycleTime(self.thread,C.byref(cycles)):
            raise C.WinError(C.get_last_error())
        return (time.perf_counter(),time.process_time(),cycles.value,
                idle.value,kernel.value+user.value,self.api.GetCurrentProcessorNumber())

    def elapsed(self, t):
        w,c,cycles,idle,total,core = self.stamp()
        return dict(wall=w-t[0],cpu=c-t[1],cycles=cycles-t[2],core0=t[5],core1=core,
                    host_busy=1-(idle-t[3])/(total-t[4]) if total>t[4] else None)


def worker(directory, label):
    from .profile_runtime import run
    ref = json.loads((REFERENCE/'identity.json').read_text())
    if run.code_identity()!=ref['code']:
        raise RuntimeError('Expected exact second-round source and DLL')
    measure_training(directory,label)


def measure_training(directory, label, *, stop_after=None, resume=None):
    """Instrument one real run, including a normal pause or restart boundary."""
    import torch
    from .profile_runtime import run, Runner, profile, start_profile, fingerprint, digest
    torch.set_num_threads(1)
    seed = int(label[:2])
    meter = Meter()
    meta = dict(label=label,seed=seed,steps=STEPS,pid=os.getpid(),logical=os.cpu_count(),
                head=subprocess.check_output(['git','rev-parse','HEAD'],text=True,cwd=PROJECT).strip(),
                probe=digest(__file__),dll=digest(run.NATIVE_LIBRARY_PATH),initial=meter.memory())
    (directory/'probe.json').write_text(json.dumps(meta,indent=2))
    start = Runner.__init__
    push = Runner.arrivals
    advance = Runner.advance
    learn = run.StrictS.advance_macro
    original_save = run.save_cp
    create = run.create_rows
    phase = {}
    gs = 1 if resume is None else json.loads((resume/'manifest.json').read_text())['next_period']+1
    with (directory/'metrics.jsonl').open('x',encoding='utf8') as log:
        def emit(kind, **fields):
            log.write(json.dumps(dict(kind=kind,gs=gs,**fields),allow_nan=False)+'\n')
            log.flush()

        def init(self,*args,**kwargs):
            start(self,*args,**kwargs)
            start_profile(self)

        def generate(*args,**kwargs):
            t = meter.stamp()
            rows = create(*args,**kwargs)
            phase['generate'] = meter.elapsed(t)['wall']
            return rows

        def inject(self,rows):
            t = meter.stamp()
            push(self,rows)
            phase['inject'] = meter.elapsed(t)['wall']
            t = meter.stamp()
            signature = fingerprint(rows)
            phase['fingerprint'] = meter.elapsed(t)['wall']
            emit('traffic',requests=len(rows),sha256=signature,**meter.memory())

        def step(self,until):
            before = self.statistics()
            prev = profile(self)
            t = meter.stamp()
            advance(self,until)
            costs = meter.elapsed(t)
            now = profile(self)
            stats = self.statistics()
            delta = {k:v-prev[k] for k,v in now.items() if k!='dispatch_hash64'}
            delta.update({k:v-before[k] for k,v in stats.items() if k!='heap_size'})
            emit('chunk' if gs<=STEPS else 'tail',until=until,active=self.active(),
                 heap=stats['heap_size'],dispatch=now['dispatch_hash64'],
                 **delta,**costs,**meter.memory())

        def update(self,native,p):
            t = meter.stamp()
            info = learn(self,native,p)
            phase.update(learn=meter.elapsed(t)['wall'],replay=len(self.data),
                         samples=info['selected'],sample_hash=info['sample_hash'])
            return info

        def save(*args,**kwargs):
            t = meter.stamp()
            cp = original_save(*args,**kwargs)
            phase['save'] = meter.elapsed(t)['wall']
            phase['save_bytes'] = sum(p.stat().st_size for p in cp.iterdir())
            return cp

        def progress(*args,**kwargs):
            nonlocal gs, period
            if args and args[0]=='GS':
                assert args[2]==gs-1
                emit('period',**meter.elapsed(period),**meter.memory(),**phase)
                gs+=1
                phase.clear()
                period=meter.stamp()
            builtins.print(*args,**kwargs)

        with patch.object(Runner,'__init__',init), patch.object(Runner,'arrivals',inject), \
             patch.object(Runner,'advance',step), patch.object(run,'create_rows',generate), \
             patch.object(run.StrictS,'advance_macro',update), patch.object(run,'save_cp',save), \
             patch.object(run,'print',progress,create=True):
            period = entire = meter.stamp()
            summary = run.training(seed,STEPS,directory,stop_after=stop_after,resume=resume)
            assert gs==(stop_after or STEPS)+1
            assert summary['status']==('PAUSED' if stop_after else 'DONE')
            emit('end',finalize=meter.elapsed(period)['wall'],**meter.elapsed(entire),**meter.memory())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--worker',choices=ORDER,help=argparse.SUPPRESS)
    args = parser.parse_args()
    root = args.output.resolve()
    if os.name!='nt' or not __debug__ or not root.is_relative_to(RESULTS.resolve()):
        parser.error('Requires Windows, assertions and a fresh results folder')
    if args.worker:
        worker(root,args.worker)
        return
    Meter().memory()
    root.mkdir(parents=True,exist_ok=False)
    for label in ORDER:
        dest = root/label
        dest.mkdir()
        print('START',label,flush=True)
        with (dest/'run.log').open('x') as stream:
            subprocess.run([sys.executable,'-B','-u','-m',__spec__.name,'--output',str(dest),
                            '--worker',label],stdout=stream,stderr=subprocess.STDOUT,check=True,
                           cwd=PROJECT,env=dict(os.environ,OMP_NUM_THREADS='1',
                           MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'))
        print('DONE',label,flush=True)


if __name__=='__main__':
    main()
