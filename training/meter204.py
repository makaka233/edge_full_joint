"""Build a read-only transition counter overlay from the pinned P203 source."""
from pathlib import Path
import subprocess, sys, os, hashlib
import ctypes as ct
import time
import numpy as np
from training.physical203 import Engine, summary, ROOT as FROZEN, make

ROOT = Path('runs/results/REBUILD204')
LIB = ROOT/'meter.dll'
BASE = '84bf68362cfa87e53defca97e631ac7ef88f20b3'
DLL_DIGEST='3b09fc3ab7ce2f4bcfca8af971d7833686795e44659f08dcd5baa23d277bf3a6'


def frozen():
    assert hashlib.sha256((FROZEN/'physical203bound.dll').read_bytes()).hexdigest()==DLL_DIGEST
    subprocess.run(['git','diff','--exit-code',BASE,'--','simulation/*203*',
                    'simulation/wire199.hpp','training/physical203.py'],check=True)


def build():
    frozen()
    ROOT.mkdir(parents=True,exist_ok=True)
    code=Path('simulation/edge203.cpp').read_text()
    pos='if(dest==q.node)issue(id);else transfer(id,q.node,dest);'
    assert code.count(pos)==1 and code.count('struct Sim{')==1
    code=code.replace('struct Sim{','struct Sim{\n    double* measured=nullptr;')
    code=code.replace(pos,'''if(measured){
            int index=(q.i*n+q.node)*n+dest;
            measured[index]+=1;
            measured[index+ST*n*n]+=q.bytes;
        }
        '''+pos)
    code+='\nAPI void watch204(sim::Sim* h,double* p){h->measured=p;}\n'
    source=ROOT/'meter.cpp'
    source.write_text(code)
    cc=Path('runs/results/REBUILD199/compiler/ziglang/zig.exe')
    env=dict(os.environ,ZIG_GLOBAL_CACHE_DIR=str(Path('runs/results/REBUILD200/zig_cache').resolve()),
             ZIG_LOCAL_CACHE_DIR=str((ROOT/'zig').resolve()))
    subprocess.run([str(cc),'c++','-std=c++17','-O3','-shared','-Isimulation',str(source),
                    '-o',str(LIB)],env=env,check=True)


def execute(w,x,tape,seconds,watch=True,progress=None):
    start=time.perf_counter()
    e=Engine(w,tape,LIB if watch else FROZEN/'physical203bound.dll')
    n=len(w['ram'])
    counter=np.zeros((2,len(x),n,n))
    if watch:
        e.dll.watch204.argtypes=[ct.c_void_p,ct.c_void_p]
        e.dll.watch204.restype=None
        e.dll.watch204(e.handle,counter.ctypes.data)
    try:
        for t in range(900,seconds,900):
            rec=e.run(x if t==900 else None,t)
            if progress:progress(t,rec,time.perf_counter()-start)
        rec=e.run(x if seconds<=900 else None,seconds,True)
        stat=summary(rec,seconds,w)
        if not stat['meta']['numeric_pass']:raise ArithmeticError(stat)
        if watch:
            np.testing.assert_array_equal(counter[0].sum(1),rec['visits'])
            from scipy.sparse import csr_matrix
            routes=csr_matrix(w['routes'].reshape(n*n,-1))
            np.testing.assert_allclose(routes.T@counter[1].sum(0).ravel(),rec['traffic'],rtol=1.e-8,atol=1.e-7)
        return rec,counter,stat,time.perf_counter()-start
    finally:
        e.close()


def simulate(seed,x,tape,seconds,stem):
    import json
    w=make(seed,1,'association')
    def note(t,r,wall):
        Path(stem+'.progress').write_text(json.dumps(dict(step=t,open=r['meta'][1],area=r['meta'][0],wall=wall)))
    rec,c,stat,wall=execute(w,x,tape,seconds,progress=note)
    np.savez_compressed(stem+'.npz',**rec,transitions=c,seed=seed,tape=tape,seconds=seconds,wall=wall)
    Path(stem+'.json').write_text(json.dumps(dict(stat,wall=wall),allow_nan=False))
    return wall


if __name__=='__main__':
    build()
