"""Local calibration and clean REBUILD205 engine build. No training."""
import os, subprocess, time, json, sys, platform, hashlib
from pathlib import Path
import numpy as np

ROOT = Path('runs/results/REBUILD205')
LIB = ROOT/'physical205.dll'

def calibrate(folder):
    folder.mkdir(exist_ok=False)
    def measure(f):
        f()
        def trial():
            start=time.perf_counter()
            f()
            return time.perf_counter()-start
        return [trial() for _ in range(9)]
    rng=np.random.default_rng(205)
    a=rng.standard_normal((1536,1536),dtype=np.float32)
    b=rng.standard_normal(a.shape,dtype=np.float32)
    y=np.empty_like(a)
    gemm=measure(lambda:np.matmul(a,b,out=y))
    v=rng.random(2**26,dtype=np.float32)
    read=measure(lambda: v.sum(dtype=np.float64))
    info=dict(gemm_s=gemm,scan_s=read,platform=platform.processor(),
              numpy=np.__version__,python=sys.version,
              env={k:os.getenv(k) for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']},
              GF_s=2*1536**3/1.e9/np.median(gemm),GB_s=v.nbytes/1.e9/np.median(read))
    print(info,flush=True)
    (folder/'anchor.json').write_text(json.dumps(info,indent=2))

def build():
    ROOT.mkdir(parents=True,exist_ok=True)
    cc=Path('runs/results/REBUILD199/compiler/ziglang/zig.exe')
    env=dict(os.environ,ZIG_GLOBAL_CACHE_DIR=str(Path('runs/results/REBUILD200/zig_cache').resolve()),
             ZIG_LOCAL_CACHE_DIR=str((ROOT/'zig').resolve()))
    subprocess.run([str(cc),'c++','-std=c++20','-O3','-shared',
        'simulation/edge205.cpp','-o',str(LIB)],env=env,check=True)
    print(hashlib.sha256(LIB.read_bytes()).hexdigest())

if __name__=='__main__':
    ROOT.mkdir(parents=True,exist_ok=True)
    if len(sys.argv)>1:calibrate(ROOT/sys.argv[1])
    build()
