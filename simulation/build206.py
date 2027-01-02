"""Clean REBUILD206 engine build. No training."""
import os, subprocess, hashlib
from pathlib import Path


ROOT = Path('runs/results/REBUILD206')
LIB = ROOT/'physical206.dll'

def build():
    ROOT.mkdir(parents=True,exist_ok=True)
    cc=Path('runs/results/REBUILD199/compiler/ziglang/zig.exe')
    env=dict(os.environ,ZIG_GLOBAL_CACHE_DIR=str(Path('runs/results/REBUILD200/zig_cache').resolve()),
             ZIG_LOCAL_CACHE_DIR=str((ROOT/'zig').resolve()))
    subprocess.run([str(cc),'c++','-std=c++20','-O3','-shared',
        'simulation/edge205.cpp','-o',str(LIB)],env=env,check=True)
    print(hashlib.sha256(LIB.read_bytes()).hexdigest())

if __name__=='__main__':build()
