"""Build the current native kernel in the shared results tree."""
import os
import subprocess
import shutil
from pathlib import Path

ROOT = Path('runs/results/REBUILD228')
LIB = ROOT/('edge228e.dll' if os.name=='nt' else 'edge228e.so')


def build():
    for folder in (ROOT,ROOT/'tmp'):
        folder.mkdir(exist_ok=True,parents=True)
    zig = shutil.which("zig")
    cc = shutil.which("g++") or shutil.which("clang++")
    old = ROOT.parent/'REBUILD207/compiler/ziglang/zig.exe'
    cmd = [cc] if cc else [zig or str(old), 'c++']
    tmp = str((ROOT/'tmp').resolve())
    env = dict(os.environ,TMP=tmp,TEMP=tmp,TMPDIR=tmp,
               ZIG_GLOBAL_CACHE_DIR=str((ROOT/'global').resolve()),
               ZIG_LOCAL_CACHE_DIR=str((ROOT/'local').resolve()))
    subprocess.run(cmd+['-std=c++20','-O3','-fPIC','-shared','simulation/engine228.cpp',
                        '-o',str(LIB)],check=True,env=env)


if __name__=='__main__':
    build()
