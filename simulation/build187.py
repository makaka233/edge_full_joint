"""Versioned build of the continuous-sharing, open-arrival physical simulator."""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from simulation.agentd_env import DEFINES

ROOT = Path(__file__).resolve().parents[1]/'runs'/'results'/'REBUILD187'
SRC = Path(__file__).resolve().parent/'edge187'
NATIVE = SRC.parent/'native'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sources(dynamic=False):
    files = [SRC/'engine.cpp', SRC.parent/'edge184'/'frame.hpp', SRC.parent/'edge185'/'workload.hpp']
    if dynamic:
        files.extend((SRC.parent/"edge190").glob("*.hpp"))
    for directory in (NATIVE, SRC):
        for suffix in ('*.hpp', '*.h', '*.inl'):
            files.extend(directory.rglob(suffix))
    return {p.relative_to(SRC.parent).as_posix():sha(p) for p in sorted(files)}


@contextmanager
def _build_lock(root):
    # A second CLI can start on another seed before the first build ends.
    # Hold a process lock through manifest publication, released on exit.
    with (root/'build187.lock').open('a+b') as lock:
        lock.seek(0)
        if os.name == 'nt':
            import msvcrt
            import time
            deadline = time.monotonic()+600.
            while True:
                try:
                    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError:
                    if time.monotonic() >= deadline:
                        raise
                    time.sleep(.2)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def engine(*, dynamic=False):
    root=ROOT.parent/'REBUILD190' if dynamic else ROOT
    root.mkdir(exist_ok=True, parents=True)
    with _build_lock(root):
        return _engine(root, dynamic)


def _engine(root, dynamic):
    zig = 'zig.exe' if os.name=='nt' else 'zig'
    tool = ROOT.parent/'REBUILD173'/'toolchain'/'ziglang'/zig
    compiler = os.environ.get('CXX') or (str(tool) if tool.is_file() else None) or shutil.which(zig) or shutil.which('g++')
    if not compiler:
        raise RuntimeError('C++17 toolchain required')
    cmd = [compiler]+(['c++'] if Path(compiler).name in ('zig','zig.exe') else [])
    flags = ['-std=c++17','-O3','-DNDEBUG','-shared']
    flags.extend('-D'+d for d in (*DEFINES,'AGENTD174','AGENTD175','AGENTD179','REBUILD160_LATENCY_AUDIT',
                                'AGENTD181','AGENTD181_FINITE','AGENTD182'))
    if os.name!='nt':
        flags.append('-fPIC')
    flags.extend(['-I',str(NATIVE)])
    if dynamic:
        flags.append("-DEDGE190")
    native = sources(dynamic)
    version = subprocess.check_output(cmd+['--version'],text=True)
    info = dict(compiler=cmd,version=version,flags=flags,sources=native)
    identity = hashlib.sha256(json.dumps(info,sort_keys=True).encode()).hexdigest()[:16]
    suffix = '.dll' if os.name=='nt' else '.dylib' if sys.platform=='darwin' else '.so'
    prefix="agentd190" if dynamic else "agentd187"
    dst = root/(prefix+'_'+identity+suffix)
    manifest = dst.with_suffix('.json')
    if dst.exists() and manifest.exists():
        prior = json.loads(manifest.read_text('utf8'))
        if prior['sha256'] != sha(dst) or any(prior.get(k)!=v for k,v in info.items()):
            raise ValueError('inconsistent cached simulator, preserving original evidence')
        return dst
    args = cmd+flags+[str(SRC/'engine.cpp'),'-o',str(dst)]
    env = dict(os.environ, ZIG_LOCAL_CACHE_DIR=str(root/'zig-local'), ZIG_GLOBAL_CACHE_DIR=str(root/'zig-cache'))
    with dst.with_suffix('.log').open('wb') as f:
        subprocess.run(args,cwd=root,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
    if sources(dynamic) != native:
        raise RuntimeError('physical source changed during compilation')
    tmp = manifest.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(dict(info,command=args,sha256=sha(dst)),indent=2),encoding='utf8')
    os.replace(tmp,manifest)
    return dst
