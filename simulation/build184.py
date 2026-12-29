"""Versioned build of the multi-worker, open-arrival physical simulator."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from simulation.agentd_env import DEFINES

ROOT = Path(__file__).resolve().parents[1]/'runs'/'results'/'REBUILD184'
SRC = Path(__file__).resolve().parent/'edge184'
NATIVE = SRC.parent/'native'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def engine():
    ROOT.mkdir(exist_ok=True, parents=True)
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
    sources = {p.relative_to(SRC.parent).as_posix():sha(p) for p in
               sorted([*NATIVE.glob('*.hpp'),*SRC.glob('*.hpp'),SRC/'engine.cpp'])}
    version = subprocess.check_output(cmd+['--version'],text=True)
    info = dict(compiler=cmd,version=version,flags=flags,sources=sources)
    identity = hashlib.sha256(json.dumps(info,sort_keys=True).encode()).hexdigest()[:16]
    suffix = '.dll' if os.name=='nt' else '.dylib' if sys.platform=='darwin' else '.so'
    dst = ROOT/('agentd184_'+identity+suffix)
    manifest = dst.with_suffix('.json')
    if dst.exists() and manifest.exists() and json.loads(manifest.read_text('utf8'))['sha256']==sha(dst):
        return dst
    args = cmd+flags+[str(SRC/'engine.cpp'),'-o',str(dst)]
    env = dict(os.environ, ZIG_LOCAL_CACHE_DIR=str(ROOT/'zig-local'), ZIG_GLOBAL_CACHE_DIR=str(ROOT/'zig-cache'))
    with dst.with_suffix('.log').open('wb') as f:
        subprocess.run(args,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
    manifest.write_text(json.dumps(dict(info,command=args,sha256=sha(dst)),indent=2),encoding='utf8')
    return dst
