"""Python controller for a single isolated REBUILD195 physical system."""
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
from functools import lru_cache

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "simulation/edge195"
OUT = ROOT / "runs/results/REBUILD195"
STEP = 7200
METRICS = """requests completed area outstanding wired access peak cpu on_cpu activation
waiting residence longest over_1s cores_done dual_gap jobs stage_MB off_host_MB
backbone_MB bits_done_Mbit offered_Mbit switches new_replicas read_GiB commits
initial_setup_s events time switching pending source_hi source_lo offered_cores
p95 p99 p999 ge_1000s r1_upload schedule_hash""".split()
PTR = ct.c_void_p
I = ct.c_int
D = ct.c_double
SELECT = ct.CFUNCTYPE(I, I, I, I, I, D, ct.POINTER(D))


@lru_cache(maxsize=2)
def native(round_id='REBUILD195'):
    if round_id not in ('REBUILD195','REBUILD196'):
        raise ValueError(round_id)
    folder = OUT.parent / round_id / 'native'
    folder.mkdir(parents=True, exist_ok=True)
    zig = OUT.parent / 'REBUILD173/toolchain/ziglang/zig.exe'
    cmd = [str(zig), 'c++'] if zig.is_file() else [os.getenv("CXX") or shutil.which("g++") or "c++"]
    flags = ['-std=c++17', '-O3', '-shared']
    if os.name != "nt":
        flags.append("-fPIC")
    info = dict(files={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(SRC.glob('*'))
                       if p.suffix in ('.cpp','.hpp')},
                compiler=subprocess.check_output(cmd+['--version'], text=True), flags=flags)
    key = hashlib.sha256(json.dumps(info,sort_keys=True).encode()).hexdigest()[:20]
    dll = folder / (key + ('.dll' if os.name=='nt' else '.so'))
    manifest = dll.with_suffix('.json')
    if not (dll.exists() and manifest.exists()):
        env = dict(os.environ, ZIG_LOCAL_CACHE_DIR=str(folder/'local'), ZIG_GLOBAL_CACHE_DIR=str(folder/'global'))
        subprocess.run(cmd+flags+[str(SRC/'engine.cpp'),'-o',str(dll)], env=env, check=True)
        info['sha256'] = hashlib.sha256(dll.read_bytes()).hexdigest()
        manifest.write_text(json.dumps(info, indent=2),encoding='utf8')
    if hashlib.sha256(dll.read_bytes()).hexdigest() != json.loads(manifest.read_text('utf8'))['sha256']:
        raise RuntimeError("library fingerprint mismatch")
    lib = ct.CDLL(str(dll))
    for name, result, args in [
        ('open195', PTR, [I,ct.c_uint64,PTR,I,PTR]), ('close195',None,[PTR]),
        ('step195', I, [PTR,PTR,D,PTR]), ('err195',ct.c_char_p,[])]:
        f = getattr(lib, name)
        f.argtypes, f.restype = args, result
    return lib


def validate(spec, x):
    a = np.asarray(x)
    if a.shape != (22,spec['nodes']) or not ((a==0)|(a==1)).all() or not a.any(axis=1).all():
        raise ValueError('D must provide a complete binary matrix with all stages covered')
    for required, available in [('memory','ram'), ('storage','ssd')]:
        if np.any(np.asarray(spec[required]) @ a > spec[available]):
            raise ValueError('deployment exceeds '+available)
    return np.ascontiguousarray(a,dtype=np.uint8)


def payload(s, r1_stream=False, lookahead=False):
    n = s['nodes']
    if [i for c in s['chains'] for i in c] != list(range(22)) or len(s['chains']) != 8 or not all(s['chains']):
        raise ValueError('invalid chains')
    values = []
    for k, width in [('ram',n),('ssd',n),('capacity',n),('memory',22),('storage',22),
                     ('parallelism',22),('incoming',22),('outgoing',22),('work',22*n),('rates',8)]:
        v = np.asarray(s[k], dtype=float).ravel()
        if v.size!=width or not np.all((v>0)&np.isfinite(v)):
            raise ValueError(k)
        values.extend(v)
    values.extend([c[0] for c in s['chains']]+[22])
    vals = [s[k] for k in ('upload','download','terminal_rtt','local_read')]+[len(s['links'])]+s['links']
    if not np.all(np.isfinite(vals)) or min(vals)<=0:
        raise ValueError('invalid rates')
    values.extend(vals[:5]+[int(r1_stream),int(lookahead)]+vals[5:])
    for row in s['paths']:
        for p in row:
            values.extend([len(p),*p])
    return np.asarray(values,dtype=np.float64)


class World:
    """step(X) for an external D call, step(None) for T hold. Select S per stage."""
    def __init__(self, spec, seed, scheduler=None, *, lookahead=False, r1_stream=False,
                 round_id='REBUILD195'):
        self.spec, self.lib = spec, native(round_id)
        self.failed = None
        self.closed = self.finished = self.initialized = False

        def select(b,i,src,n,size,values):
            try:
                j = scheduler(b,i,src,size,np.ctypeslib.as_array(values,shape=(n,)).copy())
                if not isinstance(j,(int,np.integer)) or not 0<=j<n:
                    raise ValueError('invalid S index')
                return int(j)
            except Exception as exc:
                self.failed = exc
                return -1
        self.fn = SELECT(select) if scheduler is not None else None
        v = payload(spec,r1_stream,lookahead)
        n = spec['nodes']
        self.ptr = self.lib.open195(n,seed,v.ctypes.data,len(v),self.fn)
        if not self.ptr:
            raise RuntimeError(self.lib.err195().decode())
        self.layout = dict(counts=(8,),costs=(8,),demand=(n//4,8),cpu_work=(n,),
                           link_mbit=(len(spec['links']),),dispatch=(22,n),ready=(22,n))
        self.size = len(METRICS)+sum(int(np.prod(d)) for d in self.layout.values())
        self.last_area = 0.

    def __enter__(self):
        return self

    def __exit__(self,*args):
        self.close()

    def close(self):
        if not self.closed:
            self.lib.close195(self.ptr)
            self.closed = True

    def _advance(self, action, seconds):
        if self.closed or self.finished:
            raise RuntimeError('system closed or settled')
        if action is None and not self.initialized:
            raise ValueError('initial D action required')
        x = validate(self.spec,action) if action is not None else None
        result = np.empty(self.size,np.float64)
        if self.lib.step195(self.ptr, None if x is None else x.ctypes.data, seconds, result.ctypes.data):
            self.finished = True
            raise RuntimeError(self.lib.err195().decode()) from self.failed
        self.initialized = True
        self.finished = seconds==0
        row = dict(zip(METRICS,result.tolist()))
        row['outstanding'] = row['requests']-row['completed']
        row['step_area'] = row['area']-self.last_area
        self.last_area = row['area']
        offset = len(METRICS)
        for k, shape in self.layout.items():
            end = offset+int(np.prod(shape))
            row[k] = result[offset:end].reshape(shape)
            offset=end
        return row

    def step(self, action=None, *, seconds=STEP):
        if not np.isfinite(seconds) or seconds<=0:
            raise ValueError('positive observation interval required')
        return self._advance(action,seconds)

    def settle(self):
        return self._advance(None,0)
