"""One world owns one open physical stream, including its drain."""
import ctypes as C
from functools import lru_cache
from pathlib import Path
import hashlib, json, os, shutil, subprocess, threading
import numpy as np
from simulation.catalog192 import M, AP, B, key, draw, DAY, FIRST

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'runs/results/REBUILD192'
SRC=ROOT/'simulation/edge192'
P,I,U=C.c_void_p,C.c_int,C.c_uint64
STEP=8
HORIZON=28*DAY
build_lock=threading.Lock()

def ptr(x):
    if x is None:return None
    if not x.flags.c_contiguous:raise ValueError("non-contiguous")
    return x.ctypes.data

def revision():
    return subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()

def compile_lib():
    folder=OUT/'native'
    folder.mkdir(parents=True,exist_ok=True)
    zig=OUT.parent/'REBUILD173/toolchain/ziglang/zig.exe'
    cmd=[str(zig),'c++'] if zig.is_file() else [os.getenv('CXX') or shutil.which('g++')]
    flags=['-O3','-std=c++17','-DNDEBUG','-shared']
    if os.name!='nt':flags.append('-fPIC')
    def source():
        return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(SRC.iterdir()) if p.suffix in ('.hpp','.cpp')}
    files=source()
    info=dict(source=files,version=subprocess.check_output(cmd+['--version'],text=True),flags=flags)
    token=hashlib.sha256(json.dumps(info,sort_keys=True).encode()).hexdigest()[:20]
    path=folder/(token+('.dll' if os.name=='nt' else '.so'))
    manifest=path.with_suffix('.json')
    if not (path.exists() and manifest.exists()):
        run=cmd+flags+[str(SRC/x) for x in files if x.endswith('.cpp')]+['-o',str(path)]
        env=dict(os.environ,ZIG_LOCAL_CACHE_DIR=str(folder/'local'),ZIG_GLOBAL_CACHE_DIR=str(folder/'global'))
        with path.with_suffix('.log').open('wb') as log:
            c=subprocess.run(run,env=env,stdout=log,stderr=subprocess.STDOUT)
        if c.returncode:raise RuntimeError(path.with_suffix('.log').read_text(errors='replace')[-3000:])
        if source()!=files:raise ValueError('source changed during build')
        manifest.write_text(json.dumps(dict(info,command=run,sha=hashlib.sha256(path.read_bytes()).hexdigest()),indent=2),encoding='utf8')
    if json.loads(manifest.read_text('utf8'))['sha']!=hashlib.sha256(path.read_bytes()).hexdigest():raise ArithmeticError('binary fingerprint')
    return path

@lru_cache(maxsize=1)
def load():
    with build_lock:
        lib=C.CDLL(str(compile_lib()))
    def decl(name,ret,*args):
        f=getattr(lib,'e192_'+name);f.restype=ret;f.argtypes=list(args)
    decl('error',C.c_char_p)
    decl('new',P,I,I,U,U,*([P]*7))
    decl('delete',None,P)
    decl('copy',P,P)
    decl('config',I,P,P,P)
    decl('ledger',None,P,P,P,P)
    decl('run',I,P,P,P,P,I,I,*([P]*9))
    decl('begin',P,I,P,P,P)
    decl('choose',I,P,I,I,P)
    decl('free',None,P)
    return lib

def native_error():
    return RuntimeError(load().e192_error().decode())

class Prefix:
    def __init__(self,s,pins):
        self.n=s.n
        if pins.shape!=(M,s.n) or pins.dtype!=np.uint8 or (pins>1).any():raise ValueError('pins')
        if any(v.dtype!=np.int32 or v.shape!=(M+s.n,) or np.min(v)<0 for v in (s.ram,s.disk)):
            raise ValueError('capacity shape or unit')
        if any((v[:M].astype('int64')@pins>v[M:]).any() for v in (s.ram,s.disk)):
            raise ValueError('overcommitted pins')
        self._mask=None
        self.lib=load()
        self.h=self.lib.e192_begin(self.n,ptr(s.ram),ptr(s.disk),ptr(pins))
        if not self.h:raise native_error()
    def choices(self,previous=-1):
        if not self.h:raise ValueError('closed prefix')
        if type(previous) is not int and not isinstance(previous,np.integer):raise ValueError('choice type')
        previous=int(previous)
        if previous!=-1 and (not 0<=previous<self.n*M or self._mask is None or not self._mask[previous]):
            raise ValueError('unavailable prefix choice')
        a=np.empty(self.n*M+1,np.uint8)
        count=self.lib.e192_choose(self.h,self.n,previous,ptr(a))
        if count<0:raise native_error()
        if not count:raise ArithmeticError('no full physical deployment')
        self._mask=a.tobytes()
        return a
    def __enter__(self):return self
    def __exit__(self,*exc):self.lib.e192_free(self.h);self.h=None

def quantile(hist,p):
    # 512 bins per octave, returning the upper edge.
    if not hist.sum():return None
    k=np.searchsorted(np.cumsum(hist),max(1,np.ceil(hist.sum()*p)))
    return float(2**((int(k)+1)/512-24))

class World:
    def __init__(self,estate,windows,*,dispatch=0,neural=None,density=1.0,tape=None,management=None):
        self.s=s=estate
        self.end=windows
        self.t=0
        self.history=np.zeros((windows,AP,B),np.int32)
        self.pins=np.zeros((M,s.n),np.uint8)
        self.previous=np.zeros_like(self.pins)
        self.cached=np.zeros_like(self.pins)
        self.management=management
        self.pulls=[]
        self.exposure=[]
        self.resources=s.n+s.edges+AP
        self.residual=np.zeros((self.resources,2))
        self.cdf,self.caps=s.exogenous(windows,density=density) if tape is None else tape
        if self.cdf.shape!=(windows,AP*B) or self.caps.shape!=(windows,self.resources):raise ValueError('tape')
        if self.cdf.dtype!=np.float64 or self.caps.dtype!=np.float64 or not np.isfinite(self.cdf).all() or np.any(self.cdf[:,0]<0) or np.any(np.diff(self.cdf,axis=1)<0):raise ValueError('flow')
        if not np.isfinite(self.caps).all() or np.min(self.caps)<=0:raise ValueError('rates')
        self.hist=np.zeros(32768,np.uint64)
        self.digest=np.zeros(1,np.uint64)
        self.out=np.zeros((windows,24))
        self.net=None if neural is None else np.ascontiguousarray(neural,dtype='d')
        if self.net is not None and (self.net.size!=64 or not np.isfinite(self.net).all()):raise ValueError('S')
        self.lib=load()
        self.h=self.lib.e192_new(s.n,s.edges,key(s.split,s.index,'arrival'),key(s.split,s.index,('S',dispatch)),
                         *map(ptr,(s.route,s.dst,s.entry,s.ram,s.disk,s.work,s.mb)))
        if not self.h:raise native_error()
        if management is not None:
            try:
                layers,speed=management
                if layers.shape!=(M,) or speed.shape!=(s.n,) or layers.dtype!=np.float64 or speed.dtype!=np.float64:
                    raise ValueError('management geometry')
                if self.lib.e192_config(self.h,ptr(layers),ptr(speed)):raise native_error()
            except BaseException:
                self.lib.e192_delete(self.h);self.h=None;raise
        self.resources_sum=np.zeros((self.resources,8))
        self.pairs_sum=np.zeros((M,s.n,4))
        self.last=None
    def __enter__(self):return self
    def __exit__(self,*exc):
        self.lib.e192_delete(self.h);self.h=None
    def observe(self):
        # No keys, source populations, future realisations or hidden intensities.
        s=self.s
        if not self.h or self.t>=self.end:raise ValueError('terminal')
        return dict(n=s.n,xy=s.xy,entry=s.entry,src=s.src,dst=s.dst,paths=s.paths,
                    ram=s.ram,disk=s.disk,work=s.work,mb=s.mb,nominal=s.rates,
                    current=self.caps[self.t].copy(),t=self.t,remaining=self.end-self.t,
                    history=self.history[:self.t].copy(),deployed=self.previous.copy(),
                    pinned=self.pins.copy(),live=self.residual.copy(),last=self.last,
                    cached=self.cached.copy(),management=self.management)
    def branch(self,end=None):
        """Value snapshot within the SAME system. End is an absolute frame."""
        import copy
        if end is None:end=self.end
        if not self.h or not self.t<end<=self.end:raise ValueError('invalid branch')
        b=copy.copy(self)
        b.end=end
        for attr in ('pins','cached','previous','hist','residual','digest','resources_sum','pairs_sum'):
            setattr(b,attr,getattr(self,attr).copy())
        for attr in ('history','out'):
            setattr(b,attr,getattr(self,attr)[:end].copy())
        b.cdf,b.caps=self.cdf[:end],self.caps[:end]
        b.last=copy.deepcopy(self.last)
        b.exposure=copy.deepcopy(self.exposure)
        b.pulls=copy.deepcopy(self.pulls)
        b.net=copy.deepcopy(self.net)
        b.h=self.lib.e192_copy(self.h)
        if not b.h:raise native_error()
        return b
    def check(self,x):
        s=self.s
        if x.shape!=(M,s.n) or not np.isin(x,[0,1]).all() or not np.all(x.sum(1)):raise ValueError('binary coverage')
        both=np.maximum(x,self.pins)
        for a in s.ram,s.disk:
            if (a[:M].astype('int64')@both>a[M:]).any():raise ValueError('physical capacity')
    def advance(self,action,count=STEP):
        if not self.h or count<1 or count+self.t>self.end:raise ValueError('clock')
        self.check(action)
        x=np.ascontiguousarray(action,dtype=np.uint8)
        k=slice(self.t,self.t+count); finish=k.stop==self.end
        res=np.zeros_like(self.resources_sum);pairs=np.zeros_like(self.pairs_sum)
        fail=self.lib.e192_run(self.h,ptr(x),ptr(self.cdf[k]),ptr(self.caps[k]),count,finish,
             *map(ptr,(self.out[k],res,pairs,self.hist,self.history[k],self.pins,self.residual,self.digest,self.net)))
        if fail:raise native_error()
        dt=np.zeros(self.resources+1);mv=np.zeros(2)
        self.lib.e192_ledger(self.h,ptr(dt),ptr(self.cached),ptr(mv))
        np.testing.assert_allclose(dt.sum(),self.out[k,3].sum(),rtol=2.e-8,atol=1.e-7)
        self.exposure.append(dt);self.pulls.append(mv)
        self.resources_sum+=res;self.pairs_sum+=pairs;self.t=k.stop
        self.previous=x.copy();self.last=(res,pairs,self.out[k].copy())
        if finish:
            a=self.out.sum(0)
            inv=np.diff(FIRST)@self.history.sum((0,1),dtype=np.int64)
            if not (int(a[0])==int(a[1])==int(self.hist.sum())==int(self.history.sum()) and
                    int(inv)==int(a[6])==int(self.pairs_sum[:,:,0].sum()) and
                    not self.pins.any() and not self.residual.any()):raise ArithmeticError('inventory')
            wait=sum(d[-1] for d in self.exposure)
            np.testing.assert_allclose([a[2],a[3],a[8:11].sum()+wait,self.resources_sum[:,2].sum()+wait],
                                       self.out[-1,20],rtol=1.e-8,atol=1.e-9)
        return self.last
    def summary(self):
        if self.t!=self.end:raise ValueError('incomplete episode')
        a=self.out.sum(0);n=int(a[0])
        def ratio(x,y):return (x/np.maximum(y,1e-30)).tolist()
        return dict(requests=n,decisions=int(a[6]),free=int(a[7]),hash=int(self.digest[0]),
                elapsed_physical=self.out[-1,19],total=self.out[-1,20],
                delay=self.out[-1,20]/max(n,1),peak=int(self.out[:,5].max()),backlog=int(self.out[:,4].max()),
                drain=int(self.out[-1,4]),p95=quantile(self.hist,.95),p99=quantile(self.hist,.99),
                p999=quantile(self.hist,.999),maximum=float(self.out[:,17].max()),
                cpu_wire_radio=ratio(a[8:11],max(n,1)),pulls=int(sum(p[0] for p in self.pulls)),
                pull_mbit=sum(p[1] for p in self.pulls),startup=sum(d[-1] for d in self.exposure)/max(n,1),
                contested=ratio(a[11:14],a[8:11]),cross=ratio(a[14:17],a[8:11]))
