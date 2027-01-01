"""Node-level continuous engine. Node time in seconds, all link work in MiB."""
import ctypes as c
import numpy as np
from simulation.control203 import verify
from simulation.build205 import LIB
KEYS='ram ssd cpu bw prop demand r s scale work data inputs offset routes'.split()
STATS='arrivals done time upload cpu wire ingress_mib solo_cpu work wire_mib logical_mib solo_wire remote_mib remote_count stages longest ge1 ge10 ge128 ingress middle transfers uplink_mib floor'.split()
META='area open peak boundary time bound_slots hash_hi hash_lo net_solves max_gap gap_exceeds _11 _12 deployments _14 requested _16 _17 last_request_s common_solves general_solves cpu_round_sum cpu_round_max wire_round_sum wire_round_max'.split()
def pointers(x):
    return (c.c_void_p * len(x))(*(a.ctypes.data for a in x))

def library(path):
    h=c.CDLL(str(path.resolve()))
    h.create205.restype=c.c_void_p
    h.create205.argtypes=[c.c_void_p,c.c_int,c.c_int,c.c_int,c.c_uint64]
    h.create205.argtypes += [c.c_int,c.c_int]
    h.step205.argtypes=[c.c_void_p,c.c_void_p,c.c_double,c.c_int,c.c_void_p]
    h.step205.restype=c.c_char_p
    h.drop205.argtypes=[c.c_void_p]
    h.drop205.restype=None
    return h

class Engine:
    def __init__(self,w,seed,path=LIB,*,whole=False):
        self.w=w
        self.dll=library(path)
        n,m=len(w['ram']),w['bw'].shape[1]
        b,i=len(w['offset'])-1,len(w['r'])
        if not (1<=b<=16 and b<=i<=5*b):
            raise ValueError('catalogue incompatible with engine')
        if (w['routes'].shape!=(n,n,m) or w['prop'].shape!=(n,n) or
                w['bw'].shape[0]!=len(w['cpu']) or w['cpu'].shape[1]!=n or
                w['ssd'].shape!=(n,) or w['offset'][0] or w['offset'][-1]!=i or
                not np.isin(np.diff(w['offset']),[1,2,3,4,5]).all() or
                w['demand'].shape!=(len(w['cpu'])//3,n,b) or
                w['scale'].shape!=w['demand'].shape or w['work'].shape!=(i,n) or len(w['inputs'])!=b or
                any(w[k].shape!=(i,) for k in ['s','data'])):
            raise ValueError('mismatched shapes in physical catalogue')
        for k in ('cpu','bw','work','scale','inputs','r','s','ssd','ram'):
            if not(np.isfinite(w[k]).all() and (w[k]>0).all()):raise ValueError(k)
        for k in ('demand','data','prop'):
            if not(np.isfinite(w[k]).all() and (w[k]>=0).all()):raise ValueError(k)
        arrays=[w[k] for k in KEYS]
        for index,a in enumerate(arrays):
            if not a.flags.c_contiguous or a.dtype!=(np.int32 if index>=12 else np.float64):
                raise ValueError(KEYS[index])
        self.handle=self.dll.create205(pointers(arrays),n,m,len(w['cpu']),seed,b,i)
        if not self.handle:
            raise ValueError('invalid engine configuration')
        if whole:
            self.dll.bindWhole205.argtypes=[c.c_void_p]
            self.dll.bindWhole205.restype=c.c_int
            if self.dll.bindWhole205(self.handle)!=1:
                self.close()
                raise RuntimeError('whole-service mode unavailable')
        self.rec=dict(meta=np.zeros(32),stats=np.zeros((b,24)),hist=np.zeros(4096),
                      backlog=np.zeros(n),seen=np.zeros((n,b)),offered=np.zeros(n),
                      served=np.zeros(n),traffic=np.zeros(m),sent=np.zeros(m),
                      visits=np.zeros((i,n)),target=np.zeros((i,n),np.int32),refs=np.zeros((i,n),np.int32))
        self.out=pointers(list(self.rec.values()))

    def close(self):
        if self.handle:
            self.dll.drop205(self.handle)
            self.handle=None

    def run(self,x,until,drain=False):
        if x is not None:
            verify(self.w,x)
            x=np.ascontiguousarray(x,np.int32)
        error=self.dll.step205(self.handle,None if x is None else x.ctypes.data,
                               until,2*int(drain),self.out)
        if error:raise RuntimeError(error.decode())
        if x is not None and not np.array_equal(self.rec['target'],x):
            raise RuntimeError('requested and executed matrix differ')
        return self.rec

def pct(hist,q):
    k=np.searchsorted(hist.cumsum(),hist.sum()*q)
    a=2.**(k//128-12)
    return [a*(1+k%128/128),a*(1+(1+k%128)/128)]

def summary(rec,seconds,w):
    st=rec['stats']
    a=st.sum(0)
    meta=dict(zip(META,rec['meta'].tolist()))
    checks={}
    def balance(name,x,y):
        e=float(np.abs(x-y).sum()/max(np.abs(x).sum(),1))
        checks[name]=e
        if e>1e-7:raise ValueError((name,e))
    if not (np.array_equal(st[:,0],st[:,1]) and np.array_equal(st[:,14],st[:,1]*np.diff(w['offset']))
            and np.array_equal(np.repeat(st[:,1],np.diff(w['offset'])),rec['visits'].sum(1))
            and a[1]==rec['hist'].sum()==rec['seen'].sum()):
        raise ValueError("integer conservation")
    balance('arrivals',st[:,0],st[:,1])
    balance('stages',st[:,0]*np.diff(w['offset']),st[:,14])
    balance('stage_rows',np.repeat(st[:,1],np.diff(w['offset'])),rec['visits'].sum(1))
    balance('account',st[:,2],st[:,3:6].sum(1))
    balance('wire_parts',st[:,5],st[:,19:21].sum(1))
    balance('integral',np.array(a[2]),meta['area'])
    balance('node_seconds',rec['offered'],rec['served'])
    balance('link_mib',rec['traffic'],rec['sent'])
    balance('histogram',a[1],rec['hist'].sum())
    balance('volume',st[:,9],st[:,6]+st[:,12])
    n=len(w['ram'])
    for group in (rec['sent'][:n],rec['sent'][n:2*n]):balance('ports',np.array(group.sum()),a[9])
    if meta['open'] or rec['refs'].any():raise ValueError('not empty')
    if not np.isfinite(a).all():raise ValueError('nonfinite')
    meta.update(drain_s=max(0.,meta['last_request_s']-seconds),total_drain_s=meta['time']-seconds,
                numeric_pass=meta['gap_exceeds']==0 and meta['max_gap']<=1e-7)
    return dict(meta=meta,all_requests=int(a[0]),delay_ms=a[2]*1000/a[0],
                stable=meta['drain_s']<=900 and meta['boundary']<=10000,
                longest_s=float(st[:,15].max()),checks=checks,
                ms={k:float(a[STATS.index(k)]*1e3/a[0]) for k in
                    'upload cpu wire solo_cpu solo_wire ingress middle floor'.split()},
                percentiles_s=[pct(rec['hist'],q) for q in (.95,.99,.999)],
                businesses=[dict(zip(STATS,s.tolist())) for s in st])
