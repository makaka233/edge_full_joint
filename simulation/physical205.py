"""Node-level continuous engine. Node time in seconds, all link work in MiB."""
import ctypes as c
import operator
import numpy as np
from simulation.control203 import verify
from simulation.build205 import LIB
KEYS='ram ssd cpu bw prop demand r s scale work data inputs offset routes'.split()
STATS='arrivals done time upload cpu wire ingress_mib solo_cpu work wire_mib logical_mib solo_wire remote_mib remote_count stages longest ge1 ge10 ge128 ingress middle transfers uplink_mib floor'.split()
META=('area open peak boundary time bound_slots hash_hi hash_lo net_solves max_gap gap_exceeds '
      'cpu_solves stages_choices deployments physical_events requested _16 _17 last_request_s '
      'common_solves general_solves cpu_round_sum cpu_round_max wire_round_sum wire_round_max '
      'cpu_solve_s wire_solve_s dispatch_s social ideal').split()
REQUEST_COLUMNS = ('arrival_id service arrival_s upload_s ingress_s cpu_s middle_s completion_s '
                   'floor_s node0 node1 node2 node3 node4 access size').split()
DISPATCH_COLUMNS = 'eta_s inbound_s base_s suffix_s solo_s backlog_s cpu input_mib size local'.split()
_Dispatch = c.CFUNCTYPE(c.c_int, c.c_int, c.c_int, c.POINTER(c.c_int), c.POINTER(c.c_double))


def _callback(dispatch, errors):
    @_Dispatch
    def invoke(stage, count, nodes, features):
        try:
            # Copies keep user code independent of the native decision buffers.
            options=np.ctypeslib.as_array(nodes,shape=(count,)).copy()
            state=np.ctypeslib.as_array(features,shape=(count,len(DISPATCH_COLUMNS))).copy()
            selected=operator.index(dispatch(stage,options,state))
            if not 0<=selected<2**31:
                raise ValueError("Agent-S returned an invalid node index")
            return selected
        except BaseException as error:
            errors.append(error)
            return -1
    return invoke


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
    """Continuous trajectory. Dispatch takes (stage, candidate nodes, DISPATCH_COLUMNS)
    and returns one actual node ID. The fixed scheduler is used when omitted.

    With social=True, eta_s is a predicted marginal cost, base_s covers the
    current colocated block including slowdown to others, and suffix_s covers
    the continuation after leaving that block. solo_s still denotes one stage.
    ideal=True is an all-ones capacity relaxation for diagnostics only.
    """
    def __init__(self,w,seed,path=LIB,*,whole=False,record=False,dispatch=None,profile=False,
                 social=False,ideal=False):
        self.w=w
        self._ideal=bool(ideal)
        self._running=False
        self._started=False
        self._drained=False
        self._until=0.
        self._record=record
        self._errors=[]
        if dispatch is not None and not callable(dispatch):
            raise TypeError('dispatch must be callable')
        self.dll=library(path)
        n,m=len(w['ram']),w['bw'].shape[1]
        b,i=len(w['offset'])-1,len(w['r'])
        if not (1<=b<=16 and b<=i<=5*b):
            raise ValueError('catalogue incompatible with engine')
        if (n==0 or len(w['cpu'])==0 or len(w['cpu'])%3 or
                w['routes'].shape!=(n,n,m) or w['prop'].shape!=(n,n) or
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
        if (not np.isin(w['routes'],[0,1]).all() or
                not np.array_equal(w['routes'].any(-1),~np.eye(n,dtype=bool))):
            raise ValueError('invalid path incidence')
        arrays=self._arrays=[w[k] for k in KEYS]
        for index,a in enumerate(arrays):
            if not a.flags.c_contiguous or a.dtype!=(np.int32 if index>=12 else np.float64):
                raise ValueError(KEYS[index])
        configure=None
        if record or profile or dispatch is not None or social or ideal:
            configure=self.dll.configure208 if social or ideal else self.dll.configure207
            configure.argtypes=[c.c_void_p,c.c_int,c.c_void_p]
            configure.restype=c.c_int
            self.dll.requests207.argtypes=[c.c_void_p,c.c_void_p,c.c_size_t]
            self.dll.requests207.restype=c.c_int
            self._dispatch=None if dispatch is None else _callback(dispatch,self._errors)
        self.handle=self.dll.create205(pointers(arrays),n,m,len(w['cpu']),seed,b,i)
        if not self.handle:
            raise ValueError('invalid engine configuration')
        if configure is not None:
            flags=int(bool(record))+2*int(bool(profile))+4*int(bool(social))+8*int(bool(ideal))
            if configure(self.handle,flags,self._dispatch)!=1:
                self.close()
                raise RuntimeError('cannot configure request accounting or dispatch')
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
        if self._running:
            raise RuntimeError('cannot close a running engine')
        if self.handle:
            self.dll.drop205(self.handle)
            self.handle=None

    def requests(self):
        """Copy completed requests in completion order, with offline diagnostics.

        floor_s assumes every stage can run alone on any empty feasible host at
        peak capacity across the entire trace. The ideal diagnostic considers
        all hosts. The offline bound must never enter policy state.
        Unlike STATS['floor'] (arrival-frame estimate), this is a lower bound.
        Columns node0..node4 record the actual chain, padded with -1.
        """
        if not self.handle or self._running or not self._record:
            raise RuntimeError('request records unavailable')
        records=np.empty((int(self.rec['stats'][:,1].sum()),len(REQUEST_COLUMNS)))
        if self.dll.requests207(self.handle,records.ctypes.data,records.size)!=1:
            raise RuntimeError('inconsistent completion count')
        return records

    def run(self,x,until,drain=False):
        if self._running or not self.handle or self._drained:
            raise RuntimeError('engine busy, closed or drained')
        if not self._started and x is None:
            raise ValueError('initial deployment required')
        if not self._until<=until<=len(self.w['cpu'])*300.:
            raise ValueError('invalid interval')
        if x is not None:
            if self._ideal:
                if x.shape!=self.w['work'].shape or not np.all(x==1):
                    raise ValueError('ideal diagnostic requires every position')
            else:
                verify(self.w,x)
            x=np.ascontiguousarray(x,np.int32)
        self._running=True
        try:
            error=self.dll.step205(self.handle,None if x is None else x.ctypes.data,
                                   until,2*int(bool(drain)),self.out)
        finally:
            self._running=False
        if error:
            # Invalid installs fail before any event. Dispatch failures and
            # numerical faults may leave an event half-executed.
            if error not in (b'illegal target',b'incomplete whole service'):
                self.close()
            if self._errors:
                raise self._errors.pop()
            raise RuntimeError(error.decode())
        self._started=True
        self._until=until
        self._drained=bool(drain)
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
    if not a[0]:raise ValueError('cannot score zero requests')
    if not all(np.isfinite(value).all() for value in rec.values()):raise ValueError('nonfinite')
    meta.update(drain_s=max(0.,meta['last_request_s']-seconds),total_drain_s=meta['time']-seconds,
                numeric_pass=meta['gap_exceeds']==0 and meta['max_gap']<=1e-7)
    if not meta['numeric_pass']:raise ValueError('wire duality gap exceeds 1e-7')
    return dict(meta=meta,all_requests=int(a[0]),delay_ms=a[2]*1000/a[0],
                stable=meta['drain_s']<=900 and meta['boundary']<=10000,
                longest_s=float(st[:,15].max()),checks=checks,
                ms={k:float(a[STATS.index(k)]*1e3/a[0]) for k in
                    'upload cpu wire solo_cpu solo_wire ingress middle floor'.split()},
                percentiles_s=[pct(rec['hist'],q) for q in (.95,.99,.999)],
                businesses=[dict(zip(STATS,s.tolist())) for s in st])
