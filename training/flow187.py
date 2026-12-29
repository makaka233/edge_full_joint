"""REBUILD187 pooled CPU and continuously shared wired and wireless links.

The queue signal measures excess residence above exclusive
service at the *whole* resource rate. served is work normalized by that
rate. Their sum, before final settlement, must equal boundary residence.
"""
from contextlib import nullcontext
import ctypes as ct
from functools import lru_cache
import hashlib
from pathlib import Path

import numpy as np

from simulation.build187 import ROOT, engine
from training.flow179 import _BINS, quantiles

PERIOD = 7200
P = ct.c_void_p
I = ct.c_int
U = ct.c_uint64
D = ct.POINTER(ct.c_double)
B = ct.POINTER(ct.c_uint8)
FP = ct.POINTER(U)
def _shapes(n, e, dynamic):
    # The source clock and the 32 wireless queues are independent of
    # the number of compute sites. Preserve all AP histories before mapping.
    r=n+e
    d=22*r+32
    state=dict(nodes=(n,3),workers=(n,),stages=(22,8),alpha=(8,),beta=(8,),
               kernel=(22,),hardware=(n,),factor=(22,n),links=(e,3),
               routes=(n,n,e),carry=(22,r,4))
    if dynamic:
        state.update(ingress=(32,), nominal=(e,), xy=(n,2), radio=(22,32,2))
    step=dict(metrics=(10,),dwell=(d,),boundary_dwell=(d,),served=(22,r),
              od=(22,n,n),completed_stage=(22,n),windows=(8,32,8),queue=(22,r))
    return state,step


_STATE,_STEP=_shapes(32,104,False)


def digest(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def array_buffer(spec):
    n = sum(int(np.prod(v)) for v in spec.values())
    buf = np.zeros(n)
    out = {}
    pos=0
    for k,v in spec.items():
        end = pos+int(np.prod(v))
        out[k] = buf[pos:end].reshape(v)
        pos=end
    return buf,out


@lru_cache(maxsize=8)
def library(dll):
    api = ct.CDLL(str(dll))
    for name, ret, args in (
        ('create',P,[U,D,I,I]),('fork',P,[P,I]),('delete',None,[P]),('error',ct.c_char_p,[]),
        ('state',I,[P,D]),('step',I,[P,B,D,FP]),('histogram',I,[P,FP]),('supply',I,[P,D]),('contract',I,[P,D])):
        f = getattr(api,'edge187_'+name)
        f.argtypes,f.restype = args,ret
    if hasattr(api,'edge190_nodes'):
        for f in (api.edge190_nodes,api.edge190_edges):
            f.argtypes,f.restype=[P],I
    return api


def require(ok, label):
    if not ok:
        raise ArithmeticError('187 physical check failed: '+label)


def metrics(t, periods, y):
    a,c,p,age,delay,area,time,done = y[:8]
    return dict(t=t,periods=periods,arrived=int(a),completed=int(c),pending=int(p),age=float(age),
                delay=float(delay),area=float(area),time=float(time),done=bool(done))


class World:
    def __init__(self,dll,seed,periods,mode=14,table=None,*,work_gate=None):
        if mode not in (8,10,11,12,13,14,15,20) or not 0<=seed<2**64 or not 1<=periods<2**31:
            raise ValueError('invalid workload, seed or length')
        self._gate=work_gate if work_gate is not None else nullcontext()
        if table is None:
            if mode==20:
                from simulation.catalog190 import table190
                table=table190()
            else:
                from simulation.catalog187 import table187
                table=table187()
        table = np.ascontiguousarray(table,dtype=np.float64)
        if table.shape!=(32,8) or not np.isfinite(table).all() or table.min()<=0:
            raise ValueError('invalid runtime coefficients')
        self.api = library(Path(dll).resolve())
        self.dynamic=mode==20
        if self.dynamic != hasattr(self.api,'edge190_nodes'):
            raise ValueError('incompatible simulator ABI')
        self.handle = self.api.edge187_create(int(seed),table.ctypes.data_as(D),mode,periods)
        self._check(not self.handle)
        self.n,self.e=32,104
        if self.dynamic:
            self.n=self.api.edge190_nodes(self.handle)
            self.e=self.api.edge190_edges(self.handle)
            if self.n<1 or self.e<0 or self.e%2 or self.e>self.n*(self.n-1):
                self.close()
                raise ValueError('invalid site/edge dimensions')
        self._obs_shape,self._step_shape=_shapes(self.n,self.e,self.dynamic)
        self.history=np.zeros((24,32,8))
        self.valid=np.zeros(24,dtype=bool)
        self.previous=np.zeros((22,self.n))
        self.m=metrics(0,periods,np.zeros(10))
        self.fp=np.zeros(4,np.uint64)
        self.periods=periods
        self._state=None
        try:
            s=self.observe()
            self.network_digest=digest(s['links'],s['routes'])
            self.factor_digest=digest(s['factor'])
            self.ids_digest=digest(s['kernel'],s['hardware'])
            np.testing.assert_array_equal(s['factor'],table[s['kernel'][:,None],s['hardware'][None,:]])
        except BaseException:
            self.close()
            raise

    def _check(self,error):
        if error:
            raise RuntimeError((self.api.edge187_error() or b'native error').decode(errors='replace'))

    def close(self):
        if self.handle:
            self.api.edge187_delete(self.handle)
            self.handle=None

    def __enter__(self):
        return self

    def __exit__(self,*args):
        self.close()

    def fork(self, periods=None):
        n=self.periods if periods is None else int(periods)
        if not self.m['t']<n<=self.periods:
            raise ValueError('invalid endpoint')
        other=object.__new__(World)
        other.__dict__=self.__dict__.copy()
        other.handle=self.api.edge187_fork(self.handle,n)
        other._check(not other.handle)
        other.periods=n
        other.m=dict(self.m,periods=n)
        other.fp=self.fp.copy()
        if self.dynamic:
            other._state=None  # horizon may have changed; refresh remaining_periods
        # History and previous are replaced, never mutated on step.
        return other

    def metrics(self):
        return self.m.copy()

    def fingerprint(self):
        return self.fp.copy()

    def observe(self):
        if not self.handle or self.m['done']:
            raise ValueError('no live state')
        if self._state is None:
            raw,s=array_buffer(self._obs_shape)
            self._check(self.api.edge187_state(self.handle,raw.ctypes.data_as(D)))
            require(np.isfinite(raw).all(),'observation')
            for key in ('workers','kernel','hardware'):
                s[key]=s[key].astype(np.int64)
            require(np.all(s['workers']>0) and np.all(s['nodes']>0),'server capacity')
            require(np.all(s['links'][:,2]>0) and np.isin(s['routes'],[0.,1.]).all(),'links')
            require((s['carry']>=-1.e-6).all(),'outstanding work')
            s['carry']=s['carry'].clip(min=0.)
            s.update(t=self.m['t'],previous=self.previous,history=self.history,valid=self.valid)
            if self.dynamic:
                require(np.all((s['ingress']>=0)&(s['ingress']<self.n)),'ingress')
                s['ingress']=s['ingress'].astype(np.int64)
                s['remaining_periods']=self.periods-self.m['t']
                require(np.all(s['links'][:,2]<=s['nominal']),'link reservation')
                require(s['radio'][:,:,0].sum()+s['carry'][:,:,0].sum()==self.m['pending'],
                        'radio, CPU and network inventory')
            s['contract']=np.zeros(self.n)
            self._check(self.api.edge187_contract(self.handle,s['contract'].ctypes.data_as(D)))
            self._state=s
        return {k:v.copy() if isinstance(v,np.ndarray) else v for k,v in self._state.items()}

    def step(self,x):
        raw=np.asarray(x)
        if raw.shape!=(22,self.n) or not np.isin(raw,[0,1]).all() or not raw.any(1).all():
            raise ValueError('invalid binary action')
        x=np.ascontiguousarray(raw,dtype=np.uint8)
        old=self.observe()
        if (x.T@old['stages'][:,6:]>old['nodes'][:,1:]).any():
            raise ValueError('insufficient memory or storage')
        buf,y=array_buffer(self._step_shape)
        # A common gate among forks caps simultaneous native calls without
        # changing the four scoring arms or the independent carry branch.
        with self._gate:
            self._check(self.api.edge187_step(self.handle,x.ctypes.data_as(B),buf.ctypes.data_as(D),
                                              self.fp.ctypes.data_as(FP)))
        y['contract']=old['contract'].copy()
        supply=np.zeros((3,self.n))
        self._check(self.api.edge187_supply(self.handle,supply.ctypes.data_as(D)))
        y['supply'],y['throttled_s'],y['rate_changes']=supply
        np.testing.assert_allclose(supply[0],old['nodes'][:,0]*PERIOD,rtol=0.,atol=2.e-8*PERIOD)
        require(np.isfinite(supply).all() and supply.min()>=0. and supply[1].max()<=PERIOD,'supply')
        require(np.isfinite(buf).all() and buf.min()>=-1.e-5,'physical telemetry')
        v=y.pop('metrics')
        before=self.m
        t=before['t']+1
        self.m=m=metrics(t,self.periods,v)
        y.update(m,boundary_pending=int(v[8]),tail=float(v[9]),cost=float(y['dwell'].sum()))
        y.pop('periods')
        self.history=np.concatenate((self.history[8:],y['windows']/900.))
        self.valid=np.r_[self.valid[8:],np.ones(8,dtype=bool)]
        self.previous=x.astype(np.float64)
        self._state=None
        require(m['arrived']-before['arrived']==y['windows'].sum(),'arrival history')
        require(m['arrived']==m['pending']+m['completed']==self.fp[1],'population')
        require(m['completed']==self.fp[3] and m['done']==(t==self.periods),'completion')
        require(m['time']>=PERIOD*t if m['done'] else m['time']==PERIOD*t,'duration')
        require((not m['pending'] and not m['age']) if m['done'] else
                (y['boundary_pending']==m['pending'] and not y['tail']),'natural settlement')
        np.testing.assert_allclose([m['delay']+m['age'],y['cost'],y['cost']],
                   [m['area'],m['area']-before['area'],y['boundary_dwell'].sum()+y['tail']],
                   rtol=3.e-8,atol=max(.0001,64.*np.spacing(m['area'])))
        assigned=y['od'].sum(1)
        require(not assigned[x==0].any(),'assignment')
        inv=old['carry'][:,:self.n,0]+old['carry'][:,:self.n,2]+assigned-y['completed_stage']
        require(inv.min()>=0 and inv.sum()<=y['boundary_pending'],'stage inventory')
        if not m['done']:
            q=self.observe()['carry'][:,:self.n]
            require(np.array_equal(inv,q[:,:,0]+q[:,:,2]),'inventory at handoff')
        z=y['boundary_dwell']
        c,d=22*self.n,22*(self.n+self.e)
        residence=np.c_[z[:c].reshape(22,self.n),z[c:d].reshape(22,self.e)]
        require((y['queue']<=residence+1.e-4).all(),'sharing penalty exceeds residence')
        np.testing.assert_allclose(y['queue']+y['served'],residence,rtol=3.e-8,atol=1.e-4)
        # Preserve the two-channel actor interface. Positive excess can
        # occur even if a job continuously receives a nonzero allocation.
        y['interference']=np.stack((y['queue'],residence),axis=2).transpose(1,0,2)
        y['feedback']=np.r_[assigned.ravel(),z[c:d],y['served'].sum(0),y['queue'].sum(0),z[d:]]
        y['columns']=np.argsort(-residence,axis=0)[:2,:].T
        y['bins']=np.zeros((8,self.n+self.e))
        np.add.at(y['bins'],old['stages'][:,0].astype(int),residence)
        require(y['served'].sum(0).max()<=PERIOD+1.e-4,'physical resource seconds')
        return y

    def latencies(self):
        hist=np.zeros(_BINS,np.uint64)
        self._check(self.api.edge187_histogram(self.handle,hist.ctypes.data_as(FP)))
        require(int(hist.sum())==self.m['completed'],'latency census')
        result={str(k):int(hist[k]) for k in np.flatnonzero(hist)}
        return dict(histogram=result,**quantiles(result))
