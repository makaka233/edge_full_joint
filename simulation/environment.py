"""Local ctypes interface: same continuous C++ event engine across all 7200s GS.

Provides the historical 16-feature adapter and the S24 Dueling adapter used by
the trainer. Platform-specific library loading does not imply full physical or
training acceptance. The original checkpoint identity checks remain in force.
"""
from __future__ import annotations
import ctypes as C
from pathlib import Path
import numpy as np
from .native.paths import library_path
from .native.configuration import validate_runtime

NATIVE_LIBRARY_PATH=library_path()
if not NATIVE_LIBRARY_PATH.is_file():
    raise FileNotFoundError(f'Native engine missing: {NATIVE_LIBRARY_PATH}. '
                            'Build with python -m main prepare from the project root.')
# The loaded artifact must match its successful build receipt and current C++
# sources. No environment variable can bypass this ordinary runtime check.
RUNTIME_IDENTITY = validate_runtime(NATIVE_LIBRARY_PATH.parent)
LIB=C.CDLL(str(NATIVE_LIBRARY_PATH))
class Arrival(C.Structure):
    _fields_=[('t',C.c_double),('id',C.c_int32),('user',C.c_int64),('access',C.c_int32),('service',C.c_int32)]
ARRIVAL_DTYPE=np.dtype(Arrival)
METRICS_DTYPE=np.dtype([
    ('id','<i4'),('service','u1'),('timeout','?'),('colocated','u1'),('boundaries','u1'),
    ('arrival','<f8'),('e2e','<f8'),('radio','<f8'),('first','<f8'),('inter','<f8'),('cpu','<f8')])
assert METRICS_DTYPE.itemsize==56
class MacroStats(C.Structure):
    _fields_=[('arrived',C.c_int),('completed',C.c_int),('timed_out',C.c_int),('pending',C.c_int),('mean_penalized_s',C.c_double)]
SCB=C.CFUNCTYPE(C.c_int,C.c_int,C.c_double,C.c_int,C.POINTER(C.c_float),C.POINTER(C.c_uint8))
TCB=C.CFUNCTYPE(None,C.c_int,C.c_double,C.c_int)
LIB.fast_create.argtypes=[C.c_int];LIB.fast_create.restype=C.c_void_p
_DOUBLE_PTR=C.POINTER(C.c_double)
LIB.fast_set_city.argtypes=[C.c_void_p]+[_DOUBLE_PTR]*4;LIB.fast_set_city.restype=C.c_int
LIB.fast_set_city_links.argtypes=[C.c_void_p,_DOUBLE_PTR];LIB.fast_set_city_links.restype=C.c_int
LIB.fast_effective_paths.argtypes=[C.c_void_p,_DOUBLE_PTR,_DOUBLE_PTR];LIB.fast_effective_paths.restype=None
LIB.fast_physical_tables.argtypes=[C.c_void_p]+[_DOUBLE_PTR]*4;LIB.fast_physical_tables.restype=None
LIB.fast_set_whole_chain.argtypes=[C.c_void_p,C.c_int];LIB.fast_set_whole_chain.restype=C.c_int
LIB.fast_enable_metrics.argtypes=[C.c_void_p];LIB.fast_enable_metrics.restype=C.c_int
LIB.fast_metrics_count.argtypes=[C.c_void_p];LIB.fast_metrics_count.restype=C.c_uint64
LIB.fast_drain_metrics.argtypes=[C.c_void_p,C.c_void_p,C.c_uint64];LIB.fast_drain_metrics.restype=C.c_int
LIB.fast_resource_totals.argtypes=[C.c_void_p,_DOUBLE_PTR];LIB.fast_resource_totals.restype=None
LIB.fast_wired_times.argtypes=[C.c_void_p,C.c_int,_DOUBLE_PTR];LIB.fast_wired_times.restype=None
LIB.fast_use_bounded.argtypes=[C.c_void_p];LIB.fast_use_bounded.restype=C.c_int
LIB.fast_heap_size.argtypes=[C.c_void_p];LIB.fast_heap_size.restype=C.c_uint64
LIB.fast_bounded_capacity.argtypes=[C.c_void_p];LIB.fast_bounded_capacity.restype=C.c_uint64
LIB.fast_stored_arrivals.argtypes=[C.c_void_p];LIB.fast_stored_arrivals.restype=C.c_uint64
LIB.fast_now.argtypes=[C.c_void_p];LIB.fast_now.restype=C.c_double
LIB.fast_destroy.argtypes=[C.c_void_p]
LIB.fast_enable_event_trace.argtypes=[C.c_void_p,C.c_char_p,C.c_char_p,C.c_uint64];LIB.fast_enable_event_trace.restype=C.c_int
LIB.fast_flush_event_trace.argtypes=[C.c_void_p];LIB.fast_flush_event_trace.restype=C.c_int
LIB.fast_save_state.argtypes=[C.c_void_p,C.c_char_p];LIB.fast_save_state.restype=C.c_int
LIB.fast_restore_state.argtypes=[C.c_void_p,C.c_char_p];LIB.fast_restore_state.restype=C.c_int
LIB.fast_set_layout.argtypes=[C.c_void_p,C.POINTER(C.c_uint8)];LIB.fast_set_layout.restype=C.c_int
LIB.fast_set_callbacks.argtypes=[C.c_void_p,SCB,TCB]
LIB.fast_add_arrivals.argtypes=[C.c_void_p,C.POINTER(Arrival),C.c_int];LIB.fast_add_arrivals.restype=C.c_int
LIB.fast_advance.argtypes=[C.c_void_p,C.c_double];LIB.fast_advance.restype=C.c_int
LIB.fast_score.argtypes=[C.c_void_p,C.c_int,C.POINTER(MacroStats)];LIB.fast_score.restype=C.c_int
LIB.fast_score_detail.argtypes=[C.c_void_p,C.c_int,C.POINTER(C.c_double)];LIB.fast_score_detail.restype=C.c_int
LIB.fast_active.argtypes=[C.c_void_p];LIB.fast_active.restype=C.c_int
LIB.fast_verify.argtypes=[C.c_void_p,C.POINTER(C.c_double),C.POINTER(C.c_double)];LIB.fast_verify.restype=C.c_int
LIB.fast_aggregate.argtypes=[C.c_void_p,C.POINTER(C.c_double)]
LIB.fast_snapshot_state.argtypes=[C.c_void_p,C.POINTER(C.c_double),C.POINTER(C.c_double),C.POINTER(C.c_double)];LIB.fast_snapshot_state.restype=C.c_int
LIB.fast_paths.argtypes=[C.POINTER(C.c_double),C.POINTER(C.c_double)]
LIB.fast_decisions.argtypes=[C.c_void_p];LIB.fast_decisions.restype=C.c_uint64
LIB.fast_engine_statistics.argtypes=[C.c_void_p,C.POINTER(C.c_uint64)]
LIB.fast_set_native_s.argtypes=[C.c_void_p,C.POINTER(C.c_float),C.c_float,C.c_uint];LIB.fast_set_native_s.restype=C.c_int
LIB.fast_set_native_s24.argtypes=[C.c_void_p,C.POINTER(C.c_float),C.c_int,C.c_float,C.c_uint];LIB.fast_set_native_s24.restype=C.c_int
LIB.fast_set_s_resource_prior.argtypes=[C.c_void_p,C.c_int]
LIB.fast_native_choose24.argtypes=[C.c_void_p,C.POINTER(C.c_float),C.POINTER(C.c_uint8)];LIB.fast_native_choose24.restype=C.c_int
LIB.fast_set_work_rates.argtypes=[C.c_void_p,C.POINTER(C.c_double)];LIB.fast_set_work_rates.restype=C.c_int
LIB.fast_use_callback24.argtypes=[C.c_void_p,C.c_int]
LIB.fast_s_collection.argtypes=[C.c_void_p,C.c_int]
LIB.fast_native_choose.argtypes=[C.c_void_p,C.POINTER(C.c_float),C.POINTER(C.c_uint8)];LIB.fast_native_choose.restype=C.c_int
LIB.fast_sample_size.restype=C.c_int
LIB.fast_drain_samples.argtypes=[C.c_void_p,C.c_void_p,C.c_int];LIB.fast_drain_samples.restype=C.c_int
LIB.fast_set_training_clock.argtypes=[C.c_void_p,C.c_int,C.c_int]
for func in ('fast_total_stage_observed','fast_total_stage_terminal','fast_total_stage_timeout'):
 f=getattr(LIB,func);f.argtypes=[C.c_void_p];f.restype=C.c_uint64
LIB.fast_pending_stages.argtypes=[C.c_void_p];LIB.fast_pending_stages.restype=C.c_uint64
SAMPLE_DTYPE=np.dtype([('obs','<f4',(768,)),('next_obs','<f4',(768,)),
 ('mask','u1',(32,)),('next_mask','u1',(32,)),('action','<i4'),
 ('reward','<f4'),('terminal','<i4'),('stage','<i4'),('owner','<i4'),('policy_version','<i4'),('dispatch_period','<i4'),('timed_out','<i4')])
assert SAMPLE_DTYPE.itemsize==LIB.fast_sample_size(),(SAMPLE_DTYPE.itemsize,LIB.fast_sample_size())

class Runner:
    def __init__(self,kind='A',choose=None,done=None,bounded=True):
        from .native.inputs import CITY, ENVIRONMENT, SERVICES
        self._city = CITY is not None
        self._layout_ready = not self._city  # A/B presets are baseline-only
        self.handle=LIB.fast_create(int(kind=='B'))
        assert self.handle
        try:
            if CITY is not None:
                self._set_city(ENVIRONMENT,SERVICES)
            if bounded and LIB.fast_use_bounded(self.handle):raise RuntimeError('Bounded-state native executor unavailable')
        except Exception:
            self.close()
            raise
        self._choose=SCB(choose) if choose else None
        self._done=TCB(done) if done else None
        if self._done:LIB.fast_set_callbacks(self.handle,self._choose if self._choose else SCB(),self._done)
        self.time=0.;self.allocated_arrivals=0

    def _set_city(self,environment,services):
        from .native.inputs import CITY_PROFILE, REGIONAL_PROFILES
        inputs=services['input']
        outputs=np.full(28,np.nan)
        for s,chain in enumerate(services['services']):
            for k,nxt in zip(chain,chain[1:]):
                outputs[k]=inputs[nxt]
            outputs[chain[-1]]=services['terminal_output_bytes'][s]*8e-6
        tables=tuple(np.ascontiguousarray(a,dtype=np.float64)
                     for a in (environment['cpu'],services['work'],inputs,outputs))
        if any(a.shape!=(n,) for a,n in zip(tables,(32,28,28,28))):
            raise ValueError('Invalid city table dimensions')
        if LIB.fast_set_city(self.handle,*(a.ctypes.data_as(_DOUBLE_PTR) for a in tables)):
            raise ValueError('Native city scenario rejected')
        if CITY_PROFILE in REGIONAL_PROFILES:
            from .city_budget import path_time
            expected = path_time(environment)
            rates = np.ascontiguousarray(environment['directed_bandwidth_mbps'], dtype=np.float64)
            if LIB.fast_set_city_links(self.handle, rates.ctypes.data_as(_DOUBLE_PTR)):
                raise ValueError('Native city link rates rejected')
            paths, caps = self.effective_paths()
            np.testing.assert_array_equal(caps, rates)
            np.testing.assert_allclose(paths, expected, rtol=1e-13, atol=0.)

    def effective_paths(self):
        """Read this engine's dispatch path times and actual wired resource caps."""
        paths=np.empty((32,32),np.float64);caps=np.empty((104,),np.float64)
        LIB.fast_effective_paths(self.handle,paths.ctypes.data_as(_DOUBLE_PTR),caps.ctypes.data_as(_DOUBLE_PTR))
        return paths,caps

    def physical_tables(self):
        """Return copies of the effective CPU, WORK, INPUT and OUTPUT tables."""
        tables=tuple(np.empty(n,np.float64) for n in (32,28,28,28))
        LIB.fast_physical_tables(self.handle,*(a.ctypes.data_as(_DOUBLE_PTR) for a in tables))
        return tables

    def set_whole_chain(self,enabled=True):
        """Require co-deployed stages and pin each request to its first dispatch."""
        if LIB.fast_set_whole_chain(self.handle,int(bool(enabled))):
            raise ValueError('Whole-chain mode requires identical hosts within each chain')

    def enable_metrics(self):
        """Enable before the first arrival. Drain terminal rows before saving."""
        if LIB.fast_enable_metrics(self.handle):
            raise RuntimeError('Enable metrics before the first arrival')

    def drain_metrics(self):
        """Return terminal rows in event order, including actual elapsed timeout segments."""
        rows=np.empty(LIB.fast_metrics_count(self.handle),dtype=METRICS_DTYPE)
        if LIB.fast_drain_metrics(self.handle,rows.ctypes.data,rows.nbytes):
            raise RuntimeError('Native metrics buffer mismatch')
        return rows

    def resource_totals(self):
        """After verify(), cumulative served work for 32 CPUs, 104 links and 32 APs."""
        totals=np.empty(168,np.float64)
        LIB.fast_resource_totals(self.handle,totals.ctypes.data_as(_DOUBLE_PTR))
        return totals

    def _wired_times(self, shared):
        seconds=np.empty(104,np.float64)
        LIB.fast_wired_times(self.handle,int(shared),seconds.ctypes.data_as(_DOUBLE_PTR))
        return seconds

    def wired_busy_s(self):
        """Per-link seconds with at least one active flow since creation or restore."""
        return self._wired_times(False)

    def wired_sharing_s(self):
        """Per-link seconds with at least two active flows since creation or restore."""
        return self._wired_times(True)

    def enable_event_trace(self,path,manifest,*,limit=50000):
        """Diagnostic original-P9 parity export (never active in production training)."""
        path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
        manifest=Path(manifest)
        if not manifest.is_file() or limit<1:raise ValueError('Invalid trace manifest or record limit')
        if LIB.fast_enable_event_trace(self.handle,str(path).encode(),str(manifest).encode(),int(limit)):
            raise RuntimeError('Native diagnostic event-trace installation failed')
        return path
    def flush_event_trace(self):
        if LIB.fast_flush_event_trace(self.handle):raise RuntimeError('Cannot flush native event trace')

    def save_physical(self,path):
        if LIB.fast_metrics_count(self.handle):
            raise RuntimeError('Drain terminal metrics before saving physical state')
        path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
        if LIB.fast_save_state(self.handle,str(path).encode()):
            raise RuntimeError('Failed to save exact event state')
        return path
    def restore_physical(self,path):
        if LIB.fast_restore_state(self.handle,str(path).encode()):
            raise RuntimeError('Invalid exact event state checkpoint')
        self.time=float(LIB.fast_now(self.handle))
        self._layout_ready=True

    def set_layout(self,mask):
        if self._city:
            from .reward import legal
            raw=np.asarray(mask)
            if not np.isin(raw, (0,1)).all() or not legal(raw):
                raise ValueError('City deployment violates binary, coverage or storage constraints')
        data=np.ascontiguousarray(mask,dtype=np.uint8)
        if data.shape!=(28,32) or not data.any(1).all():raise ValueError('illegal shape/coverage')
        r=LIB.fast_set_layout(self.handle,data.ctypes.data_as(C.POINTER(C.c_uint8)))
        if r:raise RuntimeError('native matrix rejected')
        self._layout_ready=True
    def arrivals(self,rows):
        if not rows:return
        table=(Arrival*len(rows))()
        for i,r in enumerate(rows):
            table[i]=Arrival(float(r['arrival']),int(r['id']),int(r['user']),int(r['access']),int(r['service']))
        rc=LIB.fast_add_arrivals(self.handle,table,len(rows))
        if rc:raise RuntimeError('native arrivals rejected')
        self.allocated_arrivals+=len(rows)
    def arrivals_array(self,table):
        """Submit a contiguous ARRIVAL_DTYPE array without building Python rows."""
        if (not isinstance(table,np.ndarray) or table.ndim!=1 or table.dtype!=ARRIVAL_DTYPE
                or not table.flags.c_contiguous or not table.flags.aligned):
            raise ValueError('Expected a contiguous, aligned 1-D ARRIVAL_DTYPE array')
        if not len(table):return
        if len(table)>np.iinfo(np.int32).max or not np.isfinite(table['t']).all():
            raise ValueError('Invalid arrival count or time')
        if LIB.fast_add_arrivals(self.handle,table.ctypes.data_as(C.POINTER(Arrival)),len(table)):
            raise RuntimeError('native arrivals rejected')
        self.allocated_arrivals+=len(table)
    def advance(self,until):
        if not self._layout_ready:
            raise RuntimeError('Install a legal city layout before advancing')
        if LIB.fast_advance(self.handle,float(until))!=0:raise RuntimeError('Native physical advance failed')
        self.time=float(until)
    def macro(self,p):
        obj=MacroStats()
        if LIB.fast_score(self.handle,int(p),C.byref(obj))!=0:return None
        return dict(arrived=obj.arrived,completed=obj.completed,timed_out=obj.timed_out,
                    pending=obj.pending,mean_penalized_s=obj.mean_penalized_s)
    def macro_detail(self,p):
        x=(C.c_double*3)()
        if LIB.fast_score_detail(self.handle,int(p),x):return None
        return tuple(map(float,x))
    def active(self):return LIB.fast_active(self.handle)
    def counters(self):
        a=(C.c_double*6)();LIB.fast_aggregate(self.handle,a)
        return np.fromiter(a,dtype=float)
    def verify(self):
        a,b=C.c_double(),C.c_double();code=LIB.fast_verify(self.handle,C.byref(a),C.byref(b))
        return {'conservation_error':a.value,'capacity_error':b.value,'code':code}
    def decisions(self):return int(LIB.fast_decisions(self.handle))
    def statistics(self):
        data=(C.c_uint64*6)();LIB.fast_engine_statistics(self.handle,data)
        return dict(zip(('events','stale','decisions','completed','timeouts','heap_size'),map(int,data)))
    def memory_receipt(self):return dict(ring_capacity=int(LIB.fast_bounded_capacity(self.handle)),
                    queued_arrival_records=int(LIB.fast_stored_arrivals(self.handle)),
                    event_heap_size=int(LIB.fast_heap_size(self.handle)))
    def set_native_s(self,cache,epsilon=.0,seed=0):
        weights=np.concatenate([np.asarray(cache[x],np.float32).reshape(-1) for x in
          ('fc.0.weight','fc.0.bias','advantage.weight','advantage.bias')]).astype(np.float32)
        if len(weights)!=577:raise ValueError('Native S requires 16-input,32-hidden 1-layer dueling actor')
        res=LIB.fast_set_native_s(self.handle,weights.ctypes.data_as(C.POINTER(C.c_float)),
              C.c_float(epsilon),C.c_uint(seed))
        if res:raise RuntimeError('Native S weights rejected')
    def set_stage_work_rates(self,stage_work_per_sec):
        data=np.ascontiguousarray(stage_work_per_sec,dtype=np.float64)
        if data.shape!=(28,) or not np.isfinite(data).all() or (data<0).any():
            raise ValueError('expected 28 finite nonnegative stage-work rates')
        if LIB.fast_set_work_rates(self.handle,data.ctypes.data_as(C.POINTER(C.c_double))):
            raise RuntimeError('native stage pressures rejected')

    def set_native_s24(self,network,epsilon=0.,seed=0,*,resource_q_prior=False):
        # Exact P7 network backbone: encoder 24->64->64;
        # Dueling advantage 128->64->1. Value head/centering are action invariant.
        keys=('encoder.0.weight','encoder.0.bias','encoder.2.weight','encoder.2.bias',
              'advantage.0.weight','advantage.0.bias','advantage.2.weight','advantage.2.bias')
        sd=network.state_dict()
        weights=np.concatenate([sd[k].detach().cpu().numpy().astype(np.float32).reshape(-1) for k in keys])
        if weights.size!=14081:raise ValueError(f'P7 24-feature architecture mismatch: {weights.size}')
        if LIB.fast_set_native_s24(self.handle,weights.ctypes.data_as(C.POINTER(C.c_float)),weights.size,
                                   C.c_float(epsilon),C.c_uint(seed)):
            raise RuntimeError('C++ 24-feature policy upload failed')
        LIB.fast_set_s_resource_prior(self.handle,int(bool(resource_q_prior)))

    def native_choose24(self,obs,mask):
        x=np.ascontiguousarray(obs,dtype=np.float32)
        m=np.ascontiguousarray(mask,dtype=np.uint8)
        assert x.shape==(32,24) and m.shape==(32,)
        return int(LIB.fast_native_choose24(self.handle,
            x.ctypes.data_as(C.POINTER(C.c_float)),m.ctypes.data_as(C.POINTER(C.c_uint8))))

    def physical_snapshot(self):
        cpu=np.zeros((28,32),np.float64)
        flight=np.zeros((28,32),np.float64)
        links=np.zeros((104,),np.float64)
        if LIB.fast_snapshot_state(self.handle,
            cpu.ctypes.data_as(C.POINTER(C.c_double)),
            flight.ctypes.data_as(C.POINTER(C.c_double)),
            links.ctypes.data_as(C.POINTER(C.c_double))):
            raise RuntimeError('Physical state introspection failed')
        return cpu,flight,links
    @staticmethod
    def physical_routes():
        from .native.inputs import CITY_PROFILE, ENVIRONMENT, REGIONAL_PROFILES
        if CITY_PROFILE in REGIONAL_PROFILES:
            from .city_budget import path_time
            return path_time(ENVIRONMENT),np.array(ENVIRONMENT['directed_bandwidth_mbps'],float)
        paths=np.empty((32,32),np.float64);caps=np.empty((104,),np.float64)
        LIB.fast_paths(paths.ctypes.data_as(C.POINTER(C.c_double)),
                       caps.ctypes.data_as(C.POINTER(C.c_double)))
        return paths,caps
    def set_training_clock(self,version,period):
        LIB.fast_set_training_clock(self.handle,int(version),int(period))
    def stage_counters(self):
        return dict(observed=int(LIB.fast_total_stage_observed(self.handle)),
          terminal=int(LIB.fast_total_stage_terminal(self.handle)),
          timed_out=int(LIB.fast_total_stage_timeout(self.handle)))
    def drain_stage_records(self):
        """Raw native records. P3 logs 16 features per host in the first 512 floats."""
        memory=np.empty((4096,),dtype=SAMPLE_DTYPE)
        n=LIB.fast_drain_samples(self.handle,C.c_void_p(memory.ctypes.data),memory.nbytes)
        if n<0:raise RuntimeError('P7 C++ stage reservoir overflow')
        return memory[:n]

    def drain_samples24(self):
        memory=self.drain_stage_records()
        n=len(memory)
        result=[]
        for s in memory[:n]:
            result.append(dict(obs=s['obs'].reshape(32,24).copy(),
                next_obs=s['next_obs'].reshape(32,24).copy(),
                mask=s['mask'].astype(bool).copy(),next_mask=s['next_mask'].astype(bool).copy(),
                action=int(s['action']), reward=float(s['reward']),
                terminal=bool(s['terminal']),stage=int(s['stage']),owner=int(s['owner']),
                policy_version=int(s['policy_version']),dispatch_period=int(s['dispatch_period']),
                timed_out=bool(s['timed_out'])))
        return result, dict(selected=n,pending_stages=int(LIB.fast_pending_stages(self.handle)))

    def set_stage_collection(self,enabled):
        LIB.fast_s_collection(self.handle,int(enabled))
    def native_choose(self,obs,mask):
        x=np.ascontiguousarray(obs,dtype=np.float32)
        m=np.ascontiguousarray(mask,dtype=np.uint8)
        assert x.shape==(32,16) and m.shape==(32,)
        return int(LIB.fast_native_choose(self.handle,
          x.ctypes.data_as(C.POINTER(C.c_float)),m.ctypes.data_as(C.POINTER(C.c_uint8))))
    def drain_native_samples(self,agent):
        memory=np.empty((4096,),dtype=SAMPLE_DTYPE)
        n=LIB.fast_drain_samples(self.handle,C.c_void_p(memory.ctypes.data),memory.nbytes)
        if n<0:raise RuntimeError('Native stage reservoir overflow')
        for sample in memory[:n]:
            agent.record(sample['obs'][:512].reshape(32,16),sample['mask'].astype(bool),
                int(sample['action']),float(sample['reward']),
                sample['next_obs'][:512].reshape(32,16),sample['next_mask'].astype(bool),
                bool(sample['terminal']))
        return dict(observed_native_sample_count=n,pending_native_stages=int(LIB.fast_pending_stages(self.handle)))
    def close(self):
        if self.handle:LIB.fast_destroy(self.handle);self.handle=None
