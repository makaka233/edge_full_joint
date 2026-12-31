"""Causal external D/T comparison with a shared continuous-time S and allocator."""
from __future__ import annotations
import argparse
import ctypes as c
import json
import os
import hashlib
import subprocess
from pathlib import Path
from time import perf_counter, sleep
import numpy as np
from simulation.control199 import choose,verify,POLICIES
from simulation.world199 import make

ROOT=Path('runs/results/REBUILD199')
KEYS='ram ssd cpu bw prop demand r s p work data inputs offset routes'.split()
STATS='arrivals done time upload cpu wire wait solo_cpu work wire_mib logical_mib solo_wire remote_mib remote_count stages longest ge1 ge10 ge128 ingress middle result uplink_mib floor'.split()
META='area open peak boundary time pending hash_hi hash_lo net_solves max_gap gap_exceeds installs gib deployments initial_s requested ready loading last_request_s common_solves general_solves cpu_round_sum cpu_round_max wire_round_sum wire_round_max'.split()
def pointers(x):
    return (c.c_void_p * len(x))(*(a.ctypes.data for a in x))

def library(path, variable=False):
    h=c.CDLL(str(path.resolve()))
    h.create199.restype=c.c_void_p
    h.create199.argtypes=[c.c_void_p,c.c_int,c.c_int,c.c_int,c.c_uint64]
    if variable:
        if path.name!='physical201.dll':
            raise ValueError('variable catalogue requires the dynamic ABI')
        h.create199.argtypes += [c.c_int,c.c_int]
    h.step199.argtypes=[c.c_void_p,c.c_void_p,c.c_double,c.c_int,c.c_void_p]
    h.step199.restype=c.c_char_p
    h.drop199.argtypes=[c.c_void_p]
    h.drop199.restype=None
    return h

class Engine:
    def __init__(self,w,seed,path=ROOT/'physical199.dll'):
        self.w=w
        variable=path.name=='physical201.dll'
        self.dll=library(path,variable)
        n,m=len(w['ram']),w['bw'].shape[1]
        b,i=len(w['offset'])-1,len(w['r'])
        if (not variable and (b,i)!=(8,22)) or not (1<=b<=16 and b<=i<=3*b):
            raise ValueError('catalogue incompatible with engine')
        if (w['offset'][0] or w['offset'][-1]!=i or
                not np.isin(np.diff(w['offset']),[1,2,3]).all() or
                w['demand'].shape!=(len(w['cpu'])//3,n,b) or
                w['work'].shape!=(i,n) or len(w['inputs'])!=b or
                any(w[k].shape!=(i,) for k in ['s','p','data'])):
            raise ValueError('mismatched shapes in physical catalogue')
        arrays=[w[k] for k in KEYS]
        for index,a in enumerate(arrays):
            assert a.flags.c_contiguous and a.dtype==(np.int32 if index>=12 else np.float64)
        self.handle=self.dll.create199(pointers(arrays),n,m,len(w['cpu']),seed,*((b,i) if variable else ()))
        if not self.handle:
            raise ValueError('invalid engine configuration')
        self.rec=dict(meta=np.zeros(32),stats=np.zeros((b,24)),hist=np.zeros(4096),
                      backlog=np.zeros(n),seen=np.zeros((n,b)),offered=np.zeros(n),
                      served=np.zeros(n),traffic=np.zeros(m),sent=np.zeros(m),
                      visits=np.zeros((i,n)),target=np.zeros((i,n),np.int32))
        self.out=pointers(list(self.rec.values()))

    def close(self):
        if self.handle:
            self.dll.drop199(self.handle)
            self.handle=None

    def run(self,x,until,warm=False,drain=False):
        if x is not None:
            verify(self.w,x)
            x=np.ascontiguousarray(x,np.int32)
        error=self.dll.step199(self.handle,None if x is None else x.ctypes.data,
                               until,int(warm)+2*int(drain),self.out)
        if error:raise RuntimeError(error.decode())
        if x is not None and not np.array_equal(self.rec['target'],x):
            raise RuntimeError('requested and executed matrix differ')
        return self.rec

def observation(w,t=0,engine=None,history=None):
    obs={k:w[k] for k in KEYS if k not in ('demand','cpu','bw')}
    for k in ('cpu','bw'):obs[k]=w[k][int(t//300)]
    obs['backlog']=np.zeros_like(w['ram']) if engine is None else engine.rec['backlog'].copy()
    obs['demand']=w['demand'][0] if history is None else history
    return obs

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
    balance('account',st[:,2],st[:,3:7].sum(1))
    balance('wire_parts',st[:,5],st[:,19:22].sum(1))
    balance('integral',np.array(a[2]),meta['area'])
    balance('core_s',rec['offered'],rec['served'])
    balance('link_mib',rec['traffic'],rec['sent'])
    balance('histogram',a[1],rec['hist'].sum())
    if meta['pending'] or meta['open'] or meta['ready']!=meta['requested'] or meta['loading']:
        raise ValueError('not empty')
    if not np.isfinite(a).all():raise ValueError('nonfinite')
    meta.update(drain_s=max(0.,meta['last_request_s']-seconds),total_drain_s=meta['time']-seconds,
                numeric_pass=meta['gap_exceeds']==0 and meta['max_gap']<=1e-7)
    return dict(meta=meta,all_requests=int(a[0]),delay_ms=a[2]*1000/a[0],
                stable=meta['drain_s']<=900 and meta['boundary']<=10000,
                longest_s=float(st[:,15].max()),checks=checks,
                ms={k:float(a[STATS.index(k)]*1e3/a[0]) for k in
                    'upload cpu wire wait solo_cpu solo_wire ingress middle result floor'.split()},
                percentiles_s=[pct(rec['hist'],q) for q in (.95,.99,.999)],
                businesses=[dict(zip(STATS,s.tolist())) for s in st])

def revision():
    return subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()

def save(path,info):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(info,indent=1,allow_nan=False),encoding='utf8')
    # A Windows progress reader may briefly hold the current file without
    # FILE_SHARE_DELETE. Keep each snapshot atomic and retry only sharing errors.
    for n in range(10):
        try:
            tmp.replace(path)
            return
        except PermissionError:
            if n==9:raise
            sleep(min(.005 * 2**n, .5))

def simulate(seed,name,seconds,out,cold=False,dll='physical199.dll',sha=None,profile='base',
             generator=None,policy=None):
    start=perf_counter()
    sha=sha or revision()
    out.mkdir(exist_ok=True,parents=True)
    stem=out/f'{seed}_{name}'
    if stem.with_suffix('.json').exists():raise FileExistsError(stem)
    path=ROOT/dll
    factory=make
    if generator is not None and policy is not None:
        factory=generator
    elif profile=='delivery':
        from simulation.products199 import make as factory
    elif profile=='interfaces':
        from simulation.products199 import interfaces as factory
    elif profile!='base':
        raise ValueError(profile)
    w=factory(seed,int(np.ceil(seconds/86400)))
    challenge=policy is None and name in ('balance','plus')
    if challenge:
        from simulation.capacity199 import balanced
        if profile not in ('delivery','interfaces') or seconds!=86400 or cold or dll not in ('exit199.dll','route199.dll'):
            raise ValueError('unregistered challenge setting')
    h=Engine(w,seed*29+17,path)
    info=dict(seed=seed,arm=name,profile=profile,cold=cold,sha=sha,seconds=seconds,
              dll=hashlib.sha256(path.read_bytes()).hexdigest(),n=len(w['ram']))
    if 'names' in w:
        info.update(names=w['names'].tolist(),offset=w['offset'].tolist(),
                    catalogue_sha=hashlib.sha256(b''.join(w[k].tobytes() for k in
                              ('names','offset','r','s','work','p','data','inputs'))).hexdigest())
    xs=[];series={k:[] for k in h.rec if k!='hist'}
    last=np.zeros_like(w['demand'][0])
    x=None;elapsed_d=0; elapsed_events=0
    try:
        for t in range(0,seconds,14400):
            t1=min(seconds,t+14400)
            hist=(h.rec['seen']-last)/14400 if t else None
            last[:]=h.rec['seen']
            before=perf_counter()
            obs=observation(w,t,h,hist)
            if policy is not None:
                if not h.rec['meta'][5]:
                    x=policy(name,obs,x)
            elif challenge:
                if x is None:x=balanced(obs,split=name=='plus')
            elif not h.rec['meta'][5]:
                x=choose(name,obs,x)
            xs.append(x.copy())
            elapsed_d+=perf_counter()-before
            before=perf_counter()
            for slot in range(t,t1,900):
                if (challenge or profile=='interfaces') and slot and perf_counter()-start>=1800:
                    info.update(stopped_at=slot,open=float(h.rec['meta'][1]),area_s=float(h.rec['meta'][0]))
                    np.savez_compressed(stem.with_suffix('.unfinished.npz'),x=xs,**h.rec)
                    raise TimeoutError('Supplementary diagnostic budget exceeded before drainage')
                until=min(slot+900,t1)
                h.run(x if slot==t else None,until,warm=not cold and not slot,drain=until==seconds)
                if until<t1 and (not t or until%3600==0):
                    save(stem.with_suffix('.progress'),dict(info,progress=until,wall_s=perf_counter()-start,
                        arrivals=int(h.rec['stats'][:,0].sum()),done=int(h.rec['stats'][:,1].sum()),open=h.rec['meta'][1],peak=h.rec['meta'][2],
                        area_ms=h.rec['meta'][0]*1000/max(1,h.rec['stats'][:,0].sum()),gap=h.rec['meta'][9]))
            elapsed_events+=perf_counter()-before
            for k in series:series[k].append(h.rec[k].copy())
            a=h.rec['stats'].sum(0)
            info.update(progress=t1,wall_s=perf_counter()-start,arrivals=int(a[0]),
                        done=int(a[1]),area_ms=h.rec['meta'][0]*1000/max(a[0],1),
                        peak=h.rec['meta'][2],open=h.rec['meta'][1],gap=h.rec['meta'][9],
                        elapsed_D_s=elapsed_d,elapsed_events_s=elapsed_events)
            save(stem.with_suffix('.progress'),info)
        np.savez_compressed(stem.with_suffix('.npz'),hist=h.rec['hist'],x=xs,**series)
        info.update(summary(h.rec,seconds,w))
        info['max_replicas']=int(np.asarray(xs).sum((1,2)).max())
        info['wall_s']=perf_counter()-start
        save(stem.with_suffix('.json'),info)
        print(seed,name,info['all_requests'],round(info['delay_ms'],3),info['stable'],
              'gap',info['gap'],'s',round(info['wall_s'],3),flush=True)
        return info
    except BaseException as exc:
        info.update(error=repr(exc),file=str(getattr(exc,"filename",None)),wall_s=perf_counter()-start)
        save(stem.with_suffix('.failure'),info)
        raise
    finally:
        h.close()

def worker(args):
    return simulate(*args)['delay_ms']

def main(argv=None):
    p=argparse.ArgumentParser()
    p.add_argument('--label',required=True)
    p.add_argument('--seconds',type=int,default=14*86400)
    p.add_argument('--seeds',nargs='+',type=int,required=True)
    p.add_argument('--arms',nargs='+',choices=POLICIES+('balance','plus'),default=POLICIES)
    p.add_argument('--jobs',type=int,default=1)
    p.add_argument('--cold',action='store_true')
    p.add_argument('--dll',default='physical199.dll')
    p.add_argument('--profile',choices=('base','delivery','interfaces'),default='base')
    a=p.parse_args(argv)
    assert Path(a.label).name==a.label and a.seconds>0
    rev=revision()
    todo=[(s,arm,a.seconds,ROOT/a.label,a.cold,a.dll,rev,a.profile) for s in a.seeds for arm in a.arms]
    if a.jobs==1:
        for job in todo:worker(job)
    else:
        from concurrent.futures import ProcessPoolExecutor,as_completed
        with ProcessPoolExecutor(max_workers=a.jobs) as group:
            fs={group.submit(worker,job):job for job in todo}
            failures=[]
            for fut in as_completed(fs):
                if fut.exception():
                    failures.append(fs[fut][:2])
                    print(fs[fut],repr(fut.exception()),flush=True)
            if failures:raise RuntimeError(failures)
