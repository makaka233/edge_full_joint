"""Causal external D/T comparison with a shared continuous-time S and allocator."""
from __future__ import annotations
import argparse
import ctypes as c
import json
import hashlib
import subprocess
from pathlib import Path
from time import perf_counter, sleep
import numpy as np
from simulation.control203 import verify
from simulation.world203 import make
from simulation.joint203 import choose

ROOT=Path('runs/results/REBUILD203')
KEYS='ram ssd cpu bw prop demand r s p work data inputs offset routes'.split()
STATS='arrivals done time upload cpu wire ingress_mib solo_cpu work wire_mib logical_mib solo_wire remote_mib remote_count stages longest ge1 ge10 ge128 ingress middle transfers uplink_mib floor'.split()
META='area open peak boundary time bound_slots hash_hi hash_lo net_solves max_gap gap_exceeds _11 _12 deployments _14 requested _16 _17 last_request_s common_solves general_solves cpu_round_sum cpu_round_max wire_round_sum wire_round_max'.split()
def pointers(x):
    return (c.c_void_p * len(x))(*(a.ctypes.data for a in x))

def library(path):
    h=c.CDLL(str(path.resolve()))
    h.create203.restype=c.c_void_p
    h.create203.argtypes=[c.c_void_p,c.c_int,c.c_int,c.c_int,c.c_uint64]
    h.create203.argtypes += [c.c_int,c.c_int]
    h.step203.argtypes=[c.c_void_p,c.c_void_p,c.c_double,c.c_int,c.c_void_p]
    h.step203.restype=c.c_char_p
    h.drop203.argtypes=[c.c_void_p]
    h.drop203.restype=None
    return h

class Engine:
    def __init__(self,w,seed,path=ROOT/'physical203bound.dll',*,whole=False):
        self.w=w
        self.dll=library(path)
        n,m=len(w['ram']),w['bw'].shape[1]
        b,i=len(w['offset'])-1,len(w['r'])
        if not (1<=b<=16 and b<=i<=3*b):
            raise ValueError('catalogue incompatible with engine')
        if (w['routes'].shape!=(n,n,m) or w['prop'].shape!=(n,n) or
                w['bw'].shape[0]!=len(w['cpu']) or w['cpu'].shape[1]!=n or
                w['ssd'].shape!=(n,) or w['offset'][0] or w['offset'][-1]!=i or
                not np.isin(np.diff(w['offset']),[1,2,3]).all() or
                w['demand'].shape!=(len(w['cpu'])//3,n,b) or
                w['work'].shape!=(i,n) or len(w['inputs'])!=b or
                any(w[k].shape!=(i,) for k in ['s','p','data'])):
            raise ValueError('mismatched shapes in physical catalogue')
        arrays=[w[k] for k in KEYS]
        for index,a in enumerate(arrays):
            assert a.flags.c_contiguous and a.dtype==(np.int32 if index>=12 else np.float64)
        self.handle=self.dll.create203(pointers(arrays),n,m,len(w['cpu']),seed,b,i)
        if not self.handle:
            raise ValueError('invalid engine configuration')
        if whole:
            self.dll.bindWhole203.argtypes=[c.c_void_p]
            self.dll.bindWhole203.restype=c.c_int
            if self.dll.bindWhole203(self.handle)!=1:
                self.close()
                raise RuntimeError('whole-service mode unavailable')
        self.rec=dict(meta=np.zeros(32),stats=np.zeros((b,24)),hist=np.zeros(4096),
                      backlog=np.zeros(n),seen=np.zeros((n,b)),offered=np.zeros(n),
                      served=np.zeros(n),traffic=np.zeros(m),sent=np.zeros(m),
                      visits=np.zeros((i,n)),target=np.zeros((i,n),np.int32),refs=np.zeros((i,n),np.int32))
        self.out=pointers(list(self.rec.values()))

    def close(self):
        if self.handle:
            self.dll.drop203(self.handle)
            self.handle=None

    def run(self,x,until,drain=False):
        if x is not None:
            verify(self.w,x)
            x=np.ascontiguousarray(x,np.int32)
        error=self.dll.step203(self.handle,None if x is None else x.ctypes.data,
                               until,2*int(drain),self.out)
        if error:raise RuntimeError(error.decode())
        if x is not None and not np.array_equal(self.rec['target'],x):
            raise RuntimeError('requested and executed matrix differ')
        return self.rec

def observation(w,t=0,engine=None,history=None):
    obs={k:w[k] for k in KEYS if k not in ('demand','cpu','bw')}
    for k in ('cpu','bw'):obs[k]=w[k][int(t//300)]
    obs['backlog']=np.zeros_like(w['ram']) if engine is None else engine.rec['backlog'].copy()
    obs['demand']=w['demand'][0] if history is None else history
    if engine is not None:obs["pinned"]=engine.rec["refs"].copy()>0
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
    balance('account',st[:,2],st[:,3:6].sum(1))
    balance('wire_parts',st[:,5],st[:,19:21].sum(1))
    balance('integral',np.array(a[2]),meta['area'])
    balance('core_s',rec['offered'],rec['served'])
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

def at_open(w, whole, seed, simple=False, certify=False):
    """Diagnostics only. Same budget and arrivals for both placement spaces.

    Use only current rates, not later frames or marks of the evaluation.
    Each candidate is evaluated in its own independent empty clone.
    """
    from simulation.control203 import balanced, choose as greedy
    from simulation.joint203 import independent, distribute, _whole
    obs=observation(w)
    starts=[distribute(obs,whole,aware) for aware in (True,False)]
    starts+=([balanced(obs),greedy('topo',obs)] if whole else
             [balanced(obs,True),greedy('joint',obs)])
    if simple:
        starts.extend([balanced(obs),greedy('topo',obs)])
    else:
        starts.extend([choose(obs,whole=whole,common=True),independent(obs,whole)])
    if any(x is None or (whole and not _whole(x,w['offset'])) for x in starts):
        raise ValueError('No comparable whole cover')
    if certify:
        return certify_open(w,seed,starts,whole=whole)
    scores=[]
    for layout in starts:
        # 12 s, well inside the current 300 s frame. No future input is read.
        h=Engine(w,seed*41+1000000007,whole=whole)
        try:
            rec=h.run(layout,12.,True)
            metrics=summary(rec,12.,w)
            scores.append(metrics['delay_ms'])
        finally:
            h.close()
    return starts[int(np.argmin(scores))],scores


def certify_open(w,seed,starts,*,whole=False):
    """Same six initial candidates and comparison, with exact early exclusion.

    For fixed marked arrivals, cumulative area can never decrease. The first
    complete probe gives both the denominator and an attainable upper bound.
    A strictly larger prefix integral cannot yield a better final cost.
    This is used only inside D's estimate, never for the physical score.
    """
    best=np.inf
    key=(np.inf,len(starts))
    selected=len(starts)
    scores=[None]*len(starts)
    for i in (4,2,5,0,3,1):
        h=Engine(w,seed*41+1000000007,whole=whole)
        try:
            for k in range(1,49):
                end=k*.25
                rec=h.run(starts[i] if k==1 else None,end,k==48)
                if k<48 and rec['meta'][0]>best+1.e-7*max(1.,best):
                    scores[i]=dict(area_lower_s=float(rec['meta'][0]),prefix_s=end)
                    break
            else:
                val=summary(rec,12.,w)
                scores[i]=dict(delay_ms=val['delay_ms'],area_s=val['meta']['area'])
                if (val['delay_ms'],i)<key:
                    key=(val['delay_ms'],i)
                    best,selected=val['meta']['area'],i
        finally:
            h.close()
    return starts[selected],dict(selected=selected,candidates=scores)


def compare_open(w, seed, arm):
    """Use the same current and stationary supply scenarios in all arms.

    The three methods are non-learning comparators. They see no future
    arrivals, demand frames or background samples from the scored simulation.
    """
    from simulation.whole203 import options
    from simulation.control203 import balanced, choose as greedy
    from simulation.joint203 import distribute, independent, _whole
    now=observation(w)
    expected=dict(now,cpu=.8*w['nominal_cpu'],bw=.8*w['nominal_bw'])
    if arm in ('pooled','separate'):
        from simulation.paths203 import paths
        starts=paths(expected,shared=arm=='pooled')
    elif arm=='whole_service':
        starts=options(expected,robust=True)
    elif arm=='easy':
        starts=[distribute(expected,False,net) for net in (True,False)]
        starts += [balanced(expected,True),greedy('joint',expected),
                   balanced(expected),greedy('topo',expected)]
    else:
        full=options(expected,robust=True)
        starts=[independent(expected,False),choose(expected,whole=False,common=True),
                distribute(expected,False,True),balanced(expected,True),
                choose(expected,prev=full[-1],common=True),full[-1]]
    if arm=='routed':
        from simulation.joint203 import RoutedLoad
        model=RoutedLoad(expected)
        starts=[model.improve(x) for x in starts]
    if len(starts)!=6:raise ValueError('unmatched budget')
    for x in starts:
        verify(w,x)
        if arm=='whole_service' and not _whole(x,w['offset']):
            raise ValueError('incomplete service')
    total=np.zeros(6)
    details=[]
    for obs in [now,expected]:
        probe=dict(w)
        for k in ('cpu','bw'):
            probe[k]=np.ascontiguousarray(obs[k][None,:])
        probe['demand']=np.ascontiguousarray(obs['demand'][None,:,:])
        # Constructor requires three 300 s supply frames per demand frame.
        for k in ('cpu','bw'):
            probe[k]=np.repeat(probe[k],3,axis=0)
        costs=[]
        for x in starts:
            e=Engine(probe,seed*41+1000000007,whole=arm=='whole_service')
            try:
                score=summary(e.run(x,12.,True),12.,probe)
                costs.append(score['delay_ms'])
            finally:
                e.close()
        total+=np.array(costs)/2
        details.append(costs)
    j=int(total.argmin())
    return starts[j],dict(selected=j,by_supply=details,candidates=total.tolist())


def simulate(task):
    seed,arm,hours,folder,sha,profile,certify=task
    seconds=hours*3600 if hours else 300
    start=perf_counter()
    w=make(seed,max(1,(hours+23)//24),profile)
    stem=folder/f'{seed}_{arm}'
    lib=ROOT/'physical203bound.dll'
    bound=arm in ('whole_service','whole','bundled','chains','capacity')
    h=Engine(w,seed*29+17,lib,whole=bound)
    info=dict(seed=seed,arm=arm,profile=profile,sha=sha,seconds=seconds,n=len(w['ram']),bound=bound,
              dll=hashlib.sha256(lib.read_bytes()).hexdigest(),names=w['names'].tolist(),
              catalogue_sha=hashlib.sha256(b''.join(w[k].tobytes() for k in KEYS)).hexdigest())
    try:
        history=None
        if 'supply_audit' in w:info['supply']=w['supply_audit']
        previous=np.zeros_like(w['demand'][0])
        rows={key:[] for key in h.rec if key!='hist'}
        x=None
        elapsed=0.
        for t in range(0,seconds,14400):
            obs=observation(w,t,h,history)
            before=perf_counter()
            if x is None and arm in ('swap_linked','swap_family') and profile in ('association','diverse'):
                from simulation.association203 import transport
                back=profile=='diverse'
                origin=folder.parent/'site' if back else ROOT/('p17' if arm=='swap_linked' else 'p18')
                with np.load(origin/f'{seed}_{arm[5:]}.npz') as source:
                    other=make(seed,1,'association') if back else w
                    x=transport(other,source['target'][0],back)
                verify(w,x)
                info['open_probe_ms']=dict(selected=-1,probes=0)
            elif x is None and arm in ('swap_linked','swap_family'):
                # Read only an independently selected legal matrix. Never
                # invoke a new D selection or reuse a trace or a queue.
                other=folder.parent/str(1-int(folder.name))
                with np.load(other/f'{seed}_{arm[5:]}.npz') as tape:
                    x=tape['target'][0].copy()
                verify(w,x)
                info['open_probe_ms']=dict(selected=-1,probes=0)
            elif x is None and arm in ('early23','late23'):
                from simulation.funnel203 import locked
                x,info['open_probe_ms']=locked(w,seed,folder,arm)
            elif x is None and arm in ('dual23','proxy23','light23'):
                from simulation.forecast203 import select
                x,info['open_probe_ms']=select(w,seed,arm)
            elif x is None and arm in ('slate48','slate192','linked192'):
                from simulation.search203 import search
                def record_progress(row):
                    save(stem.with_suffix('.planning'),dict(info,**row,wall_s=perf_counter()-start))
                x,info['open_probe_ms']=search(w,seed,record_progress,grouped=True,
                    slate=arm.startswith('slate'),rounds=48 if arm=='slate48' else 192,audit_prefix=True)
            elif x is None and arm in ('search','row','linked','parallel'):
                from simulation.search203 import search
                def progress(row):
                    save(stem.with_suffix('.planning'),dict(info,**row,wall_s=perf_counter()-start))
                x,info['open_probe_ms']=search(w,seed,progress,one_row=arm in ('row','parallel'),
                                              grouped=arm in ('linked','parallel'))
            elif x is None and arm in ('direct_port','direct_load','own_cost','joint_cost','confirm7'):
                from simulation.selector203 import select
                x,info['open_probe_ms']=select(w,seed,arm)
            elif x is None and arm in ('scalar','family'):
                from simulation.simple203 import simple
                def rule_progress(row):
                    save(stem.with_suffix('.planning'),dict(info,**row,wall_s=perf_counter()-start))
                x,info['open_probe_ms']=simple(w,seed,arm=='family',rule_progress)
            elif x is None and arm=='capacity':
                # Independent existence check. Same deterministic sixth whole-
                # service candidate in every system, with no future inputs.
                from simulation.whole203 import options
                expected=dict(obs,cpu=.8*w['nominal_cpu'],bw=.8*w['nominal_bw'])
                x=options(expected,robust=True)[-1]
                info['open_probe_ms']=dict(selected=5,criterion='capacity_only')
            elif x is None and profile in ('matched','products','abstract','separated','sized','diverse','fabric0','fabric1','association') and arm in ('whole_service','layers','easy','routed','pooled','separate'):
                x,info['open_probe_ms']=compare_open(w,seed,arm)
            elif x is None and arm=='whole_service':
                from simulation.whole203 import options
                from simulation.control203 import choose as greedy
                starts=options(obs)+[greedy('topo',obs)]
                for candidate in starts:
                    if not np.array_equal(candidate,np.repeat(candidate[w['offset'][:-1]],np.diff(w['offset']),axis=0)):
                        raise ValueError('partial service in whole-service comparison')
                x,info['open_probe_ms']=certify_open(w,seed,starts,whole=True)
            elif x is None and arm in ('chains','layers','easy'):
                x,info['open_probe_ms']=at_open(w,arm=='chains',seed,arm=='easy',certify)
            elif x is None and arm in ('free','bundled'):
                from simulation.joint203 import independent
                x=independent(obs,arm=='bundled')
            elif x is None or arm=='dynamic':
                x=choose(obs,x,whole=arm=='whole',common=True)
            elapsed+=perf_counter()-before-(info['open_probe_ms']['verification']['elapsed'] if arm in ('linked','parallel') and t==0 else 0.)
            for k in range(t,min(seconds,t+14400),900):
                until=min(k+900,seconds)
                rec=h.run(x if k==t else None,until,drain=until==seconds)
                st=rec['stats'].sum(0)
                info.update(progress=until,open=rec['meta'][1],arrivals=int(st[0]),done=int(st[1]),
                    area_ms=rec['meta'][0]*1000/max(st[0],1),wall_s=perf_counter()-start,
                    gap=rec['meta'][9],elapsed_D_s=elapsed)
                save(stem.with_suffix('.progress'),info)
            for key in rows: rows[key].append(rec[key].copy())
            history=(rec['seen']-previous)/14400
            previous[:]=rec['seen']
        np.savez_compressed(stem.with_suffix('.npz'),hist=rec['hist'],**rows)
        if bound:
            np.testing.assert_array_equal(rec['visits'],rec['visits'][w['offset'][:-1]][w['biz']])
            if rec['stats'][:,[12,13,20]].any() or rec['refs'].any():
                raise RuntimeError('whole-service binding violation')
        info.update(summary(rec,info['seconds'],w))
        save(stem.with_suffix('.json'),info)
        print(seed,arm,info['all_requests'],round(info['delay_ms'],3),
              round(info['ms']['middle'],3),info['stable'],round(info['wall_s']),flush=True)
    except BaseException as exc:
        info.update(error=repr(exc))
        save(stem.with_suffix('.failure'),info)
        raise
    finally:
        h.close()


def fabric_pair(task):
    """Two fresh systems. Only target matrices cross, no resources or history."""
    seed,arm,hours,path,sha,profile,certify=task
    for k in (0,1):
        simulate((seed,arm,hours,path/str(k),sha,'fabric'+str(k),certify))
    if arm in ('family','linked'):
        for k in (0,1):
            simulate((seed,'swap_'+arm,hours,path/str(k),sha,'fabric'+str(k),certify))


def run_fabric(a,path,sha,pool,as_completed):
    if a.hours!=4 or a.certify_open or not set(a.arms)<=set(['whole_service','scalar','family','linked']):
        raise ValueError('P19 requires matched four-hour trials')
    path.mkdir(parents=True,exist_ok=False)
    for k in ('0','1'):(path/k).mkdir()
    tasks=[(s,arm,a.hours,path,sha,a.profile,False) for s in a.seeds for arm in a.arms]
    with pool(max_workers=a.jobs) as executor:
        jobs=[executor.submit(fabric_pair,t) for t in tasks]
        errors=[f.exception() for f in as_completed(jobs) if f.exception()]
    if errors:raise RuntimeError(errors)


def association_trial(job):
    seed,arm,hours,path,sha,profile,certify=job
    # Archived controls serve only as cross-interventions. The new planner
    # runs first and receives no file or result from any of the old arms.
    simulate((seed,arm,hours,path/'site',sha,profile,certify))
    if arm in ('linked','family'):
        simulate((seed,'swap_'+arm,hours,path/'site',sha,profile,certify))
        simulate((seed,'swap_'+arm,hours,path/'back',sha,'diverse',certify))


def run_associations(a,path,sha,pool,as_completed):
    if a.hours!=4 or a.certify_open or not set(a.arms)<=set(['whole_service','scalar','family','linked']):
        raise ValueError('P20 requires four-hour paired systems')
    path.mkdir(parents=True,exist_ok=False)
    for side in ('site','back'):(path/side).mkdir()
    jobs=[(s,arm,4,path,sha,a.profile,False) for s in a.seeds for arm in a.arms]
    with pool(max_workers=a.jobs) as executor:
        tasks=[executor.submit(association_trial,t) for t in jobs]
        errors=[f.exception() for f in as_completed(tasks) if f.exception()]
    if errors:raise RuntimeError(errors)


def main(argv=None):
    from concurrent.futures import ProcessPoolExecutor,as_completed
    p=argparse.ArgumentParser()
    p.add_argument('--label',required=True)
    # Explicit opt-in for the archive physical comparison. No learning.
    p.add_argument('--profile',default='distributed',choices=['distributed','clean','archive','hybrid','native','portfolio','matched','products','abstract','separated','sized','diverse','fabric_pair','association'])
    p.add_argument('--seeds',nargs='+',type=int,required=True)
    p.add_argument('--arms',nargs='+',choices=['whole','staged','dynamic','free','bundled','chains','layers','easy','whole_service','capacity','routed','pooled','separate','search','row','linked','parallel','scalar','family','direct_port','direct_load','own_cost','joint_cost','confirm7','slate48','slate192','linked192','trace23','dual23','proxy23','light23'],default=['whole','staged'])
    p.add_argument('--jobs',type=int,default=1)
    p.add_argument('--hours',type=int,required=True,help="4h multiples, zero only for a 300s feasibility screen")
    p.add_argument('--certify-open',action='store_true',help='prove dominated diagnostic candidates by cumulative area')
    a=p.parse_args(argv)
    if (a.hours<0 or a.hours%4 or a.jobs<1 or not a.label.replace('_','').isalnum()
            or any(len(set(v))!=len(v) for v in (a.seeds,a.arms))):
        p.error('positive jobs, multiples of four hours, simple labels and unique cells required')
    path=ROOT/a.label
    from simulation.selector203 import ARMS as selectors
    selectors=(*selectors,'slate48','slate192','linked192','trace23','dual23','proxy23','light23')
    worker=simulate
    if 'trace23' in a.arms:
        from simulation.funnel203 import replay
        if a.arms!=['trace23'] or path.exists():raise ValueError('P23 requires a fresh dedicated trace folder')
        worker=replay
    selector_mode=bool(set(a.arms)&set(selectors))
    if selector_mode and (not set(a.arms)<=set(selectors) or a.profile!='association' or a.hours!=4):
        raise ValueError('selectors require a separate four-hour P20 panel')
    if a.profile=='association' and not selector_mode:
        return run_associations(a,path,revision(),ProcessPoolExecutor,as_completed)
    if a.profile=='fabric_pair':
        return run_fabric(a,path,revision(),ProcessPoolExecutor,as_completed)
    path.mkdir(parents=True,exist_ok=True)
    sha=revision()
    tasks=[(s,arm,a.hours,path,sha,a.profile,a.certify_open) for s in a.seeds for arm in a.arms]
    if any(any(path.glob(f'{s}_{arm}.*')) for s,arm,*_ in tasks):raise FileExistsError(path)
    with ProcessPoolExecutor(max_workers=a.jobs) as pool:
        futures=[pool.submit(worker,t) for t in tasks]
        errors=[f.exception() for f in as_completed(futures) if f.exception()]
    if errors:raise RuntimeError(errors)
