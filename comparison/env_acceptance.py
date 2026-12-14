"""ENV_IMPLEMENT01. Frozen controls on continuous ENV_SPEC01 external arrivals."""
from concurrent.futures import ThreadPoolExecutor
import ctypes as C
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np

from comparison.physical import (ARR, PLAN, BUDGET, H, E, S, validate, initial, build,
                                 rate_forecast, stratified_pilot)
from simulation.demand import EvolvingDemand
from simulation.reward import holding_cost, switch_cost, system_reward
from simulation.native.paths import PROJECT

SEEDS = (126401,126402,126403)
ARMS = ('static','whole','plain','periodic','adaptive')
FLAGS = ('decisions','choices','gap_seconds','internal','same','forced_remote',
         'both','prefer_local','prefer_remote','local_gain_s','remote_gain_s',
         'hops','forced_local','mbit_hops')
PARTS = ('mean_ms','uplink_ms','first_wired_ms','interstage_ms','compute_ms')


def write(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2)+'\n',encoding='utf8')
    # Windows readers can briefly deny replacement of a progress file.
    for attempt in range(21):
        try:
            tmp.replace(path)
            break
        except PermissionError:
            if os.name != 'nt' or attempt == 20:
                raise
            time.sleep(.05)


def bind(lib):
    v,i,d=C.c_void_p,C.c_int,C.c_double
    for name,ret,args in [
        ('review_create',v,[i,i]),('review_delete',None,[v]),('review_layout',i,[v,v]),
        ('review_period',i,[v,i,v]),('review_step',i,[v,v,i,d]),('review_report',None,[v]*5),
        ('review_hist',i,[v,i,v]),('review_hash',C.c_uint64,[v]),('review_snapshot',i,[v,C.c_char_p]),
        ('capacity_search',d,[v,v,v,i,i,i,i,v])]:
        fn=getattr(lib,name)
        fn.restype,fn.argtypes=ret,args
    return lib


def plan(lib,x,pilot,rates,seed,whole,steps):
    y=np.ascontiguousarray(x,dtype='uint8').copy()
    score=lib.capacity_search(y.ctypes.data,BUDGET.ctypes.data,pilot.ctypes.data,
                              len(pilot),seed,whole,steps,rates.ctypes.data)
    validate(y,whole)
    return score,y


def first_layouts(lib):
    # Fixed independent planning draws from nominal source rates, no test history.
    nominal=rate_forecast([np.ones(10)])[3:13]
    rates=rate_forecast([nominal])
    rng=np.random.default_rng(126300)
    pilot=np.empty(1200,PLAN)
    pilot['src']=rng.integers(32,size=len(pilot))
    pilot['svc']=rng.choice(10,len(pilot),p=nominal/nominal.sum())
    pilot['t']=rng.exponential(1/nominal.sum(),len(pilot)).cumsum()
    starts=[initial(j) for j in (41,42,43)]
    def select(xs,whole):
        options=[plan(lib,x,pilot,rates,310+i,whole,4500) for i,x in enumerate(xs)]
        return min(options,key=lambda o:o[0])[1]
    full=select(starts,True)
    staged=select([full,*starts],False)
    return dict(whole=full,staged=staged)


def arrivals(a,offset):
    rows=np.empty(len(a),ARR)
    for k in ('t','src','svc','user'):
        rows[k]=a[k]
    rows['id']=np.arange(offset,offset+len(a))
    return rows


def totals(x,hist):
    a,n=map(int,x[:2])
    if n!=hist.sum() or n>a:
        raise AssertionError('Completion count mismatch')
    valid=n and n==a
    out=dict(arrivals=a,completed=n,outstanding=a-n)
    for label,value in zip(PARTS,x[2:]):
        out[label]=float(1000*value/n) if valid else None
    for p in (95,99):
        out[f'p{p}_ms_bin']=int(np.searchsorted(hist.cumsum(),(n*p+99)//100)) if valid else None
    return out


class Trial:
    def __init__(self,lib,arm,periods,x,mode=None):
        self.lib,self.arm,self.periods=lib,arm,periods
        self.handle=lib.review_create(int(arm=='plain') if mode is None else mode,periods)
        self.layouts=[]
        self.fees=[]
        self.loads=[]
        self.previous=np.zeros(168)
        self.decide(x)
        self.stopped=False

    def decide(self,y):
        validate(y,self.arm=='whole')
        change=bool(self.layouts and not np.array_equal(self.layouts[-1],y))
        fee=float(switch_cost(self.layouts[-1].astype(bool),y.astype(bool))) if change else 0.
        if change or not self.layouts:
            if self.lib.review_layout(self.handle,y.ctypes.data):
                raise ValueError('Layout rejected')
        self.layouts.append(y)
        self.fees.append((float(holding_cost(y)),fee,change))

    def step(self,rows,end):
        code=self.lib.review_step(self.handle,rows.ctypes.data,len(rows),end)
        if code<0:
            raise ArithmeticError(self.arm+' native failure')
        self.stopped=bool(code)

    def stat(self):
        out=[np.empty(shape) for shape in (9,(10,7),(28,14),168)]
        self.lib.review_report(self.handle,*(a.ctypes.data for a in out))
        s=out[0]
        if s[4]>1e-8 or s[5]>1e-7 or s[8]>1e-6:
            raise ArithmeticError(f'capacity/latency/work mismatch {s}')
        return out

    def cohort(self,p):
        row=np.empty(3)
        if self.lib.review_period(self.handle,p,row.ctypes.data):
            raise ArithmeticError('missing cohort')
        return row

    def boundary(self):
        s,classes,_,busy=self.stat()
        util=(busy-self.previous)/H
        if np.max(util)>1+1e-7 or np.min(util)<-1e-7:
            raise ArithmeticError('invalid resource utilization')
        self.loads.append(util)
        self.previous=busy
        return dict(outstanding=int(s[1]),peak=int(s[2]),longest_s=float(s[3]),
                    completed=int(classes[:,1].sum()),changed=self.fees[-1][2])

    def report(self,folder,tag,sha,key,hashes):
        s,classes,metrics,busy=self.stat()
        now,live,peak,longest,cap,err,decisions,completed,work=s
        hist=[]
        for i in range(10):
            a=np.empty(self.lib.review_hist(self.handle,i,None),dtype='uint64')
            self.lib.review_hist(self.handle,i,a.ctypes.data)
            hist.append(a)
        total_hist=np.zeros(max(map(len,hist)),dtype='uint64')
        for a in hist:
            total_hist[:len(a)]+=a
        cohort=[]
        for j,(h,c,change) in enumerate(self.fees):
            a,n,l=self.cohort(j)
            valid=a>0 and n==a
            cohort.append(dict(period=j+1,arrivals=int(a),completed=int(n),changed=change,
                               replicas=int(self.layouts[j].sum()),holding=h,switch=c,
                               mean_ms=float(1000*l/n) if valid else None,
                               reward=float(system_reward(l/n,h,c)) if valid else None))
        overall=totals(classes.sum(0),total_hist)
        if overall['arrivals']!=sum(z['arrivals'] for z in cohort) or overall['completed']!=sum(
                z['completed'] for z in cohort):
            raise ArithmeticError('period totals disagree with classes')
        passed=(not self.stopped and overall['outstanding']==0 and len(cohort)==self.periods)
        if self.stopped:
            if abs(longest-30)>1.e-6 or live<=2500:
                raise ArithmeticError('invalid severe threshold')
            if self.lib.review_snapshot(self.handle,os.fsencode(folder/(tag+'.chk'))):
                raise OSError('snapshot failed')
        if not passed and not self.stopped:
            raise AssertionError('unexpected incomplete branch')
        if not passed:
            for name in (*PARTS,'p95_ms_bin','p99_ms_bin'):
                overall[name]=None
        if passed:
            exact=sum(z['arrivals']*z['mean_ms'] for z in cohort)/overall['arrivals']
            if abs(exact-overall['mean_ms'])>1e-5:
                raise ArithmeticError('system mean disagrees with cohorts')
        np.savez_compressed(folder/(tag+'.npz'),layouts=self.layouts,stage_metrics=metrics,
                            busy_seconds=busy,period_load=np.asarray(self.loads),class_totals=classes,
                            **{f'hist{i}':v for i,v in enumerate(hist)})
        # Exclude the still-running physical tail from the period load series.
        result=dict(sha=sha,case=key,arm=self.arm,status='settled' if passed else 'severe',
             physical_s=now,total_live=int(live),peak=int(peak),longest_over_s=longest,
             max_capacity_error=cap,max_time_error=err,work_error=work,dispatches=int(decisions),
             dispatch_hash=str(self.lib.review_hash(self.handle)),overall=overall,
             classes=[totals(v,a) for v,a in zip(classes,hist)],moves=sum(z['changed'] for z in cohort),
             holding=sum(z['holding'] for z in cohort),switch=sum(z['switch'] for z in cohort),
             reward=sum(z['reward'] for z in cohort) if passed else None,
             periods=cohort,stage_summary=dict(zip(FLAGS,metrics.sum(0).tolist())),
             means_by_resource=[float(z.mean()/now) for z in np.split(busy,[32,136])],
             peaks_by_resource=[float(z.max()/now) for z in np.split(busy,[32,136])],
             inputs=hashes)
        write(folder/(tag+'.json'),result)
        self.lib.review_delete(self.handle)
        self.handle=None
        return result


def propose(lib,source,obs,tape,p):
    # History only. Shared proposal, independent of T, for both switching rules.
    pilot=stratified_pilot(tape,np.random.default_rng(31000+p))
    rates=rate_forecast([obs])
    args=(pilot,rates,2100+p,False)
    before=plan(lib,source,*args,0)[0]
    score,y=plan(lib,source,*args,1500)
    return y,before,score


def run_case(folder,profile,seed,periods,sha,library):
    prefix=f'{profile}-{seed}'
    lib=bind(C.CDLL(str(folder/library)))
    model=EvolvingDemand(seed,profile=profile,steps=periods)
    with np.load(folder/'initial.npz') as f:
        layouts=dict(f)
    trials={k:Trial(lib,k,periods,layouts['whole' if k=='whole' else 'staged']) for k in ARMS}
    offset=0
    outcomes={}
    prefixes=[]
    started=time.monotonic()

    def close(k):
        tag=prefix+'-'+k
        result=trials.pop(k).report(folder,tag,sha,prefix,prefixes)
        outcomes[k]=[result['status'],result['physical_s'],result['overall']['mean_ms']]
        print(prefix,k,outcomes[k],flush=True)

    with ThreadPoolExecutor(max_workers=len(ARMS)) as pool:
        for p in range(periods):
            if not trials:
                break
            proposal=None
            if p:
                if 'periodic' in trials or 'adaptive' in trials:
                    y,before,after=propose(lib,layouts['staged'],prev_obs,previous,p)
                    proposal=dict(initial_proxy=before,proposal_proxy=after)
                for k,trial in trials.items():
                    x=trial.layouts[-1]
                    if k=='periodic' and p%12==0:
                        x=y
                    if k=='adaptive':
                        pilot=stratified_pilot(previous,np.random.default_rng(31000+p))
                        old=plan(lib,x,pilot,rate_forecast([prev_obs]),2100+p,False,0)[0]
                        # One-period estimated gain under original charge weights.
                        gain=10*(old-after)+holding_cost(x)-holding_cost(y)-switch_cost(x.astype(bool),y.astype(bool))
                        proposal.update(current_proxy=old,estimated_gain=float(gain))
                        if gain>0:
                            x=y
                    trial.decide(x)
                del previous
            tape=[]
            digest=sha256()
            for b in range(0,H,300):
                start=p*H+b
                a=model.read(start,start+300)
                digest.update(a.tobytes())
                tape.append(a)
                batch=arrivals(a,offset)
                offset+=len(a)
                futures=[pool.submit(t.step,batch,start+300) for t in trials.values() if not t.stopped]
                for fut in futures:
                    fut.result()
                if all(t.stopped for t in trials.values()):
                    break
            prefixes.append(dict(period=p+1,through_s=start+300,offered_sha256=digest.hexdigest(),
                                 offered=sum(map(len,tape))))
            for k in list(trials):
                if trials[k].stopped:
                    close(k)
            row=dict(period=p+1,elapsed_s=round(time.monotonic()-started,2),source=prefixes[-1],
                     proposal=proposal,active={k:t.boundary() for k,t in trials.items()},finished=outcomes)
            with (folder/(prefix+'.jsonl')).open('a',encoding='utf8') as log:
                log.write(json.dumps(row,allow_nan=False)+'\n')
            if not trials:
                break
            prev_obs=model.counts.sum(0)/H
            previous=np.concatenate(tape) if 'adaptive' in trials or 'periodic' in trials else None
            del tape
            model.advance()
        # Hold the last layout. Only the first 168 cohorts are scored.
        while trials:
            for k,t in list(trials.items()):
                _,cs,_,_=t.stat()
                if t.stopped or np.all(cs[:,0]==cs[:,1]):
                    close(k)
            if not trials:
                break
            now=model.clock
            end=min(now+1,model.period*H)
            tail=model.read(now,end)
            batch=arrivals(tail,offset)
            offset+=len(tail)
            for t in trials.values():
                t.step(batch,end)
            if end==model.period*H:
                model.advance()
    return outcomes


def sanity(lib,layouts,out):
    # Compare against the original load_aware callback with identical precision.
    rows=arrivals(EvolvingDemand(126301).read(0,60),0)
    a,b=[Trial(lib,'static',1,layouts['staged'],mode=i) for i in (0,2)]
    for t in (a,b):
        t.step(rows,60)
    for first,second in zip(a.stat(),b.stat()):
        np.testing.assert_array_equal(first,second)
    assert lib.review_hash(a.handle)==lib.review_hash(b.handle)
    check=dict(arrivals=len(rows),decisions=int(a.stat()[0][6]),hash=str(lib.review_hash(a.handle)))
    for t in (a,b):
        lib.review_delete(t.handle)
    # On an overloaded wireless resource a crossing between polls must be exact.
    trial=Trial(lib,'static',1,layouts['staged'])
    overload=np.zeros(2600,ARR)
    overload['t']=0.125
    overload['svc']=9
    overload['id']=np.arange(len(overload))
    trial.step(overload,40)
    s=trial.stat()[0]
    assert trial.stopped and s[0]==30.125 and s[1]==2600
    check['guard_stop_s']=s[0]
    lib.review_delete(trial.handle)
    write(out/'sanity.json',check)


def evaluate(out,mode):
    sha=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    lib,meta=build(out,acceptance=True)
    bind(lib)
    layouts=first_layouts(lib)
    np.savez_compressed(out/'initial.npz',**layouts)
    sanity(lib,layouts,out)
    periods=168 if mode=='formal' else 1
    cases=[(profile,seed) for seed in SEEDS for profile in ('normal','stress')] if mode=='formal' else [('normal',126302)]
    write(out/'manifest.json',dict(sha=sha,mode=mode,cases=cases,periods=periods,arms=ARMS,
          primary='static',updates=0,source_version='ENV_SPEC01',**meta))
    library='physical.dll' if os.name=='nt' else 'physical.so'
    with ThreadPoolExecutor(max_workers=len(cases)) as pool:
        pending={f'{profile}-{seed}':pool.submit(run_case,out,profile,seed,periods,sha,library)
                 for profile,seed in cases}
        result={k:v.result() for k,v in pending.items()}
    write(out/'summary.json',dict(sha=sha,results=result))
