"""Frozen full 28-stage KKT benchmark: P2 baseline vs P3 opt-in fast observation.

Same legal deployment, same request tape and unchanged P0/P1 scoring.
No RL, no statistical simulation, no shortened physical time.
"""
from __future__ import annotations
import argparse
import gc
import hashlib
import json
import time
from pathlib import Path
import numpy as np
from edge_d.world import make_world
from edge_d._engine.edge_rl.model import Arrival
from edge_joint.physical_rebuild.cancellable import CancellablePeriodSimulator,timed_request_metrics
from edge_joint.physical_rebuild.p3_exact_fast import FastExactPeriodSimulator
from research.PHYSICAL_REBUILD_P0.smoke import pick,make_legal_layout


def tape_for(seconds,rps,seed):
    rng=np.random.default_rng(seed)
    x=[];t=0.
    while True:
        t+=rng.exponential(1./rps)
        if t>=seconds:break
        x.append(Arrival(t,len(x),int(rng.integers(32)),int(rng.integers(10))))
    return x


def run(kind,arrivals,seconds,*,seed=20261210,chunk=600.):
    cls={'base':CancellablePeriodSimulator,'fast':FastExactPeriodSimulator}[kind]
    env=make_world(seed,0,'holdout')
    sim=cls(env,make_legal_layout(env),pick,1,0,False,request_timeout_seconds=1.5)
    start=time.perf_counter()
    sim.add_arrivals(arrivals)
    added=time.perf_counter()
    for i in range(1,int(np.ceil(seconds/chunk))+1):
        boundary=min(seconds,float(i)*chunk)
        if sim.now < boundary:
            sim.run_until(boundary)
        print(kind, 'physical',boundary,'/',seconds,'wall',round(time.perf_counter()-start,2),flush=True)
    sim.run_until(seconds+1.5)
    stopped=time.perf_counter()
    conservation,cap_error=sim.verify()
    metrics=timed_request_metrics(sim.requests,env.failure_penalty)
    h=hashlib.sha256()
    bins=[dict(arrivals=0,timed_out=0,delay_sum=0.) for _ in range(int(seconds//24))]
    for r,d in zip(sim.requests,metrics['scores']):
        h.update(repr((r.id,float(r.arrival.time),int(r.arrival.access),int(r.arrival.service),
            r.lifecycle_status,r.finish,r.timed_out_at,r.discarded_work)).encode('utf-8'))
        block=min(len(bins)-1,int(r.arrival.time//24))
        bins[block]['arrivals']+=1
        bins[block]['timed_out']+=int(r.lifecycle_status=='TIMED_OUT')
        bins[block]['delay_sum']+=float(d)
    assert sum(x['arrivals'] for x in bins)==len(arrivals)
    assert sum(x['timed_out'] for x in bins)==sim.timed_out_requests
    result=dict(mode=kind,source='original 28-stage P0 physical kernel',seed=seed,
                rps=20,seconds=seconds,n_requests=len(arrivals),
                setup_submit_wall_seconds=added-start,
                physical_wall_seconds=stopped-added,
                total_wall_seconds=stopped-start,
                events=sim.events,stale_events=sim.stale_events,
                complete=sim.physical_completions,timeout=sim.timed_out_requests,
                penalized_mean_seconds=metrics['e2e_penalized'],
                p99_seconds=metrics['p99_penalized'],
                holding_cost=sim.holding_cost(),
                reward_raw=-env.cost['delay_weight']*metrics['e2e_penalized']-sim.holding_cost(),
                physical_conservation_error=conservation,capacity_error=cap_error,
                request_outcome_sha256=h.hexdigest(),raw_24s_buckets=bins,
                feature_wall_seconds=sim.profile['feature_seconds'])
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--seconds',type=float,default=7200.)
    p.add_argument('--rps',type=float,default=20.)
    p.add_argument('--modes',nargs='+',choices=['base','fast'],default=['base','fast'])
    p.add_argument('--out',required=True,type=Path)
    args=p.parse_args()
    if args.seconds%24:raise ValueError('Physical seconds must be a multiple of 24')
    tape=tape_for(args.seconds,args.rps,101023)
    print('P3 exact benchmark tape length',len(tape),flush=True)
    records=[]
    for kind in args.modes:
        r=run(kind,tape,args.seconds)
        r['rps']=args.rps
        records.append(r)
        args.out.parent.mkdir(parents=True,exist_ok=True)
        args.out.write_text(json.dumps(dict(kind='P3_EXACT_PHYSICAL_BENCHMARK',records=records),
                                        ensure_ascii=False,indent=2)+'\n')
        print('P3 completed',kind,'wall',r['physical_wall_seconds'],'outcome',r['request_outcome_sha256'],flush=True)
        gc.collect()
    if len(records)==2:
        a,b=records
        matching=('request_outcome_sha256','n_requests','events','stale_events','complete','timeout',
                 'penalized_mean_seconds','p99_seconds','reward_raw','raw_24s_buckets')
        differences={key:(a[key],b[key]) for key in matching if a[key]!=b[key]}
        if differences:raise AssertionError(f'P3 fast physical results differ from original: {str(differences)[:200]}')
        data=dict(kind='P3_EXACT_PHYSICAL_BENCHMARK',records=records,
                  physical_speedup=a['physical_wall_seconds']/b['physical_wall_seconds'],
                  exact_result_match=True)
        args.out.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
        print('P3 exact physical speedup',data['physical_speedup'],flush=True)

if __name__=='__main__': main()
