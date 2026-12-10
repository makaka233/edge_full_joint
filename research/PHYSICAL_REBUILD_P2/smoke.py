"""P2 offline 7200s full-vs-24s stratification on real 28-stage engine.

Synthetic traffic, NOT the registered historical population and NOT learned D/S/T.
Exact source-of-truth uses P1 FULL physical; no online FAST reward is emitted.
"""
from __future__ import annotations
import argparse
import json
import time
from pathlib import Path
import numpy as np

from edge_d.world import make_world
from edge_d._engine.edge_rl.model import Arrival
from edge_joint.physical_rebuild.cancellable import CancellablePeriodSimulator
from edge_joint.physical_rebuild.macro_reference import FullPhysicalMacroRunner
from edge_joint.physical_rebuild.p2_sampling import (
    truth_from_requests,truth_metrics,sample_blocks,estimate,audit_holdout)
from research.PHYSICAL_REBUILD_P0.smoke import pick,make_legal_layout


def make_tape(seed,mode):
    rng=np.random.default_rng(seed+23877)
    result=[]
    # Continuous sparse background request rate ~0.17/s for 7200s.
    t=0.
    while True:
        t+=rng.exponential(1/.17)
        if t>=7200.:break
        result.append(Arrival(t,len(result),int(rng.integers(32)),int(rng.integers(10))))
    if mode=='burst':
        # Exogenous 2x24s shock zones. Not an empirical population calibration.
        for lo,rate in ((1810.,15.),(5420.,23.)):
            t=lo
            while True:
                t+=rng.exponential(1/rate)
                if t>=lo+24.:break
                result.append(Arrival(t,100000+len(result),int(rng.integers(32)),int(rng.integers(10))))
    return sorted(result,key=lambda a:(a.time,a.user,a.access,a.service))


def run_one(seed,mode):
    started=time.perf_counter()
    env=make_world(seed,0,'holdout')
    sim=CancellablePeriodSimulator(env,make_legal_layout(env),pick,1,0,False,
                                   request_timeout_seconds=1.5)
    runner=FullPhysicalMacroRunner(sim,scheduler_identity='P2-frozen-first-host-S',
                                   environment_identity=f'synthetic-world-{seed}')
    tape=make_tape(seed,mode)
    macro=runner.step_macro(tape,tape_complete=True,decision_identity='fixed-D-T')
    # Empty explicit next period to finish the late-t0 requests. Not a claim
    # about real background demand beyond the reference interval.
    runner.step_macro([],tape_complete=True,decision_identity='settlement-only')
    blocks=truth_from_requests(runner.sim.requests,0,
                               failure_penalty=runner.sim.env.failure_penalty)
    truth=truth_metrics(blocks)
    raw_requests=[]
    for q in runner.sim.requests:
        if 0. <= q.arrival.time < 7200.:
            assert q.lifecycle_status in ('COMPLETED','TIMED_OUT')
            raw_requests.append(dict(id=q.id,arrival_time=float(q.arrival.time),
                                     service=int(q.arrival.service),access=int(q.arrival.access),
                                     status=q.lifecycle_status,deadline=float(q.deadline),
                                     completion_time=q.finish,timeout_at=q.timed_out_at,
                                     scored_delay_seconds=(q.finish-q.arrival.time if q.lifecycle_status=='COMPLETED'
                                         else q.deadline-q.arrival.time+runner.sim.env.failure_penalty)))
    budgets=((1,1,1,1),(2,2,2,2),(4,4,4,4),(8,8,8,8),(12,16,16,16))
    results=[]
    for counts in budgets:
        for sampling_seed in range(8):
            chosen=sample_blocks(0,seed*10+sampling_seed,counts)
            measured=estimate(blocks,chosen)
            results.append(dict(counts=counts,seed=sampling_seed,selected=chosen,
                                estimate=measured,
                                error_mean_seconds=abs(measured['penalized_mean_seconds']-truth['penalized_mean_seconds'])
                                if measured['penalized_mean_seconds'] is not None else None,
                                error_timeout_fraction=abs(measured['timeout_fraction']-truth['timeout_fraction'])
                                if measured['timeout_fraction'] is not None else None,
                                error_p99_seconds=abs(measured['p99_penalized_seconds']-truth['p99_penalized_seconds'])
                                if measured['p99_penalized_seconds'] is not None else None))
    return dict(seed=seed,scenario=mode,kind='SYNTHETIC_28_STAGE_FULL_7200S',
                reference=dict(requests=truth['requests'],failed=truth['timed_out'],
                               penalized_e2e_seconds=truth['penalized_mean_seconds'],
                               p99_seconds=truth['p99_penalized_seconds'],
                               timeout_fraction=truth['timeout_fraction'],
                               physical_events=runner.sim.events,
                               physical_conservation_error=runner.sim.verify()[0]),
                raw_requests=raw_requests,
                sample_results=results,elapsed_seconds=time.perf_counter()-started,
                sample_only_statistics=True,successor_state_estimated=False,
                training_fast_allowed=False)


def summarize(results):
    aggregate={}
    for s in results:
        for row in s['sample_results']:
            k=str(tuple(row['counts']))
            key=(s['scenario'],k)
            a=aggregate.setdefault(key,dict(scenario=s['scenario'],counts=list(row['counts']),n=0,
                                            max_mean_error_seconds=0.,max_timeout_error=0.,
                                            max_p99_error_seconds=0.,failed_estimates=0))
            a['n']+=1
            if row['error_mean_seconds'] is None:
                a['failed_estimates']+=1
            else:
                for out,inp in [('max_mean_error_seconds','error_mean_seconds'),
                                ('max_timeout_error','error_timeout_fraction'),
                                ('max_p99_error_seconds','error_p99_seconds')]:
                    a[out]=max(a[out],row[inp])
    return list(aggregate.values())


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--seeds',type=int,nargs='+',default=[20261210,20261211])
    parser.add_argument('--modes',nargs='+',default=['steady','burst'])
    args=parser.parse_args()
    records=[]
    for mode in args.modes:
        for seed in args.seeds:
            r=run_one(seed,mode)
            records.append(r)
            print('P2:',mode,seed,'requests:',r['reference']['requests'],
                  'failures:',r['reference']['failed'],
                  'elapsed:',round(r['elapsed_seconds'],3),flush=True)
    doc=dict(stage='P2',reference='46676aa',full_reference=True,
             workload='SYNTHETIC; not 20 req/s real full population',
             train_physical_gs=0,results=records,summary=summarize(records),
             risk_decision='DO NOT ENABLE FAST; state advance surrogate not independently validated')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(doc,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('completed; summary:',json.dumps(doc['summary'],ensure_ascii=False),flush=True)

if __name__=='__main__':main()
