"""P3 independent synthetic long-horizon holdout (no RL weights)."""
from __future__ import annotations
import argparse
import json
import time
from pathlib import Path
from statistics import mean
import numpy as np
from edge_d.world import make_world
from edge_d._engine.edge_rl.model import Arrival
from edge_joint.physical_rebuild.p3_exact_fast import FastExactPeriodSimulator
from edge_joint.physical_rebuild.macro_reference import FullPhysicalMacroRunner
from edge_joint.physical_rebuild.p2_sampling import (truth_from_requests,truth_metrics,
                                                     sample_blocks,estimate)
from edge_joint.physical_rebuild.p3_risk_sampling import plan_from_arrivals,estimate_with_plan
from research.PHYSICAL_REBUILD_P0.smoke import pick,make_legal_layout

MODES=('shifted_burst','persistent_hotspot','service_heavy_burst')


def make_tape(seed,mode,heavy_service):
    rng=np.random.default_rng(seed+19423)
    records=[]
    def generate(lo,hi,rate,service=None):
        t=lo
        while True:
            t+=rng.exponential(1./rate)
            if t>=hi:break
            records.append((t,int(rng.integers(32)),int(rng.integers(10)) if service is None else service))
    generate(0.,7200.,.17)
    if mode=='shifted_burst':
        generate(1261.3,1293.3,14.)
        generate(5637.4,5664.4,21.)
    elif mode=='persistent_hotspot':
        generate(2290.,2870.,3.5)
    elif mode=='service_heavy_burst':
        generate(2359.4,2381.4,15.,heavy_service)
        generate(6101.3,6127.2,20.,heavy_service)
    else:raise ValueError('Unknown P3 holdout mode')
    records.sort()
    return [Arrival(float(t),i,access,service)
            for i,(t,access,service) in enumerate(records)]


def case(seed,mode,*,seeds=32):
    t0=time.perf_counter()
    env=make_world(seed,0,'holdout')
    cpu=np.array([sum(env.w.stages[k,0] for k in chain) for chain in env.c.services],dtype=float)
    heavy=int(np.argmax(cpu))
    tape=make_tape(seed,mode,heavy)
    sim=FastExactPeriodSimulator(env,make_legal_layout(env),pick,1,0,False,request_timeout_seconds=1.5)
    runner=FullPhysicalMacroRunner(sim,scheduler_identity='P3-holdout-frozen-first-host',
                                   environment_identity=f'P3-synthetic-{seed}-{mode}')
    first=runner.step_macro(tape,tape_complete=True,decision_identity='P3-holdout-KEEP')
    second=runner.step_macro([],tape_complete=True,decision_identity='settle-only')
    result=next(x for x in first['released_rewards']+second['released_rewards'] if x['period']==0)
    blocks=truth_from_requests(sim.requests,0,failure_penalty=env.failure_penalty)
    truth=truth_metrics(blocks)
    assert truth['requests']==len(tape)
    assert abs(truth['penalized_mean_seconds']-result['penalized_e2e_seconds']) < 1e-8
    assert truth['timed_out']==result['timed_out']
    budgets=((16,(4,4,4,4)),(32,(8,8,8,8)),(64,(12,17,17,18)))
    all_est=[]
    for budget,counts in budgets:
        for s in range(seeds):
            risk_plan=plan_from_arrivals(tape,period=0,seed=s,budget=budget,
                                         stage_cpu_by_service=cpu,complete_tape=True)
            risk=estimate_with_plan(blocks,risk_plan,arrivals=tape)
            uni=estimate(blocks,sample_blocks(0,s,counts))
            for method,e in [('risk',risk),('uniform',uni)]:
                all_est.append(dict(method=method,budget=budget,sample_seed=s,
                                    e2e_error=abs(e['penalized_mean_seconds']-truth['penalized_mean_seconds'])
                                    if e['penalized_mean_seconds'] is not None else None,
                                    failure_error=abs(e['timeout_fraction']-truth['timeout_fraction'])
                                    if e['timeout_fraction'] is not None else None,
                                    p99_error=abs(e['p99_penalized_seconds']-truth['p99_penalized_seconds'])
                                    if e['p99_penalized_seconds'] is not None else None,
                                    estimated_requests=e['requests_estimate'],
                                    estimated_failure_fraction=e['timeout_fraction'],
                                    estimated_p99_seconds=e['p99_penalized_seconds'],
                                    estimated_e2e_seconds=e['penalized_mean_seconds']))
    return dict(seed=seed,mode=mode,requests=len(tape),heavy_service=heavy,
                reference=truth,macro_reward=result['reward_raw'],
                conservation_error=runner.sim.verify()[0],
                elapsed_seconds=time.perf_counter()-t0,
                event_count=runner.sim.events,
                summary=all_est,
                raw_request_outcomes=[dict(id=x.id,arrived=float(x.arrival.time),
                        status=x.lifecycle_status,score=float(
                            x.finish-x.arrival.time if x.lifecycle_status=='COMPLETED' else
                            x.deadline-x.arrival.time+env.failure_penalty))
                    for x in sim.requests if 0<=x.arrival.time<7200])


def aggregate(cases):
    rows=[]
    for mode in MODES:
        for budget in (16,32,64):
            for method in ('risk','uniform'):
                r=[e for c in cases if c['mode']==mode for e in c['summary']
                   if e['budget']==budget and e['method']==method]
                z=dict(mode=mode,budget=budget,method=method,trials=len(r))
                for key in ('e2e_error','failure_error','p99_error'):
                    vals=[x[key] for x in r if x[key] is not None]
                    z[key]=dict(max=max(vals),mean=mean(vals),p90=float(np.percentile(vals,90)),
                                missing=len(r)-len(vals))
                rows.append(z)
    return rows


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('--out',required=True,type=Path)
    cli.add_argument('--seeds',nargs='+',type=int,default=[20261222,20261223])
    cli.add_argument('--n-resamples',type=int,default=32)
    args=cli.parse_args()
    cases=[]
    for mode in MODES:
        for seed in args.seeds:
            r=case(seed,mode,seeds=args.n_resamples)
            cases.append(r)
            print('P3 holdout',mode,seed,'requests',r['requests'],
                  'timeouts',r['reference']['timed_out'],
                  'elapsed',round(r['elapsed_seconds'],2),flush=True)
    record=dict(phase='P3',stage='independent_synthetic_holdout_after_P2_four_seen_scenarios',
                model='original_28_stage_P0_P1_exact_physics',
                production_training_authorized=False,
                physical_state_sampling_successor_available=False,
                results=cases,aggregate=aggregate(cases))
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print('P3 finish. Holdout trajectories:',len(cases))

if __name__=='__main__':main()
