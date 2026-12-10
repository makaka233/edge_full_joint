"""Continuous *nonempty-queue* reference against the original KKT event engine.

The test deliberately overloads a SMALL synthetic topology to measure surrogate
error in a regime that earlier, cold/drained 32-node calibration did not cover.
It is calibration evidence, not a new training environment and not a 7200s
Reward certificate. Each seed is one continuous native and fluid trajectory.
"""
from __future__ import annotations
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import numpy as np


def stress(*, seeds=(13, 17), duration=24.0, rate=12.0, windows=4, dt=0.25):
    if duration <= 0 or rate <= 0 or windows < 2 or dt <= 0 or len(set(seeds)) != len(seeds):
        raise ValueError('Invalid stress specification')
    from edge_d._engine.edge_rl.model import Arrival
    from research.MULTISCALE.calibrate_native import make_native_pair
    traces=[]
    for seed in seeds:
        pair=make_native_pair(seed,shape='small2')
        rng=np.random.default_rng(seed)
        rows=[]
        bounds=np.linspace(0.0,duration,windows+1)
        saw_nonempty=False
        for lo,hi in zip(bounds[:-1],bounds[1:]):
            count=int(rng.poisson(rate*(hi-lo)))
            times=np.sort(rng.uniform(lo,hi,size=count))
            arrivals=[Arrival(float(t),int(rng.integers(40)),int(rng.integers(2)),0)
                      for t in times]
            rec=pair.advance(arrivals,end=float(hi),dt=dt,max_requests=8000)
            exact=int(rec.error.native_active)
            saw_nonempty |= exact>0
            rows.append(dict(start=float(lo),end=float(hi),arrival_digest=rec.arrival_digest,
                generated=len(arrivals),native_active=exact,
                fluid_active=float(rec.error.approximate_active),
                active_gap=float(rec.error.active_request_error),
                max_resource_work_error_seconds=float(rec.error.max_capacity_normalized_work_seconds),
                native_complete=int(rec.exact.checkpoint.completed_requests),
                fluid_complete=float(pair.fluid.completed)))
        # Original in-flight requests are NOT terminated at ordinary window edges.
        sim=pair.exact
        completed=[float(r.finish-r.arrival.time) for r in sim.requests if r.finish is not None]
        queued=int(sim.active_requests)
        if not saw_nonempty:
            raise AssertionError('Stress did not produce a nonempty exact state')
        if len(sim.requests)!=sum(r['generated'] for r in rows):
            raise AssertionError('Exact arrival ledger differs from exogenous arrivals')
        if abs(float(pair.fluid.admitted)-len(sim.requests))>1e-6:
            raise AssertionError('Fluid exogenous arrival mass differs from exact')
        final=pair.windows[-1].error
        traces.append(dict(seed=seed,trajectory_id=f'stress-{seed}',
            known_demand='synthetic small2, deliberate overload for validation only',
            duration_seconds=float(duration),n_arrivals=len(sim.requests),
            native_completed=len(completed),native_unfinished=queued,
            native_completed_e2e_mean_seconds=float(np.mean(completed)) if completed else None,
            native_completed_p99_seconds=float(np.quantile(completed,.99)) if completed else None,
            fluid_pending=float(pair.fluid.queue.sum()),
            fluid_latency_proxy_seconds=float(pair.fluid.latency_proxy_mean()),
            residual_native_fluid_active=float(final.active_request_error),
            max_resource_work_error_seconds=max(r['max_resource_work_error_seconds'] for r in rows),
            windows=rows))
    return dict(kind='nonempty_native_kkt_surrogate_forward_error',trajectories=traces,
        independent_seeds=list(seeds),total_native_unfinished=sum(t['native_unfinished'] for t in traces),
        native_engine='edge_joint.adaptive_physics.PeriodSimulator',
        e2e_or_p99_credible_under_congestion=False,
        certified_7200s_reward=False,diagnostic_only=True,
        warning='Fluid latency proxy is NOT the true censored E2E or P99, and must not drive D/T reward.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--seeds',type=int,nargs='+',default=[13,17])
    p.add_argument('--duration',type=float,default=24.)
    p.add_argument('--rate',type=float,default=12.)
    a=p.parse_args()
    result=stress(seeds=tuple(a.seeds),duration=a.duration,rate=a.rate)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(trajectory_count=len(result['trajectories']),
                          native_unfinished=result['total_native_unfinished'],
                          max_gap=max(t['residual_native_fluid_active'] for t in result['trajectories'])),indent=2))

if __name__=='__main__':main()
