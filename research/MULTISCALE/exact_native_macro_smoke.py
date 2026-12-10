"""Independent REAL original Simulator parity, long-clock and memory tests.

Runs on original GitHub checkout. It does not pretend 2-node physics is the
EXP112/114 32-node service deployment benchmark or 74-dimensional T training.
"""
from __future__ import annotations
import argparse
from dataclasses import asdict
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np

from edge_joint.multiscale.exact_macro import ExactMacroRunner
from edge_joint.multiscale.exact_stream import streaming_simulator_type, PhysicalBudgetExceeded


def make_world():
    from edge_d._engine.edge_rl.model import World
    c=SimpleNamespace(n=2,k=2,users=20,physical_node_ids=[],
      nodes=[[2.,12.,64.,300.,0],[2.,12.,64.,300.,0]],
      links=[[0,1,200.,1.]],services=[[0,1]],
      stages=[[1.,.5,1.,1.,1.],[1.,.5,1.,1.,1.]],
      region_phases=[0.],preferences=[[1.]],user_rate=.1,
      daily_amplitude=0.,day_seconds=86400.,period_seconds=7200.,
      latency_ref_seconds=1.,censor_penalty_seconds=10.)
    w=World(c)
    w.t=0.
    env=SimpleNamespace(w=w,N=2,K=2,spec=w.stages[:,3:5],
       capacity=w.nodes[:,1:3],
       cost={'holding_weight':.01,'resource_normalizer':1.,
             'switch_weight':.01,'removal_ratio':.25})
    return env


def generate(seed, period, duration, rate):
    from edge_d._engine.edge_rl.model import Arrival
    rng=np.random.default_rng(int(seed)+period*10007)
    start=period*duration
    end=start+duration
    t=start
    result=[]
    while True:
        t+=rng.exponential(1/rate)
        if t>=end:break
        access=int(rng.integers(2))
        result.append(Arrival(float(t),len(result)%20,access,0))
    return result


def run(seed, *, period_seconds=24., epochs=8, rate=.15):
    from edge_joint.adaptive_physics import PeriodSimulator
    env=make_world()
    initial=np.ones((2,2),dtype=bool)
    pick=lambda obs,mask: int(np.flatnonzero(mask)[0])
    exact_cls=streaming_simulator_type(PeriodSimulator)
    stream=exact_cls(env,initial,pick,1,0,False,max_active=10000,
                     max_heap=50000,max_events_per_window=1_000_000)
    baseline=PeriodSimulator(env,initial,pick,1,0,False)
    runner=ExactMacroRunner(stream,period_seconds=period_seconds,tail_seconds=1.,
          delay_weight=10.,failure_penalty_seconds=10.,micro_seconds=min(24.,period_seconds))
    rows=[]
    for epoch in range(epochs):
        arrivals=generate(seed,epoch,period_seconds,rate)
        layout=initial if epoch%2==0 else np.array([[1,0],[1,1]],bool)
        if epoch and not np.array_equal(layout,baseline.deployment):
            baseline.redeploy(layout)
        baseline.add_arrivals(arrivals)
        baseline.run_until((epoch+1)*period_seconds)
        step=runner.advance(arrivals,layout=layout)
        before=[r.outstanding() for r in baseline.resources]
        after=[r.outstanding() for r in stream.resources]
        if not np.allclose(before,after,rtol=0,atol=1e-7):
            raise AssertionError('Native KKT resource work changed under compaction')
        if baseline.active_requests!=stream.active_requests:
            raise AssertionError('Native active jobs changed under compaction')
        for score in step.scored_from_previous:
            reference=[]
            for req in baseline.requests:
                if score.start<=req.arrival.time<score.end:
                    if req.finish is not None and req.finish<=score.deadline:
                        reference.append(req.finish-req.arrival.time)
                    else:
                        reference.append(score.deadline-req.arrival.time+10.)
            if len(reference)!=score.arrivals:
                raise AssertionError('Cohort count differs from untouched native reference')
            if reference:
                if not np.isclose(np.mean(reference),score.mean_penalized_e2e_seconds,atol=1e-9):
                    raise AssertionError('Macro penalized mean differs from native simulator')
                if not np.isclose(np.quantile(reference,.99),score.p99_penalized_e2e_seconds,atol=1e-9):
                    raise AssertionError('Macro P99 differs from native simulator')
        rows.append(dict(gs=epoch,arrived=len(arrivals),active=step.active,
                         scored=[asdict(x) for x in step.scored_from_previous],
                         native_work_error_max=float(max(abs(np.asarray(before)-np.asarray(after))))))
    # A declared terminal horizon may be followed by a quiet tail for closing
    # the final cohort; no pseudo-trajectory is stitched to the original run.
    runner.complete_last_cohort(terminal_no_new_demand=True)
    baseline.run_until(epochs*period_seconds+1.)
    last=runner.receipts[-1]
    reference=[(r.finish-r.arrival.time if r.finish is not None and
                r.finish<=last.deadline else last.deadline-r.arrival.time+10.)
               for r in baseline.requests if last.start<=r.arrival.time<last.end]
    if reference and not np.isclose(last.mean_penalized_e2e_seconds,np.mean(reference),atol=1e-9):
        raise AssertionError('Terminal native score mismatch')
    return dict(seed=seed,period_seconds=period_seconds,epochs=epochs,
                rate_per_second=rate,all_legacy_events_baseline=baseline.events,
                streaming_native_events=stream.events,
                original_E2E_and_P99_identical_for_scored_cohorts=True,
                max_work_error=max(z['native_work_error_max'] for z in rows),
                complete_native_evaluation=True,
                exact_streaming=runner.report(),steps=rows)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--seeds',nargs='+',type=int,default=[13,17])
    p.add_argument('--period-seconds',type=float,default=24.)
    p.add_argument('--epochs',type=int,default=8)
    p.add_argument('--rate',type=float,default=.15)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.epochs<2 or not 0<a.rate<10 or a.period_seconds<=1:
        p.error('Invalid reference settings')
    records=[run(seed,period_seconds=a.period_seconds,epochs=a.epochs,
                 rate=a.rate) for seed in a.seeds]
    result=dict(kind='original_ProcessorSharing_KKT_parity_not_new_DST_training',
                records=records,full_32node_7200s_DST_training_accepted=False)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(seeds=a.seeds,episodes=a.epochs,
                 period_seconds=a.period_seconds,receipts=[len(x['steps']) for x in records]),indent=2))

if __name__=='__main__':main()
