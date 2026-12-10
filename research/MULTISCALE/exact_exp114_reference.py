"""EXP112 lifecycle + EXP114 resources: ONE 2h-native-exact reference clock.

Correctness/profiling ONLY. Does not use fluid Reward, does not train D/S/T
and does not implicitly treat 24 seconds as 7200 seconds. A 24s smoke is
explicitly labelled as truncated physical time, not as an actual 2h window.
"""
from __future__ import annotations
import argparse
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from edge_joint.multiscale.exact_stream import streaming_simulator_type
from edge_joint.multiscale.exact_macro import ExactMacroRunner


def run(*, seed:int, periods:int, duration:float, max_active:int, max_events:int,
        root:Path, timing:str='keep', physics:str='original'):
    from scripts.prepare_joint_inputs import prepare
    from scripts.train_paired_joint import configure
    from scripts.exp115_train import make_case
    from edge_joint import matched_service as native
    from edge_joint.adaptive_physics import PeriodSimulator,switch_cost
    from research.D_LEARNED.policy import install,decode_scores
    from research.S_LEARNED.joint import enable_outcome
    prepare()
    configure(root/'private')
    candidate=native.read('runs/results/EXP112/protocol.json')['candidate']
    learner=native.Learners(seed)
    install(learner)
    enable_outcome(learner,cold_start=True,cold_sampling='resident-count')
    # Registered EXP112 long demand plan with 168 macro periods.
    case=make_case(seed,'T',0,168)
    env=native.world(case,candidate)
    env.w.t=0.
    with torch.no_grad():
        initial=decode_scores(env,learner.d(env).detach().numpy()).matrix
    sim_cls=streaming_simulator_type(PeriodSimulator)
    scheduler=learner.s.scheduler(np.random.default_rng(seed+1),0.)
    sim=sim_cls(env,initial,scheduler,1,learner.s.version,False,
                max_active=max_active,max_events_per_window=max_events,
                max_heap=max(2000,4*max_active))
    if physics=='continuous-kkt':
        from edge_joint.multiscale.virtual_kkt import convert_empty_native_resources
        convert_empty_native_resources(sim)
    elif physics!='original':
        raise ValueError('Unknown physically versioned KKT engine')
    sim.scheduler_observation=getattr(learner.s,'observe_dispatch',None)
    runner=ExactMacroRunner(sim,period_seconds=duration,tail_seconds=env.tail,
               delay_weight=env.cost['delay_weight'],
               failure_penalty_seconds=env.failure_penalty,
               micro_seconds=min(duration,24.))
    rows=[]
    t0=perf_counter()
    for k in range(periods):
        # For a full 7200s run, this interval is truly 7200 native seconds.
        # No skipping or scaled/rate-weighted phantom arrivals occurs here.
        start=k*duration
        end=start+duration
        rng=np.random.default_rng(native.key(seed,'exactmacro',k,'arrival'))
        arrivals=env.w.arrivals(start,end,rng)
        layout=initial if timing=='keep' else None
        step=runner.advance(arrivals,layout=layout,
              initial_switching_cost=(switch_cost(env,np.zeros_like(initial),initial) if k==0 else 0.),
              scheduler=learner.s.scheduler(np.random.default_rng(seed+k+1),0.),
              policy_version=learner.s.version,
              advance_world=env.w.advance)
        rows.append(dict(gs=k,time_end=step.time_end,arrivals=step.arrivals,
             active=step.active,completed=step.cumulative_completed,
             backlog_retained_in_original_native=True,
             settled=[asdict(r) for r in step.scored_from_previous],
             wall_seconds=perf_counter()-t0))
    terminal=runner.complete_last_cohort(terminal_no_new_demand=True)
    report=dict(kind='EXP112_114_original_native_exact_reference',
        seed=seed,physical_macro_seconds=duration,periods=periods,
        physical_model=physics,
        actual_7200s=(duration==7200.),
        training=False,optimized_D_S_T=False,source='real_event_KKT_no_fluid',
        nonterminal_queue_retained=True,records=rows,
        terminal_settled=[asdict(r) for r in terminal],
        total_wall_seconds=perf_counter()-t0,final=runner.report())
    return report


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,default=20261113)
    p.add_argument('--periods',type=int,default=2)
    p.add_argument('--seconds-per-period',type=float,default=24.)
    p.add_argument('--max-active',type=int,default=10000)
    p.add_argument('--max-events',type=int,default=2000000)
    p.add_argument('--timing',choices=('keep',),default='keep')
    p.add_argument('--physics',choices=('original','continuous-kkt'),default='original')
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.periods<2 or not 8<a.seconds_per_period<=7200:
        p.error('Need at least 2 periods and an explicit real time between 8 and 7200 seconds')
    result=run(seed=a.seed,periods=a.periods,duration=a.seconds_per_period,
               max_active=a.max_active,max_events=a.max_events,
               root=a.output.parent,timing=a.timing,physics=a.physics)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(kind=result['kind'],seconds=result['physical_macro_seconds'],
       periods=result['periods'],wall=result['total_wall_seconds'],
       completed=result['final']['physical']['completed']),indent=2))

if __name__=='__main__':main()
