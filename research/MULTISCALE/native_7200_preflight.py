"""Bounded, genuinely 7200-second EXP112/114 original-KKT cost probe.

The request stream is generated in disjoint deterministic 24-second Poisson
increments, with the *existing* lifecycle user's physical demand parameters.
No pseudo-7200 mapping, reward interpolation, actor training, or queue reset.
If time/memory/event budgets are exceeded the partial physical clock is
reported as a FAILED/INCOMPLETE sample, never as a 7200s reward.
"""
from __future__ import annotations
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import resource
from time import perf_counter
import numpy as np
import torch

from edge_joint.multiscale.exact_macro import ExactMacroRunner
from edge_joint.multiscale.exact_stream import streaming_simulator_type, PhysicalBudgetExceeded


def rss_mib():
    value=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Linux GitHub runners report KiB; macOS uses bytes.
    import sys
    return float(value / (1024 if sys.platform!='darwin' else 1024**2))


def periodic_budget_check(*, started, now, events, active, max_wall_seconds,
                          max_active, max_events_total):
    wall=perf_counter()-started
    if wall>max_wall_seconds:
        raise PhysicalBudgetExceeded(f'wall-clock budget exceeded at native time {now:.3f}s, {wall:.2f}s elapsed')
    if events>max_events_total:
        raise PhysicalBudgetExceeded('total original physical event budget exceeded')
    if active>max_active:
        raise PhysicalBudgetExceeded('active original Request/Job budget exceeded')
    return wall


def run(seed:int, *, periods:int=1, max_wall_seconds:float=100.,
        chunk_seconds:float=24.,max_active:int=100_000,
        max_events_total:int=10_000_000, root:Path=Path('runs/results/MULTISCALE_STAGE7')):
    from scripts.prepare_joint_inputs import prepare
    from scripts.train_paired_joint import configure
    from scripts.exp115_train import make_case
    from edge_joint import matched_service as native
    from edge_joint.adaptive_physics import PeriodSimulator, switch_cost
    from research.D_LEARNED.policy import install, decode_scores
    from edge_d.user_lifecycle import LifecycleDemandWorld
    from research.S_LEARNED.joint import enable_outcome

    if not (1<=periods<=2 and 0<max_wall_seconds and 0<chunk_seconds<=7200
            and max_active>0 and max_events_total>0):
        raise ValueError('Invalid registered resource preflight')
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    prepare()
    configure(root/f'seed{seed}'/'runtime')
    candidate=native.read('runs/results/EXP112/protocol.json')['candidate']
    learner=native.Learners(seed);install(learner)
    enable_outcome(learner,cold_start=True,cold_sampling='resident-count')
    case=make_case(seed,'T',0,168)
    env=native.world(case,candidate)
    env.w.t=0.
    with torch.no_grad():
        initial=decode_scores(env,learner.d(env).detach().numpy()).matrix
    factory=streaming_simulator_type(PeriodSimulator)
    sim=factory(env,initial,learner.s.scheduler(np.random.default_rng(seed),0.),1,
                learner.s.version,False,max_active=max_active,
                max_heap=max(1000,4*max_active),max_events_per_window=max_events_total)
    sim.scheduler_observation=getattr(learner.s,'observe_dispatch',None)
    exact=ExactMacroRunner(sim,period_seconds=7200.,tail_seconds=env.tail,
                delay_weight=env.cost['delay_weight'],
                failure_penalty_seconds=env.failure_penalty,
                micro_seconds=chunk_seconds)
    began=perf_counter();progress=[];all_counters=[]
    result=dict(kind='genuine_exp114_7200s_native_kkt_preflight',seed=int(seed),
        completed=False,actual_macro_seconds=7200.,periods_requested=int(periods),
        physical_model=f'legacy_cpu_{sim.cpu_allocator}_and_wired_kkt_piecewise_between_events',
        training=False,new_multiscale_74T_training_verified=False,
        assumptions='Unmodified original KKT; independent disjoint seeded Poisson chunks; no fluid Reward',
        progress=progress,receipts=[])
    def arrival_source(start,end):
        gs=int(start//7200)
        sub=int(round((start-gs*7200)/chunk_seconds))
        periodic_budget_check(started=began,now=sim.now,events=sim.events,
            active=sim.active_requests,max_wall_seconds=max_wall_seconds,
            max_active=max_active,max_events_total=max_events_total)
        progress.append(dict(gs=gs,physical_time=sim.now,wall_seconds=perf_counter()-began,
            events=sim.events,active=sim.active_requests,retained=len(sim.requests),rss_peak_mib=rss_mib()))
        # Bypass the 24s legacy PairedDemand override, which resets its RNG on
        # each call. The unmodified LifecycleDemandWorld generator generates
        # the same physical non-homogeneous Poisson *law* with fresh independent
        # increments; keys are fixed before actions and shared across arms.
        rng=np.random.default_rng(native.key(seed,'multiscale7','external',gs,sub))
        return LifecycleDemandWorld.arrivals(env.w,start,end,rng)
    try:
        for gs in range(periods):
            sim.scheduler=learner.s.scheduler(np.random.default_rng(native.key(seed,'multiscale7','S',gs)),0.)
            step=exact.advance(arrival_source=arrival_source,layout=initial,
                policy_version=learner.s.version,
                initial_switching_cost=switch_cost(env,np.zeros_like(initial),initial) if gs==0 else 0.,
                advance_world=env.w.advance)
            result['receipts'].extend(asdict(v) for v in step.scored_from_previous)
            all_counters.append(dict(gs=gs,physical_time=float(step.time_end),
                arrivals=step.arrivals,active=step.active,events=sim.events,
                completed=step.cumulative_completed,wall_seconds=perf_counter()-began,rss_peak_mib=rss_mib()))
        last=exact.complete_last_cohort(terminal_no_new_demand=True)
        result['receipts'].extend(asdict(v) for v in last)
        result['completed']=len(result['receipts'])==periods and exact.report()['complete_decision_epochs']==periods
        result['exact_report']=exact.report()
    except (PhysicalBudgetExceeded,MemoryError,RuntimeError,ValueError,ArithmeticError) as e:
        result.update(completed=False,error_type=type(e).__name__,error=str(e),
                      **{'no_valid_full_7200s_reward':True})
    result.update(period_counters=all_counters,wall_seconds=perf_counter()-began,
                  rss_peak_mib=rss_mib(),physics_seconds_completed=float(sim.now))
    path=root/f'preflight_{seed}.json'
    path.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,default=20261113)
    p.add_argument('--periods',type=int,default=1)
    p.add_argument('--max-wall-seconds',type=float,default=100.)
    p.add_argument('--chunk-seconds',type=float,default=24.)
    p.add_argument('--max-active',type=int,default=100_000)
    p.add_argument('--max-events',type=int,default=10_000_000)
    p.add_argument('--root',type=Path,required=True)
    a=p.parse_args()
    v=run(a.seed,periods=a.periods,max_wall_seconds=a.max_wall_seconds,
          chunk_seconds=a.chunk_seconds,max_active=a.max_active,
          max_events_total=a.max_events,root=a.root)
    print(json.dumps({k:v[k] for k in ('completed','physics_seconds_completed','wall_seconds','rss_peak_mib')},indent=2))
    if not v['completed']:
        raise SystemExit(2)

if __name__=='__main__':main()
