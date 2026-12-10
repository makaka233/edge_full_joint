"""Original-event probes on the EXP112/114 environment, with explicit macro gaps.

An exact KKT/Finish-PF simulation is run only for the observed 24s samples.
Missing 7200s intervals are *not* executed, nor silently asserted empty.
A fail-closed gate defines the sampled-training subset. Full-macro accuracy
must be independently validated against full-clock exact reference cases.
"""
from __future__ import annotations
from dataclasses import asdict, replace
from hashlib import sha256
import math
import numpy as np

from edge_joint.multiscale.representative import NativeProbe,RegenerativeGate


def deterministic_trace(arrivals):
    h=sha256()
    for a in arrivals:
        h.update(f'{a.time:.12f}:{a.access}:{a.service}:{a.user}\n'.encode())
    return h.hexdigest()


def run_probe(env, layout, scheduler, *, gs: int, index: int, start: float,
              seconds: float, seed: int, policy_version: int,
              record_s: bool=True):
    from edge_joint.adaptive_physics import PeriodSimulator
    from edge_d.user_lifecycle import LifecycleDemandWorld
    from edge_joint.adaptive_training import request_metrics
    from edge_joint.matched_service import key
    if seconds<=0 or not math.isfinite(start):raise ValueError('Bad physical probe time')
    env.w.t=float(start)
    sim=PeriodSimulator(env,layout,scheduler,gs+1,policy_version,record_s,
                        observe_placement=True)
    sim.scheduler_observation=getattr(scheduler,'observe_dispatch',None)
    # Do not call PairedDemand.arrivals, which reinitializes the same RNG for
    # every invocation. All independent increments are named by time stratum.
    sub=int(round((start-gs*7200.)/seconds))
    random_key=key(seed,'REPRESENTATIVE-V1','arrival',gs,sub)
    arrivals=LifecycleDemandWorld.arrivals(env.w,start,start+seconds,
                                         np.random.default_rng(random_key))
    sim.add_arrivals(arrivals)
    sim.run_until(start+seconds)
    sim.verify()
    busy=[]
    for group in (sim.cpu,sim.wired,sim.wireless):
        busy.append(max((r.served/(r.capacity*seconds) for r in group),default=0.))
    sim.run_until(start+seconds+env.tail)
    sim.verify()
    request_stats=request_metrics(sim.requests,start+seconds+env.tail,env.failure_penalty)
    probe=NativeProbe(start,float(seconds),len(arrivals),request_stats['completed'],
          len(request_stats['censored']),sim.active_requests,
          request_stats['e2e_penalized'],request_stats['p99'],
          *(min(1.,float(x)) for x in busy),
          deterministic_trace(arrivals)+f':{gs}:{index}',True,int(policy_version))
    offered=[float(r.submitted/seconds) for r in sim.resources]
    capacities=[float(r.capacity) for r in sim.resources]
    return probe, list(sim.transitions), dict(
        offered_work_per_second=offered,resource_capacities=capacities,
        arrived=len(arrivals),completed=request_stats['completed'],
        p99=request_stats['p99'],penalized=request_stats['e2e_penalized'],
        censored=len(request_stats['censored']),
        residual=sim.active_requests,events=sim.events,
        action_count=sim.decisions,physical_time_end=sim.now)


def evaluate_epoch(env,layout,s,gate:RegenerativeGate,*,seed,gs,
                   holding,switching,epsilon=.10,record_s=True,
                   workload_ledger=None):
    from edge_joint.matched_service import key
    if not isinstance(gate,RegenerativeGate):raise TypeError('Missing risk acceptance gate')
    clock=gs*gate.horizon
    samples=[];facts=[];records=[]
    for index,start in enumerate(gate.plan(clock,key(seed,'stage8','strata',gs))):
        policy_rng=np.random.default_rng(key(seed,'stage8','S',gs,index))
        chooser=s.scheduler(policy_rng,epsilon)
        # Function reference itself has no bound observe_dispatch. The caller
        # attaches the native S observer to the proxy sim via the optional
        # selected attribute, as usual in the original simulation.
        if hasattr(s,'observe_dispatch'):
            chooser.observe_dispatch=s.observe_dispatch
        probe,transitions,stats=run_probe(env,layout,chooser,gs=gs,index=index,start=start,
                 seconds=gate.micro_seconds,seed=seed,policy_version=s.version,
                 record_s=record_s)
        samples.append(probe)
        facts.extend(transitions)
        records.append(dict(index=index,**asdict(probe),**stats))
        if len(samples)>=gate.minimum:
            outcome=gate.evaluate(samples,start=clock,holding_cost=holding,
                     switching_cost=switching,delay_weight=env.cost['delay_weight'],
                     record_rejection=False)
            if outcome.status=='sampled_eligible' or 'nonregenerative_queue' in outcome.reason or \
                  'near_capacity_resource' in outcome.reason:
                break
    # Evaluate exactly once per GS for rejection bookkeeping. Provisional
    # evaluations above must not count as independently rejected periods.
    outcome=gate.evaluate(samples,start=clock,holding_cost=holding,
                   switching_cost=switching,delay_weight=env.cost['delay_weight'])
    if workload_ledger is not None:
        snap=workload_ledger.advance(np.asarray([r['offered_work_per_second'] for r in records]))
        for r in records:
            r['cross_gs_workload_risk']=snap.flagged
            r['cross_gs_max_predicted_work_seconds']=snap.max_predicted_outstanding_seconds
        if snap.flagged and outcome.sampled_reward is not None:
            # The auxiliary workload projection may veto a label. It NEVER
            # constructs a latency or reward from aggregate queue area.
            outcome=replace(outcome,status='abstain',reason='cross_GS_workload_risk',sampled_reward=None)
            gate.rejected_periods+=1
            gate.total_rejected+=1
    return outcome, facts,records
