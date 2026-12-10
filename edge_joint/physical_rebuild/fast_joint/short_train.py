"""Experimental two-seed short D/S/T train. No P9 exact-reward spoofing."""
from __future__ import annotations
import argparse
from copy import deepcopy
import json
from pathlib import Path
import time
import traceback
import numpy as np
import torch

from edge_d.world import make_world,stable_seed
from edge_d.user_lifecycle import UserPlan
from edge_d._engine.edge_rl.model import Arrival
from edge_d._engine.edge_rl.replay import SReplay
from edge_joint.adaptive_physics import capacity_ok,switch_cost,footprint
from edge_joint.physical_rebuild.fast_guarded_macro import assess_risk,summarize_samples,macro_state
from edge_joint.physical_rebuild.macro_preflight import inspect_full_tape
from edge_joint.physical_rebuild.macro_d_bridge import d_observation_from_closed_macro
from edge_joint.physical_rebuild.p7_stages import OnlineStageStreamingSimulator
from edge_joint.physical_rebuild.p4_streaming import RequestIndex
from research.SIM_V1_VALIDATION.run import configure
from research.FAST_6X40_VALIDATE.compare import windows
from edge_s.agent import SchedulingAgent
from .fast_credit import FastDTCredit,CREDIT,t_observation

ROOT=Path(__file__).resolve().parents[3]

def setup(seed,split='train'):
    zeros=dict(regime_evolution=False,seasonal_evolution=False,
       global_initial_sd=0.,region_initial_sd=0.,service_initial_sd=0.,
       global_sd=0.,region_sd=0.,service_sd=0.)
    env=make_world(seed,0,split,configure=lambda c:configure(c,scaled=False),
                   demand_overrides=zeros)
    env.c.cpu_allocator='kkt'
    settings=json.loads((ROOT/'configs/exp112_lifecycle.json').read_text())
    plan=UserPlan.generate(settings,stable_seed('fast-DST-pop',seed,split),
                           'fluctuate',env.w.regions)
    env.w.user_plan=plan
    env.w.c.user_rate=settings['reference_rate_per_second']/settings['reference_users']
    sync(env,1)
    return env

def sync(env,period):
    plan=env.w.user_plan
    ids=plan.active[period-1]
    env.w.plan_period=period
    env.w.user_counts=plan.counts[period-1].copy()
    env.w.user_access=plan.access.copy()
    env.w.user_group=plan.group.copy()
    env.w.users_by_access=[ids[plan.access[ids]==n] for n in range(32)]
    env.w.reveal()
    assert 2500<=env.w.user_counts.sum()<=4500
    assert len(ids)==sum(map(len,env.w.users_by_access))

def traffic(env,p,seed):
    if env.w.plan_period!=p+1 or abs(env.w.t-p*7200)>1e-8:
        raise RuntimeError('Exogenous GS clock broken')
    x=env.w.arrivals(7200*p,7200*(p+1),
        np.random.default_rng(stable_seed('fast-DST-tape',seed,p)))
    uid=env.w.user_plan.uid
    return [Arrival(q.time,uid[q.user],q.access,q.service) for q in x]

def simulate_short(env,matrix,agent,tape,p,seed):
    from edge_joint.physical_rebuild.p5_surrogate import _times
    clock=_times(tape)
    result=[];transitions=[]
    for wi,w in enumerate(windows(p,stable_seed('fast-DST-window',seed))):
        a,b=float(w['start']),float(w['end'])
        start=a-24.;end=b+1.5001
        left=int(np.searchsorted(clock,start,side='left'))
        right=int(np.searchsorted(clock,end,side='left'))
        local=deepcopy(env);local.w.t=start
        sim=OnlineStageStreamingSimulator(local,matrix,
            agent.scheduler(np.random.default_rng(stable_seed('fast-DST-S',seed,p,wi)),.15),
            0,agent.version,False,request_timeout_seconds=1.5,
            observe_placement=True,stage_capacity=128,
            stage_seed=stable_seed('fast-DST-stage',seed,p,wi))
        sim.now=start;sim.start=start;sim.activity_last=start;sim.cohort_last=start
        for res in sim.resources:res.last=start
        sim.requests=RequestIndex(next_id=left,archived_count=left)
        sim.physical_completions=left
        sim.collection_step=p
        sim.add_arrivals(tape[left:right]);sim.run_until(end)
        scores=[];fails=0
        for job in sim.requests:
            if a<=job.arrival.time<b:
                if job.lifecycle_status=='COMPLETED':
                    scores.append(float(job.finish-job.arrival.time))
                elif job.lifecycle_status=='TIMED_OUT':
                    scores.append(float(job.deadline-job.arrival.time+env.failure_penalty))
                    fails+=1
                else:raise RuntimeError('Short-window score not terminated')
        if not scores:raise RuntimeError('No requests scored in one full band')
        chosen,_receipt=sim.drain_stage_samples()
        transitions.extend(chosen)
        result.append(dict(stratum=wi,kind='short_real_stage_events',
            n=len(scores),failed=fails,delay_sum=float(sum(scores)),
            mean_delay=float(np.mean(scores)),max_delay=max(scores),
            delays=scores,start=a,end=b))
    return result,transitions

def run(seed,gs,out,*,diagnostic_unvalidated_credit=False):
    torch.set_num_threads(1)
    env=setup(seed)
    s=SchedulingAgent(seed)
    s.config.cpu_allocator='kkt'
    replay=SReplay(8192,1000000)
    dt=FastDTCredit(seed)
    current=np.zeros((28,32),bool)
    previous=None;changed=0;seen=0
    env.old=current.copy()
    d_input=dt.d.features(env)
    history=[]
    out.mkdir(parents=True,exist_ok=True)
    begin=time.perf_counter()
    for p in range(gs):
        tick=time.perf_counter()
        env.old=current.copy()
        proposed=None
        if p==0 or p>=4:
            nextmat,proposed=dt.propose(env,d_input,p)
        else:nextmat=current.copy()
        tobs=t_observation(env,previous,current,nextmat,p,changed)
        dt.start(tobs,p)
        action=1 if p==0 else dt.choose(tobs,p)
        if action and proposed is None:raise RuntimeError('Unregistered D proposal')
        executable=nextmat if action else current
        if not capacity_ok(executable,env.spec,env.capacity):
            raise RuntimeError('D/S matrix illegal')
        tape=traffic(env,p,seed)
        selected=windows(p,stable_seed('fast-DST-window',seed))
        exogenous=inspect_full_tape(env,executable,tape,
            period=p,score_windows=selected,scheduler_mode='learned_dynamic_policy')
        dangerous={k:v for k,v in exogenous['reasons'].items()
                   if k!='UNVERIFIED_STATEFUL_OR_LEARNED_S_POLICY'}
        if dangerous and not diagnostic_unvalidated_credit:
            raise RuntimeError('FULL_REQUIRED: unsampled exogenous load '+str(dangerous))
        rows,stages=simulate_short(env,executable,s,tape,p,seed)
        risk=assess_risk(rows)
        if risk['high_risk'] and not diagnostic_unvalidated_credit:
            raise RuntimeError('FULL_REQUIRED: sampled timeout/tail '+str(risk['reason']))
        estimate=summarize_samples(rows)
        holding=env.cost['holding_weight']*footprint(env,executable)
        switching=switch_cost(env,current,executable) if p else switch_cost(
            env,np.zeros_like(executable),executable)
        reward=-env.cost['delay_weight']*estimate['mean_e2e_ms']/1000.-holding-switching
        # Keep the observed macro demand.  Under learned S, 24s and 48s
        # empty-start queue replays disagreed in real CI.  A fast D/T learner
        # must not invent a zero queue or claim an exact P4 successor.
        from edge_joint.physical_rebuild.fast_guarded_macro import macro_demand
        from hashlib import sha256
        demand=macro_demand(env,tape)
        prior=None if previous is None else np.asarray(
            previous['demand']['region_service_rate'],dtype=float)
        regional=np.asarray(demand['region_service_rate'],dtype=float)
        closed=dict(schema='FAST_MACRO_STATE_V1',period=p,
            end_seconds=float((p+1)*7200),demand=demand,
            region_service_drift=None if prior is None else (regional-prior).tolist(),
            layout_sha256=sha256(executable.tobytes()).hexdigest(),
            queue=dict(status='NOT_OBSERVED',
                       reason='learned-S queue state not physically certified'),
            can_restore_original_p4_checkpoint=False,
            formal_D_T_training_authorized=False)
        # Even high-risk short windows contain real failure stage samples.
        # The diagnostic flag permits an UNVALIDATED statistical D/T credit,
        # but never a production-authorized or P8-exact credit.
        replay.add(stages)
        s_loss=None
        if len(replay)>=64:
            mini=replay.sample(64,p,np.random.default_rng(
                stable_seed('fast-DST-batch',seed,p)))
            s_loss=float(s.update(mini)['s_loss'])
            s.version+=1
        dt.finish(p,tobs,action,reward,CREDIT,proposed,bool(action))
        if not np.array_equal(current,executable):changed=p
        current=executable.copy()
        previous=closed;seen+=len(tape)
        history.append(dict(gs=p+1,physical_seconds=7200*(p+1),
           active_users=int(env.w.user_counts.sum()),
           requests=len(tape),stages_sampled=len(stages),
           reward_raw_estimate=float(reward),
           mean_e2e_ms_estimate=float(estimate['mean_e2e_ms']),
           p99_seconds_estimate=float(estimate['p99_seconds']),
           timed_out_fraction_estimate=float(estimate['timeout_fraction']),
           holding_cost=float(holding),switch_cost=float(switching),
           action='BOOTSTRAP' if p==0 else 'REDEPLOY' if action else 'KEEP',
           replicas=int(current.sum()),s_loss=s_loss,
           D_optimizer_steps=dt.updates['D'],S_optimizer_steps=s.updates,
           T_optimizer_steps=dt.updates['T'],
           queue_provenance=closed['queue']['status'],
           queue_observation_valid=False,
           learned_S_not_independently_calibrated=True,
           diagnostic_unvalidated_credit=bool(diagnostic_unvalidated_credit),
           sampled_high_risk=bool(risk['high_risk']),
           sampled_risk_reasons=risk['reason'],
           unsampled_exogenous_flags=dangerous,
           estimated_reward_is_not_P4_truth=True,
           elapsed_wall_seconds=time.perf_counter()-tick))
        (out/'raw_windows.jsonl').write_text(
            '\n'.join(json.dumps(row,ensure_ascii=False) for row in history)+'\n')
        print('FAST_DST_STEP '+json.dumps(dict(seed=seed,**history[-1])),flush=True)
        if p+1<gs:
            env.w.advance();sync(env,p+2)
            env.old=current.copy()
            d_input=d_observation_from_closed_macro(env,closed,
                         current_layout=current)['feature_tensor']
    result=dict(seed=seed,gs=gs,total_wall_seconds=time.perf_counter()-begin,
        updates=dict(D=dt.updates['D'],S=s.updates,T=dt.updates['T']),
        reward=[z['reward_raw_estimate'] for z in history],
        e2e_ms=[z['mean_e2e_ms_estimate'] for z in history],
        reward_provenance=CREDIT,
        training_kind='EXPERIMENTAL_UNCALIBRATED_LEARNED_S_FAST_MACRO',
        diagnostic_unvalidated_credit=bool(diagnostic_unvalidated_credit),
        unsafe_statistical_credit_periods=sum(bool(x['sampled_high_risk']) or
            bool(x['unsampled_exogenous_flags']) for x in history),
        exact_training=False,convergence_proven=False)
    (out/'summary.json').write_text(json.dumps(result,indent=2))
    if not all(v>0 for v in result['updates'].values()):
        raise RuntimeError('A real optimizer path had zero updates: '+str(result['updates']))
    print('FAST_DST_SEED '+json.dumps(result),flush=True)
    return result

def main():
    a=argparse.ArgumentParser()
    a.add_argument('--output',required=True,type=Path)
    a.add_argument('--seeds',type=int,nargs='+',default=[13,17])
    a.add_argument('--gs',type=int,default=8)
    a.add_argument('--diagnostic-unvalidated-credit',action='store_true',
        help='ONLY for engineering gradient smoke; full-risk GS estimated reward is NOT reliable')
    args=a.parse_args()
    if not (8<=args.gs<=16):raise ValueError('Only 8-16 GS short training')
    args.output.mkdir(parents=True,exist_ok=True)
    for seed in args.seeds:
        try:run(seed,args.gs,args.output/f'seed{seed}',
            diagnostic_unvalidated_credit=args.diagnostic_unvalidated_credit)
        except BaseException:
            (args.output/f'seed{seed}_FAILED.txt').write_text(traceback.format_exc())
            raise

if __name__=='__main__':main()
