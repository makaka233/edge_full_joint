"""One *factual* original-physical trajectory driving D/S/74-D-T optimizers.

The default 7200s mode is a true physical day/hour clock; it intentionally
stops on a wall-clock or event limit. A 24s/GS option is provided ONLY to
check optimizer wiring and must never be reported as 2h physical learning.
This is an integration/research smoke, not a convergence-certified algorithm.
"""
from __future__ import annotations
from dataclasses import asdict
import argparse
import json
from pathlib import Path
from time import perf_counter
import numpy as np
import torch

from edge_joint.multiscale.exact_stream import streaming_simulator_type, PhysicalBudgetExceeded
from edge_joint.multiscale.exact_macro import ExactMacroRunner
from edge_joint.multiscale.exact_learning import ExecutedDeploymentCredit,calibrated_t_scales,native_t_transition
from edge_joint.multiscale.factual_credit import FactualCreditCollector
from edge_joint.multiscale.native_checkpoint import layout_digest
from edge_joint.multiscale.protocol import ValidationError
from research.MULTISCALE.native_7200_preflight import periodic_budget_check, rss_mib


def original_74_observation(env, sim, candidate, ctx, gs, horizon, last_cohort):
    """Original 74 feature *shape* and causal inputs, with corrected true clock.

    Unlike the old 24s observation path, the previous request count and age
    come from the uninterrupted original cohort ledger rather than trying to
    index a compacted request list using micro-time windows.
    """
    from scripts.exp084_run import features, slog
    from scripts.exp085_run import compact as compact48
    env.old=sim.deployment.copy()
    env.w.t=float(sim.now)
    demand=env.w.node_demand()
    if ctx['previous'] is None:
        ctx['previous']=demand.copy()
    if ctx['anchor'] is None:
        ctx['anchor']=demand.copy()
    raw,audit=features(env,sim,demand,candidate,ctx,gs+1)
    previous=[0.,0.,0.] if last_cohort is None else [
        float(last_cohort.arrivals),
        float(last_cohort.arrivals-last_cohort.completed_by_deadline),
        float(sum(last_cohort.penalized_delays))]
    macro_time=float(env.w.macro_time)
    phase=2*np.pi*macro_time/86400.
    plan=env.w.user_plan.summary(env.w.plan_period)
    x=np.r_[compact48(raw),np.sin(phase),np.cos(phase),slog(previous),
             plan,float(horizon-gs-1)/max(1,horizon-1)].astype(np.float32)
    if x.shape!=(74,) or not np.isfinite(x).all():
        raise ValidationError(f'Incorrect original timing observation shape {x.shape}')
    return x.tolist(),audit,demand


def run(*, seed:int, periods:int, period_seconds:float,
        root:Path,max_wall_seconds:float=300.,max_active:int=100_000,
        chunk_seconds:float=24.,s_updates_per_gs:int=8,
        t_updates_per_block:int=2):
    from scripts.prepare_joint_inputs import prepare
    from scripts.train_paired_joint import configure
    from scripts.exp115_train import make_case
    from edge_joint import matched_service as native
    from edge_joint.adaptive_physics import PeriodSimulator, switch_cost
    from edge_d.user_lifecycle import LifecycleDemandWorld
    from research.D_LEARNED.policy import install,decode_scores

    if not (2<=periods<=16 and period_seconds in (24.,7200.) and chunk_seconds>0 and
            period_seconds%chunk_seconds==0 and max_wall_seconds>0 and max_active>0):
        raise ValueError('Invalid explicitly labeled joint integration experiment')
    if s_updates_per_gs<0 or t_updates_per_block<0:
        raise ValueError('Invalid optimizer budgets')
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    prepare()
    configure(root/'private'/str(seed))
    candidate=native.read('runs/results/EXP112/protocol.json')['candidate']
    L=native.Learners(seed)
    install(L)   # ACTUAL original random-parameter 28x32 network
    # Use original DDQN, which accepts direct factual stage-transition replay.
    if hasattr(L.s,'update_from_interventions'):
        raise ValidationError('Outcome-ranker requires its own intervention data; do not feed DDQN stage replay')
    case=make_case(seed,'T',0,168)
    env=native.world(case,candidate)
    env.w.t=0.
    rng=np.random.default_rng(native.key(seed,'STAGE7','DGaussian'))
    ds_rng=np.random.default_rng(native.key(seed,'STAGE7','SReplay'))
    sigma=float(L.cfg.sigma)
    initial_mean=L.d(env)
    first_draw=initial_mean.detach() + sigma*torch.as_tensor(rng.normal(size=initial_mean.shape),dtype=initial_mean.dtype)
    initial_logp=torch.distributions.Normal(initial_mean,sigma).log_prob(first_draw).sum()
    initial=decode_scores(env,first_draw.detach().numpy()).matrix
    sim_cls=streaming_simulator_type(PeriodSimulator)
    sim=sim_cls(env,initial,L.s.scheduler(np.random.default_rng(seed),.15),1,L.s.version,True,
                stream_training=True,track_dispatch=True,observe_placement=True,
                max_active=max_active,max_heap=max(2_000,max_active*4),
                max_buffered_transitions=100_000,max_events_per_window=5_000_000)
    sim.scheduler_observation=getattr(L.s,'observe_dispatch',None)
    sink_stats={'count':0,'calls':0}
    def sink(transitions,gs):
        if transitions:
            L.sreplay.add(transitions)
            sink_stats['count']+=len(transitions)
        sink_stats['calls']+=1
    runner=ExactMacroRunner(sim,period_seconds=period_seconds,tail_seconds=env.tail,
            delay_weight=env.cost['delay_weight'],failure_penalty_seconds=env.failure_penalty,
            micro_seconds=chunk_seconds,s_transition_sink=sink)
    factual=FactualCreditCollector(t_features=74)
    dcredit=ExecutedDeploymentCredit()
    began=perf_counter()
    reported=[];samples=[];pending_t=[];noop_t_commands=set();model_updates=[];last_r=None;ctx=dict(previous=None,anchor=None,changed=1,executed=1)
    version='';initial_digest=layout_digest(initial)
    report=dict(kind='direct_original_network_D_S_74T_one_factual_trajectory',seed=seed,
                periods_requested=periods,period_seconds=period_seconds,
                physical_time_is_7200_seconds_per_GS=(period_seconds==7200.),
                complete=False,converged=False,independent_holdout=False,
                physical_model=f'original_cpu_{sim.cpu_allocator}_and_wired_kkt_piecewise_between_events',
                periods=[],model_updates=model_updates,returns=reported)

    def arrival_source(start,end):
        gs=int((start+1e-7)//period_seconds)
        sub=int(round((start-gs*period_seconds)/chunk_seconds))
        periodic_budget_check(started=began,now=sim.now,events=sim.events,
                active=sim.active_requests,max_wall_seconds=max_wall_seconds,
                max_active=max_active,max_events_total=30_000_000)
        random_key=native.key(seed,'STAGE7','traffic',gs,sub)
        return LifecycleDemandWorld.arrivals(env.w,start,end,np.random.default_rng(random_key))

    try:
        for gs in range(periods):
            if gs%8==0:
                version=L.t.bind(dict(D='D_after_'+str(L.d_updates),
                    S='S_after_'+str(L.s.updates),execution='stage7_exact_native',
                    block=gs//8))
            env.w.t=float(sim.now)
            env.old=sim.deployment.copy()
            if gs == 0:
                proposed=initial
                logp=initial_logp
            else:
                with torch.enable_grad():
                    mean=L.d(env)
                    draw=mean.detach()+sigma*torch.as_tensor(rng.normal(size=mean.shape),dtype=mean.dtype)
                    logp=torch.distributions.Normal(mean,sigma).log_prob(draw).sum()
                proposed=decode_scores(env,draw.detach().numpy()).matrix
            old=layout_digest(sim.deployment);wanted=layout_digest(proposed)
            prior_bucket=runner.ledger.unsettled.get(gs-1)
            obs,observed,dem=original_74_observation(env,sim,proposed,ctx,gs,periods,prior_bucket)
            if gs==0:
                assert wanted==initial_digest
                # Bootstrap is the real initial sampled matrix.
                command=1;actual=1;proposed=initial;wanted=initial_digest
                logp=initial_logp
            else:
                command,_,_=L.t.act(obs,epsilon=.20)
                actual=1 if command==1 and wanted!=old else 0
                if command==1 and wanted==old:
                    noop_t_commands.add(gs)  # Preserve command for audit; NEVER relabel as T KEEP learning.
            executed=wanted if actual else old
            factual.choose(gs=gs,observation=obs,action=actual,
                          old_layout=old,proposed_layout=wanted if actual else wanted,
                          executed_layout=executed,version=version)
            dcredit.register(gs,executed=(gs==0 or actual==1),
                  executed_digest=executed,candidate_digest=executed if actual else wanted,
                  log_probability=logp if gs==0 or actual else None)
            sim.collection_step=gs+1;sim.window_index=gs
            sim.scheduler=L.s.scheduler(np.random.default_rng(native.key(seed,'STAGE7','S',gs)),.15)
            sim.version=L.s.version
            e=runner.advance(arrival_source=arrival_source,
                  layout=proposed if actual else None,
                  initial_switching_cost=switch_cost(env,np.zeros_like(initial),initial) if gs==0 else 0.,
                  scheduler=sim.scheduler,policy_version=L.s.version,
                  advance_world=env.w.advance if period_seconds==7200. else None)
            if e.deployment_digest!=executed:
                raise ValidationError('Original physical deployed matrix diverged from selected action')
            for r in e.scored_from_previous:
                dcredit.accept(r)
                x=factual.accept_settled(r)
                reported.append(asdict(r))
                if x.gs>0 and x.gs not in noop_t_commands:
                    pending_t.append((x,r))
            L.sreplay.prune(gs+1)
            s_used=0;s_losses=[]
            if len(L.sreplay)>=L.cfg.s_batch:
                for _ in range(s_updates_per_gs):
                    z=L.s.update(L.sreplay.sample(L.cfg.s_batch,gs+1,ds_rng))
                    s_used+=1;s_losses.append(float(z.get('s_loss',0.)))
                if s_used:L.s.version+=1
            ctx['previous']=dem.copy()
            if actual:
                ctx['anchor']=dem.copy();ctx['changed']=gs+1;ctx['executed']=gs+1
            samples.append(dict(gs=gs,action='BOOTSTRAP' if gs==0 else 'REDEPLOY' if actual else 'KEEP',
                  command=command,actual=actual,old=old,proposal=wanted,executed=executed,
                  native_time=e.time_end,arrivals=e.arrivals,completed=e.cumulative_completed,
                  active=e.active,s_real_stage_samples=e.collected_s_transitions,
                  s_optimizer_steps=s_used,s_loss=float(np.mean(s_losses)) if s_losses else None,
                  new_scored=len(e.scored_from_previous),wall_seconds=perf_counter()-began,rss_peak_mib=rss_mib()))
            if gs and (gs+1)%8==0:
                # Ordinary block boundary: final cohort reward is not due until
                # the next 8 seconds. Leave D/T state as pending, never invent it.
                model_updates.append(dict(gs=gs,kind='block_boundary',
                    D_updates=L.d_updates,T_updates=L.t.updates,pending_exact=gs not in dcredit.receipts))
        # True experiment terminal, not an artificial 8GS continuation break.
        final=runner.complete_last_cohort(terminal_no_new_demand=True)
        for r in final:
            dcredit.accept(r)
            x=factual.accept_settled(r,terminal=True)
            reported.append(asdict(r))
            if x.gs>0 and x.gs not in noop_t_commands:pending_t.append((x,r))
        if len(reported)!=periods:
            raise ValidationError('Not all original physical macro cohorts were scored')
        # The original D update requires actual sampled Gaussian logp and
        # measured physical Reward. A constant baseline is action-independent;
        # it is not a reward comparison against a fictional candidate.
        dresult=dcredit.update(L.d,L.dopt,cutoff=periods,baseline_reward=0.)
        if dresult['updated']: L.d_updates+=1
        # Calibrate T from observed physical costs BEFORE invoking its original
        # learning optimizer. Historical 74D T replay uses real cost/P totals.
        scales=calibrated_t_scales(dcredit.receipts.values())
        if L.t.updates==0:
            L.t.scales=scales
        t_added=0
        for x,r in pending_t:
            if x.policy_version!=L.t.current_version:
                # Do not silently relabel experience after a D/S version change.
                continue
            t=L.t
            t.add([native_t_transition(x,r,world=case['id'],periods=periods)])
            t_added+=1
        t_logs=[]
        if t_added:
            for _ in range(t_updates_per_block):
                t_logs.append(L.t.update())
        model_updates.append(dict(kind='terminal_original_optimizer_update',
                D=dresult,T_factual_added=t_added,T_optimizer_updates=len(t_logs),
                T_loss=[float(x['loss']) for x in t_logs],
                S_total=L.s.updates,D_total=L.d_updates,T_total=L.t.updates,
                D_action_credit=dcredit.dropped_unexecuted,
                excluded_noop_T_commands=len(noop_t_commands)))
        report.update(complete=True,physics=runner.report(),
                factual_credit=factual.counts(),T_model_feature_dim=74,
                native_network_counts=dict(D=L.d_updates,S=L.s.updates,T=L.t.updates))
    except (PhysicalBudgetExceeded,ValidationError,RuntimeError,MemoryError,ArithmeticError,ValueError) as e:
        report.update(complete=False,error_type=type(e).__name__,error=str(e),
                      partial_native_clock=sim.now,prefix_never_promoted=True)
    report.update(periods=samples,wall_seconds=perf_counter()-began,rss_peak_mib=rss_mib(),
                  native_events=sim.events,physical_seconds=float(sim.now),
                  s_real_stage_transitions=sink_stats['count'])
    out=root/f'native_joint_{seed}_{int(period_seconds)}s.json'
    out.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    return report


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,default=20261113)
    p.add_argument('--periods',type=int,default=8)
    p.add_argument('--period-seconds',type=float,choices=[24.,7200.],default=24.)
    p.add_argument('--chunk-seconds',type=float,default=24.)
    p.add_argument('--max-wall-seconds',type=float,default=500.)
    p.add_argument('--max-active',type=int,default=100_000)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    v=run(seed=a.seed,periods=a.periods,period_seconds=a.period_seconds,
          chunk_seconds=a.chunk_seconds,max_wall_seconds=a.max_wall_seconds,
          max_active=a.max_active,root=a.out)
    print(json.dumps({k:v.get(k) for k in ('complete','period_seconds','physical_seconds','wall_seconds','native_network_counts','error')},indent=2))
    if not v['complete']:raise SystemExit(2)

if __name__=='__main__':main()
