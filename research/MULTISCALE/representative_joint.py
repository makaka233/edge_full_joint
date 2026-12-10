"""Experimental 168/336-GS demand-macro training with native stratified probes.

IMPORTANT: a GS moves the *demand calendar* forward 7200 s; only sampled
24-second physical segments are executed. Training rewards are distinctly named
``reward_sampled``; ``reward_raw_full_7200`` is NEVER populated here.

This is conditional sampled semi-Markov training, NOT exact continuous 7200s
queue simulation. If any sampled segment shows saturation, censoring or poor
confidence, that GS receives NO D/T reward (fail closed).

The original D/S/74D T networks and their actual optimizers are used. Each
168-GS trajectory is a distinct lifecycle plan; no cross-reset reward splicing.
"""
from __future__ import annotations
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
import argparse
import hashlib
import json
import math
from time import perf_counter
import numpy as np
import torch

from edge_joint.multiscale.representative import RegenerativeGate,UncertainMacro
from edge_joint.multiscale.workload_risk import ResourceRiskLedger
from research.MULTISCALE.representative_native import evaluate_epoch
from research.MULTISCALE.native_exact_joint import original_74_observation
from edge_joint.multiscale.native_checkpoint import layout_digest


def deterministic_id(seed,trajectory,checkpoint):
    return hashlib.sha256(f'{seed}-{trajectory}-{checkpoint}-REPRESENTATIVE-V1'.encode()).hexdigest()[:20]


def write_jsonl(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a',encoding='utf-8') as f:
        f.write(json.dumps(obj,ensure_ascii=False,allow_nan=False,default=str)+'\n')


def sample_gaussian(d,env,rng,sigma,*,greedy=False):
    from research.D_LEARNED.policy import decode_scores
    mean=d(env)
    if greedy:
        draw=mean.detach()
        lp=None
    else:
        draw=mean.detach()+sigma*torch.as_tensor(rng.normal(size=mean.shape),dtype=mean.dtype)
        lp=torch.distributions.Normal(mean,sigma).log_prob(draw).sum()
    candidate=decode_scores(env,draw.detach().numpy()).matrix
    return candidate,lp


def make_empty_observation_sim(env,layout,s,gs):
    from edge_joint.adaptive_physics import PeriodSimulator
    t=env.w.t
    proxy=PeriodSimulator(env,layout,s.scheduler(np.random.default_rng(0),0.),gs+1,s.version,False,
                          observe_placement=True)
    if abs(proxy.now-t)>1e-6 or proxy.active_requests or proxy.requests:
        raise UncertainMacro('Only an explicitly empty proxy may be used as risk-free observation')
    return proxy


def make_t_transition(timing,prior,next_obs,*,world,terminal=False,periods=168):
    from edge_joint.versioned_timing import VersionedTransition
    if prior['action'] not in (0,1) or prior['obs'] is None or prior['sampled_reward'] is None:
        raise UncertainMacro('Missing trained timing action/physical sample')
    if len(prior['obs'])!=74 or len(next_obs)!=74 or not prior['version']:
        raise UncertainMacro('74D timing observation has incompatible shape/version')
    return VersionedTransition(obs=prior['obs'],action=prior['action'],
        next_obs=list(next_obs),terminated=bool(terminal),period=prior['local_gs']+1,
        h=max(0,periods-prior['local_gs']-1),
        cost=prior['holding_cost']+prior['switching_cost'],
        released_P=prior['mean_e2e']*prior['requests'],
        released_N=prior['requests'],
        released_legacy_delay_cost=prior['delay_weight']*prior['mean_e2e'],
        world=world,source='sampled_native_strata_not_exact_7200',
        age=prior['age_hours'],command_age=prior['command_age_hours'],
        collection_step=prior['global_gs']+1,ds_version=prior['version'])


def update_d_block(L,actions,rows,*,baseline,previous_ema,gamma=.99):
    """Only actually-installed D samples, with fully accepted hold periods."""
    if not actions:
        return dict(updated=False,reason='no_executed_D_matrix'),previous_ema
    ordered=sorted(actions,key=lambda x:x['gs'])
    losses=[];vals=[]
    for i,x in enumerate(ordered):
        stop=ordered[i+1]['gs'] if i+1<len(ordered) else rows[-1]['gs']+1
        owned=[r for r in rows if x['gs']<=r['gs']<stop]
        if not owned or any(r['reward_sampled'] is None for r in owned):
            continue
        if owned[0]['executed_layout']!=x['layout']:
            raise UncertainMacro('D sampled action and executed native deployment differ')
        # The sum-of-discounted-values is a sampled-horizon objective; never
        # claim this is a full 7200s exact return.
        v=sum(gamma**j*r['reward_sampled'] for j,r in enumerate(owned))/sum(gamma**j for j in range(len(owned)))
        vals.append(v)
        losses.append(-x['logp']*(v-baseline))
    if not losses:
        return dict(updated=False,reason='no_fully_gated_executed_D_trajectory'),previous_ema
    loss=torch.stack(losses).mean()
    L.dopt.zero_grad(set_to_none=True)
    loss.backward()
    grad=torch.nn.utils.clip_grad_norm_(L.d.parameters(),5.,error_if_nonfinite=True)
    if float(grad)<=1e-10:
        return dict(updated=False,reason='zero_physical_sample_advantage',
                    sampled_holds=len(losses),grad=float(grad)),previous_ema
    L.dopt.step();L.d_updates+=1
    current=float(np.mean(vals))
    ema=current if previous_ema is None else .9*previous_ema+.1*current
    return dict(updated=True,source='sampled_native_executed_D_only',sampled_holds=len(losses),
                score=current,loss=float(loss.detach()),grad=float(grad)),ema


def _freeze_snapshot(L,out,gs):
    out.parent.mkdir(parents=True,exist_ok=True)
    torch.save(dict(gs=gs,seed=L.seed,kind='inference_only_sampled_objective',
        D=L.d.state_dict(),S=L.s.online.state_dict(),T=L.t.online.state_dict()),out)


def evaluate_frozen(L,seed,root,*,checkpoint,length,max_util,max_ci,
                    timing_mode:str='learned', deployment_mode:str='current'):
    """Fresh holdout population. Frozen networks; no optimizer/replay writes.

    The reported scores are again sampled-strata estimates, not exact full
    7200s score. Different evaluations are independent physical trajectories.
    """
    from scripts.exp115_train import make_case
    from edge_joint import matched_service as native
    from edge_joint.adaptive_physics import footprint,switch_cost
    from research.D_LEARNED.policy import decode_scores
    if not 1<=length<=32 or timing_mode not in ('learned','always_keep') or deployment_mode not in ('current','initial'):
        raise ValueError('Holdout budget/mode out of range')
    case=make_case(seed,'test',2+(checkpoint//168),168)
    env=native.world(case,native.read('runs/results/EXP112/protocol.json')['candidate'])
    gate=RegenerativeGate(horizon=7200.,micro_seconds=24.,minimum=4,maximum=8,
                          max_utilization=max_util,max_ci_halfwidth_seconds=max_ci,
                          max_rejected_periods=length)
    name=deterministic_id(seed,10000+checkpoint,'eval-'+timing_mode+'-'+deployment_mode)
    scores=[];old=None;ctx=dict(previous=None,anchor=None,changed=1,executed=1)
    prev=None
    s_actions=L.s.actions
    capacities=np.r_[env.w.nodes[:,0],
        np.asarray([e[2] for e in env.w.directed],dtype=float),env.w.nodes[:,3]]
    workload_ledger=ResourceRiskLedger(capacities,horizon=7200.)
    preserved_d=None
    if deployment_mode=='initial':
        from copy import deepcopy
        preserved_d=deepcopy(L.d.state_dict())
        ck=torch.load(root/f'seed_{seed}_step0.pt',map_location='cpu',weights_only=True)
        L.d.load_state_dict(ck['D'])
    try:
        for i in range(length):
            env.w.t=i*7200.
            env.old=np.zeros((env.K,env.N),bool) if old is None else old.copy()
            with torch.no_grad():
                candidate=decode_scores(env,L.d(env).detach().numpy()).matrix
            if i==0:
                action=1;layout=candidate
            else:
                ref=make_empty_observation_sim(env,old,L.s,i)
                obs,_,_=original_74_observation(env,ref,candidate,ctx,i,length,prev)
                action=L.t.act(obs,0.)[0] if timing_mode=='learned' else 0
                layout=candidate if action==1 else old
            changed=old is None or not np.array_equal(layout,old)
            switch=switch_cost(env,np.zeros_like(layout) if old is None else old,layout) if changed else 0.
            hold=env.cost['holding_weight']*footprint(env,layout)
            estimate,_,windows=evaluate_epoch(env,layout,L.s,gate,
                seed=native.key(seed,'heldout',checkpoint),gs=i,holding=hold,
                switching=switch,epsilon=0.,record_s=False,
                workload_ledger=workload_ledger)
            row=dict(kind='independent_heldout_sampled_GS',trajectory=name,
                     checkpoint=checkpoint,timing_mode=timing_mode,deployment_mode=deployment_mode,
                     local_gs=i,action=int(action),
                     executed_replicas=int(layout.sum()),
                     reward_sampled=estimate.sampled_reward,
                     reward_raw_full_7200=None,
                     e2e_sampled=estimate.mean_e2e_seconds,
                     p99_probe_max=estimate.observed_p99_seconds,
                     risk=estimate.status!='sampled_eligible',
                     risk_reason=estimate.reason,confidence_halfwidth=estimate.ci95_halfwidth_seconds,
                     sample_n=estimate.requests,probe_count=estimate.probes)
            write_jsonl(root/f'seed_{seed}_eval.jsonl',row)
            for probe in windows:
                write_jsonl(root/f'seed_{seed}_eval_probes.jsonl',
                    dict(trajectory=name,checkpoint=checkpoint,local_gs=i,
                         timing_mode=timing_mode,deployment_mode=deployment_mode,**probe))
            scores.append(row)
            if estimate.sampled_reward is None:
                prev=None
            else:
                prev=SimpleNamespace(arrivals=estimate.requests,completed_by_deadline=estimate.requests,
                        penalized_delays=[estimate.requests*estimate.mean_e2e_seconds])
            if i==0 or changed:
                ctx['anchor']=env.w.node_demand().copy()
                ctx['changed']=i+1;ctx['executed']=i+1
            ctx['previous']=env.w.node_demand().copy()
            old=layout.copy()
            env.w.advance()
    finally:
        if preserved_d is not None:
            L.d.load_state_dict(preserved_d)
        L.s.actions=s_actions
    ok=[r for r in scores if r['reward_sampled'] is not None]
    return dict(trajectory_id=name,checkpoint=checkpoint,timing_mode=timing_mode,
        deployment_mode=deployment_mode,
        rows=len(scores),valid=len(ok),
        rejected=len(scores)-len(ok),mean_sampled_reward=(float(np.mean([r['reward_sampled'] for r in ok])) if ok else None),
        mean_sampled_e2e_seconds=(float(np.mean([r['e2e_sampled'] for r in ok])) if ok else None),
        full_macro_exact=False,policy_frozen=True)


def train_seed(seed:int,*,gs_total:int,root:Path,micro_seconds=24.,
               probes_min=4,probes_max=8,eval_gs=16,
               max_reject=16,max_wall_seconds=2400.,s_updates_per_gs=4,
               max_util=.95, max_ci=.08, stop_after:int|None=None):
    from scripts.prepare_joint_inputs import prepare
    from scripts.train_paired_joint import configure
    from scripts.exp115_train import make_case
    from edge_joint import matched_service as native
    from edge_joint.adaptive_physics import switch_cost,footprint
    from research.D_LEARNED.policy import install

    if gs_total not in (168,336) or 0<eval_gs>32 or s_updates_per_gs<1:
        raise ValueError('Registered 168/336GS sampled-macro budget required')
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    if any(root.glob('seed_*')):
        raise FileExistsError('Use a new run root; cannot overwrite/merge earlier physical trajectories')
    prepare()
    configure(root/'private'/str(seed))
    candidate=native.read('runs/results/EXP112/protocol.json')['candidate']
    # S changes each GS, so T must not pretend an entire 8-GS block has an
    # identical D/S behavior version. Store the genuine per-GS version and use
    # explicit off-policy uniform DDQN replay; stale-version sources remain
    # auditable in the transition data.
    L=native.Learners(seed,mode='uniform')
    install(L)
    drng=np.random.default_rng(native.key(seed,'stage8','Ddraw'))
    replay_rng=np.random.default_rng(native.key(seed,'stage8','Sreplay'))
    guard=RegenerativeGate(horizon=7200.,micro_seconds=micro_seconds,
            minimum=probes_min,maximum=probes_max,
            max_utilization=max_util,max_ci_halfwidth_seconds=max_ci,
            max_rejected_periods=max_reject)
    beginning=perf_counter();all_train=[];all_updates=[];evaluations=[]
    baseline=None
    rank_failed=False
    snapshots={0,168,336} & {0,gs_total}
    _freeze_snapshot(L,root/f'seed_{seed}_step0.pt',0)
    evaluations.append(evaluate_frozen(L,seed,root,checkpoint=0,length=eval_gs,
                                      max_util=max_util,max_ci=max_ci))
    report=dict(kind='sampled_semi_Markov_native_probe_joint_experiment',seed=seed,
        requested_gs=gs_total,macro_demand_step_seconds=7200.,
        micro_duration_seconds=micro_seconds,full_macro_queue_simulated=False,
        macro_reward_certified=False,exact_7200_E2E_claimed=False,
        original_optimizer_architectures='28x32 DirectMatrixPolicy, native masked DDQN S, 74D PlannedTiming T',
        status='incomplete',trajectory_ids=[],counts={},train_rows=0,eval_rows=0,
        scientific_acceptance=False)

    if stop_after is not None and not 1<=stop_after<gs_total:
        raise ValueError('Engineering prefix must be shorter than research training budget')
    for trajectory in range(gs_total//168):
        case=make_case(seed,'T',trajectory,168)
        env=native.world(case,candidate)
        w=env.w;w.t=0.
        trajid=deterministic_id(seed,trajectory,'train')
        report['trajectory_ids'].append(trajid)
        capacities=np.r_[env.w.nodes[:,0],
            np.asarray([e[2] for e in env.w.directed],dtype=float),env.w.nodes[:,3]]
        workload_ledger=ResourceRiskLedger(capacities,horizon=7200.)
        current=None;previous=None;ctx=dict(previous=None,anchor=None,changed=1,executed=1)
        pending_t=None;block_d=[];block_rows=[];recent_rewards=[]
        for local_gs in range(168):
            gs=trajectory*168+local_gs
            if stop_after is not None and gs>=stop_after:
                report.update(status='engineering_prefix_only_not_a_complete_episode',stopped_at=gs)
                rank_failed=True;break
            if perf_counter()-beginning>max_wall_seconds:
                report.update(status='stopped_wall_budget',stopped_at=gs)
                rank_failed=True;break
            w.t=gs*7200.
            # Update D *before* sampling this epoch's Gaussian scores. Otherwise
            # the stored log-density graph would reference pre-step parameters.
            if local_gs and local_gs%8==0:
                prior_scores=[r['reward_sampled'] for r in block_rows if r['reward_sampled'] is not None]
                registered_baseline=baseline if baseline is not None else (
                    float(np.mean(prior_scores)) if prior_scores else 0.)
                dlog,baseline=update_d_block(L,block_d,block_rows,
                    baseline=registered_baseline,previous_ema=baseline)
                all_updates.append(dict(gs=gs,kind='D_block',**dlog))
                block_d=[];block_rows=[]
            env.old=np.zeros((env.K,env.N),bool) if current is None else current.copy()
            proposed,logp=sample_gaussian(L.d,env,drng,L.cfg.sigma)
            if local_gs==0:
                command=1;actual=True;chosen=proposed;obs=[0.]*74
            else:
                ref=make_empty_observation_sim(env,current,L.s,gs)
                obs,audit,dem=original_74_observation(env,ref,proposed,ctx,local_gs,168,previous)
                if pending_t is not None:
                    # Add the previous action under its original network version,
                    # *before* the next 8-GS optimizer/version boundary.
                    L.t.add([make_t_transition(L.t,pending_t,obs,world=trajid)])
                if local_gs%8==0 and L.t.eligible():
                    if recent_rewards and L.t.scales.get('unsealed',False):
                        total_cost=np.mean([x['holding_cost']+x['switching_cost'] for x in recent_rewards]);
                        total_p=np.mean([x['mean_e2e']*x['requests'] for x in recent_rewards]);
                        L.t.scales=dict(C0=max(1e-3,float(total_cost)),P0=max(1e-3,float(total_p)),
                          A0=1.,mean_cost_C0=1.,mean_P_P0=1.,b0=-2.,bA=-1/167,
                          source='sampled_native_warmup',unsealed=False)
                    if not L.t.scales.get('unsealed',False):
                        loss=L.t.update();all_updates.append(dict(gs=gs,kind='T_block',loss=float(loss['loss'])))
                if local_gs<32:
                    # A predeclared learning schedule, not an evaluation policy.
                    command=1 if local_gs%8==0 else 0
                else:
                    command,_,_=L.t.act(obs,.20)
                    L.t.decisions+=1
                actual=command==1 and not np.array_equal(proposed,current)
                chosen=proposed if actual else current
            # Bind exact behavior IDs once per GS, not once per 8-GS S update
            # block. The previous T transition was added before this binding.
            L.t.bind(dict(D_updates=L.d_updates,S_updates=L.s.updates,
                S_version=L.s.version,experiment='stratified_native_probe',
                trajectory=trajid,local_gs=local_gs))
            old=np.zeros((env.K,env.N),bool) if current is None else current
            switch=switch_cost(env,old,chosen) if actual else 0.
            hold=env.cost['holding_weight']*footprint(env,chosen)
            current=chosen.copy()
            if actual and logp is not None:
                block_d.append(dict(gs=gs,layout=layout_digest(chosen),logp=logp))
            estimate,trans,probes=evaluate_epoch(env,current,L.s,guard,
                  seed=seed,gs=gs,holding=hold,switching=switch,
                  epsilon=.12,record_s=True,workload_ledger=workload_ledger)
            row=dict(trajectory=trajid,seed=seed,gs=gs,local_gs=local_gs,
                  demand_macro_time=w.macro_time,action='BOOTSTRAP' if local_gs==0 else 'REDEPLOY' if actual else 'KEEP',
                  T_command=command,executed_layout=layout_digest(chosen),
                  reward_sampled=estimate.sampled_reward,
                  reward_raw_full_7200=None,latency_sampled=estimate.mean_e2e_seconds,
                  p99_probe_max=estimate.observed_p99_seconds,
                  confidence_halfwidth=estimate.ci95_halfwidth_seconds,
                  probe_seconds=estimate.sampled_seconds,
                  probe_requests=estimate.requests,probe_count=estimate.probes,
                  risk=estimate.status!='sampled_eligible',rejection_reason=estimate.reason,
                  holding_cost=hold,switching_cost=switch,
                  optimizer_S_before=L.s.updates,optimizer_D_before=L.d_updates,
                  optimizer_T_before=L.t.updates)
            write_jsonl(root/f'seed_{seed}_train.jsonl',row)
            for probe in probes:
                write_jsonl(root/f'seed_{seed}_probes.jsonl',
                    dict(trajectory=trajid,gs=gs,**probe))
            all_train.append(row);block_rows.append(row)
            # All S replay entries are factual native stage transitions,
            # independent of whether a macro reward was accepted.
            L.sreplay.add(trans);L.sreplay.prune(gs+1)
            s_steps=0
            if len(L.sreplay)>=L.cfg.s_batch:
                for _ in range(s_updates_per_gs):
                    L.s.update(L.sreplay.sample(L.cfg.s_batch,gs+1,replay_rng));s_steps+=1
                if s_steps:L.s.version+=1
            if estimate.sampled_reward is not None:
                previous=SimpleNamespace(arrivals=estimate.requests,
                   completed_by_deadline=estimate.requests,
                   penalized_delays=[estimate.requests*estimate.mean_e2e_seconds])
                recent_rewards.append(dict(requests=estimate.requests,mean_e2e=estimate.mean_e2e_seconds,
                         holding_cost=hold,switching_cost=switch))
                if local_gs>=32 and command==1 and actual:
                    # Versioned Timing transitions are admitted only for
                    # actual non-noop actions and trusted local sample labels.
                    pending_t=dict(obs=obs,action=1,local_gs=local_gs,global_gs=gs,
                         age_hours=0.,command_age_hours=0.,version=L.t.current_version,
                         sampled_reward=estimate.sampled_reward,holding_cost=hold,
                         switching_cost=switch,mean_e2e=estimate.mean_e2e_seconds,
                         requests=estimate.requests,delay_weight=env.cost['delay_weight'])
                elif local_gs>=32 and command==0:
                    pending_t=dict(obs=obs,action=0,local_gs=local_gs,global_gs=gs,
                         age_hours=0.,command_age_hours=0.,version=L.t.current_version,
                         sampled_reward=estimate.sampled_reward,holding_cost=hold,
                         switching_cost=switch,mean_e2e=estimate.mean_e2e_seconds,
                         requests=estimate.requests,delay_weight=env.cost['delay_weight'])
                else:pending_t=None
            else:
                pending_t=None
            all_train[-1]['S_updated']=s_steps
            if (gs+1)%8==0:
                print('sampled macro seed',seed,'GS',gs+1,'/',gs_total,
                      'D/S/T',L.d_updates,L.s.updates,L.t.updates,
                      'accepted',sum(r['reward_sampled'] is not None for r in all_train),
                      'rejected',guard.total_rejected,
                      'wall',round(perf_counter()-beginning,2),flush=True)
            if local_gs==0 or actual:
                ctx['anchor']=w.node_demand().copy()
                ctx['changed']=local_gs+1
                ctx['executed']=local_gs+1
            ctx['previous']=w.node_demand().copy()
            if guard.should_stop():
                rank_failed=True;report.update(status='too_many_untrusted_periods',stopped_at=gs)
                break
            # Regime and registered user population evolve by actual 7200s slots.
            w.advance()
        # Terminal state is a REAL demand-plan ending, not a physical full-7200
        # trace ending. Record T terminal using only a locally trusted probe.
        if pending_t is not None and not rank_failed:
            L.t.add([make_t_transition(L.t,pending_t,[0.]*74,world=trajid,terminal=True)])
        prior_scores=[r['reward_sampled'] for r in block_rows if r['reward_sampled'] is not None]
        registered_baseline=baseline if baseline is not None else (
            float(np.mean(prior_scores)) if prior_scores else 0.)
        dlog,baseline=update_d_block(L,block_d,block_rows,
                                     baseline=registered_baseline,previous_ema=baseline)
        all_updates.append(dict(gs=(trajectory+1)*168,kind='terminal_D',**dlog))
        if L.t.eligible() and not L.t.scales.get('unsealed',False):
            z=L.t.update();all_updates.append(dict(gs=(trajectory+1)*168,kind='terminal_T',loss=float(z['loss'])))
        if not rank_failed and (trajectory+1)*168 in snapshots:
            _freeze_snapshot(L,root/f'seed_{seed}_step{(trajectory+1)*168}.pt',(trajectory+1)*168)
            evaluations.append(evaluate_frozen(L,seed,root,
                checkpoint=(trajectory+1)*168,length=eval_gs,
                max_util=max_util,max_ci=max_ci))
            evaluations.append(evaluate_frozen(L,seed,root,
                checkpoint=(trajectory+1)*168,length=eval_gs,
                max_util=max_util,max_ci=max_ci,timing_mode='always_keep'))
            evaluations.append(evaluate_frozen(L,seed,root,
                checkpoint=(trajectory+1)*168,length=eval_gs,
                max_util=max_util,max_ci=max_ci,deployment_mode='initial'))
        if rank_failed:break
    report.update(status='complete_sampled_objective' if not rank_failed else report['status'],
                  trained_gs=len(all_train),
                  mean_accepted_reward=float(np.mean([r['reward_sampled'] for r in all_train if r['reward_sampled'] is not None]))
                      if any(r['reward_sampled'] is not None for r in all_train) else None,
                  counts=dict(D=L.d_updates,S=L.s.updates,T=L.t.updates),
                  rejected=sum(r['risk'] for r in all_train),
                  wall_seconds=perf_counter()-beginning,
                  train_rows=len(all_train),eval_rows=sum(r['rows'] for r in evaluations),
                  evaluations=evaluations,update_count=len(all_updates),
                  independent_frozen_convergence_verified=False,
                  factual_original_7200_reward_available=False,
                  scientific_acceptance=False)
    (root/f'seed_{seed}_summary.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    for x in all_updates:write_jsonl(root/f'seed_{seed}_updates.jsonl',x)
    # Inference checkpoints only: never silently call a sampled-physics winner
    # an exact 7200s best policy. Preserve last and best sampled-evaluation.
    import shutil
    candidates=[r for r in evaluations if r['timing_mode']=='learned' and r['deployment_mode']=='current'
                and r['valid']>=max(4,int(.75*r['rows']))
                and r['mean_sampled_reward'] is not None]
    if candidates:
        best=max(candidates,key=lambda x:x['mean_sampled_reward'])
        src=root/f"seed_{seed}_step{best['checkpoint']}.pt"
        if src.exists():shutil.copyfile(src,root/f'seed_{seed}_best_sampled.pt')
        report['best_sampled_checkpoint']=best['checkpoint']
        report['best_sampled_reward']=best['mean_sampled_reward']
        (root/f'seed_{seed}_summary.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    _plot_raw(root,seed,all_train,evaluations)
    return report


def _plot_raw(root,seed,rows,evaluations):
    """Never smooth, crop or delete negative spikes; invalid labels stay gaps."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    x=np.asarray([r['gs'] for r in rows])
    y=np.asarray([float(r['reward_sampled']) if r['reward_sampled'] is not None else np.nan for r in rows])
    fig,ax=plt.subplots(figsize=(11,4))
    ax.plot(x,y,alpha=.85,lw=.9,label='Raw sampled-native reward (not exact 7200s)')
    rejected=x[np.isnan(y)]
    if len(rejected):ax.scatter(rejected,np.full(len(rejected),np.nanmin(y) if np.isfinite(y).any() else -1.),
                                marker='x',s=18,label='Abstained: no D/T label')
    for boundary in range(168,len(rows),168):ax.axvline(boundary,color='gray',ls=':',alpha=.6)
    ax.set(xlabel='GS (calendar periods of 7200 s)',ylabel='Sampled-native raw reward',
           title=f'Seed {seed}; raw conditional sampled objective, unfiltered')
    ax.legend(loc='best');fig.tight_layout()
    fig.savefig(root/f'seed_{seed}_raw_sampled_reward.png',dpi=150)
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4))
    valid=[v for v in evaluations if v['timing_mode']=='learned' and v['deployment_mode']=='current'
           and v['mean_sampled_e2e_seconds'] is not None]
    ax.plot([v['checkpoint'] for v in valid],
            [1000*v['mean_sampled_e2e_seconds'] for v in valid],marker='o')
    ax.set(xlabel='Training GS checkpoint',ylabel='Independent sampled E2E (ms)',
           title='Holdout microprobe estimates; NOT 7200s exact E2E')
    fig.tight_layout();fig.savefig(root/f'seed_{seed}_holdout_sampled_e2e.png',dpi=150);plt.close(fig)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--seed',type=int,required=True)
    parser.add_argument('--gs',type=int,choices=[168,336],default=168)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--max-wall-seconds',type=float,default=1800.)
    parser.add_argument('--probes-min',type=int,default=4)
    parser.add_argument('--probes-max',type=int,default=8)
    parser.add_argument('--stop-after',type=int,help='Engineering prefix: MUST NOT be labelled a complete 168/336GS episode')
    args=parser.parse_args()
    summary=train_seed(args.seed,gs_total=args.gs,root=args.root,max_wall_seconds=args.max_wall_seconds,
                       probes_min=args.probes_min,probes_max=args.probes_max,
                       stop_after=args.stop_after)
    print(json.dumps(summary,ensure_ascii=False,indent=2))
    if summary['status']!='complete_sampled_objective':raise SystemExit(2)

if __name__=='__main__':main()
