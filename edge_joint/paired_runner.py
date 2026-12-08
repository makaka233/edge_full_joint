"""A continuous timing episode coupled to native, genuinely terminal eight-window D/S batches."""
from dataclasses import replace
import os
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from edge_joint import matched_service as native
from edge_joint.adaptive_storage import append, publish, random_state, restore_random
from edge_joint.adaptive_training import ExternalCollection
from edge_joint.joint_branches import measure_pair, sampled_successor
from edge_joint.system_timing import pair_priority
from edge_joint.joint_report import physical_evaluation, record_episode
from edge_joint.paired_native import episode as ds_episode
from edge_joint.paired_timing_updates import deployment_objective, transition, update_block
from scripts import exp088_run as timing, exp090_run as metrics, exp093_learning as completion
from scripts.exp112_training_safety import persistent_failure
from scripts.exp115_train import make_case

DEMAND_SEED = 20261113


def save_period(worker, fields, stream):
    keys = ('period','requests','reward_raw','e2e_completed','e2e_penalized','censored','drops',
            'backlog_in','backlog_out','action','holding_cost','switch_cost','old_matrix','active_matrix',
            'candidate_matrix','trace_sha256')
    append(worker/stream,[{k:fields[k] for k in keys if k in fields}])


def summarize_opening(pair, period, version):
    return dict(period=period, ds_version=version, probability=float(pair['adoption_probability']),
                old_matrix=pair['old_matrix'], proposed_matrix=pair['proposed_matrix'],
                arms=pair['arms'], first_cost=pair['first_cost'].tolist(),
                first_released_p=pair['first_released_p'].tolist(),
                first_released_n=pair['first_released_n'].tolist(), physical_gs=pair['physical_gs'], **({'sampling_reason': pair['sampling_reason']} if 'sampling_reason' in pair else {}))


SHADOW_PERIODS = 32


def record_native(root, worker, learner, arm, index, result, checkpoint):
    record_episode(root,result,seed=learner.seed,arm=arm,run_name=f'ds_{index:04}',
                   phase='training',checkpoint_gs=checkpoint,training_start=checkpoint-8,policy='native_2h')
    for row in result['rows']:
        save_period(worker,row,'native.jsonl')


def train_before_shadow(learner, root, worker, candidate, arm, intermediate_snapshot=None):
    if learner.episodes != 4 or learner.steps != 32 or learner.t.updates or learner.t.decisions:
        raise ValueError('Staging requires the common native 32-GS warmup with an untrained timing policy')
    initial_t = learner.hashes()
    for index in range(4,8):
        result=ds_episode(learner,make_case(DEMAND_SEED,'DS',index,8),candidate)
        record_native(root,worker,learner,arm,index,result,learner.steps)
        current=learner.hashes()
        if any(current[name]!=initial_t[name] for name in ('T','T_target')) or learner.t.updates or learner.t.decisions:
            raise AssertionError('Timing policy changed during the D/S-only phase')
        append(worker/'stages.jsonl',[dict(phase='native_before_timing',case=result['case']['id'],
            index=index,checkpoint_gs=learner.steps,counts=learner.counts(),hashes=current)])
        # The caller snapshots 64 after any scheduled actor refit at that endpoint.
        if intermediate_snapshot is not None and learner.steps < 64:
            intermediate_snapshot(learner, learner.steps)


def training_period_limit(current_gs, target):
    """Every eight T periods plus a terminal eight-period D/S episode cost 16 GS."""
    remaining = target - current_gs
    if remaining <= 0 or remaining % 16:
        raise ValueError('The remaining budget must contain complete eight-period joint updates')
    return min(168, remaining // 2)


def finish_budget_trajectory(L, env, sim, ctx, case, frozen, rows, cohort, prepared,
                             expected, worker, cycle, checkpoint):
    """Settle a budget boundary with frozen weights through the native 168th period."""
    end_period = len(rows)
    source_period, version, successor = expected
    first_obs = [*prepared['x'], (168-end_period)/167]
    if source_period != end_period or not np.array_equal(successor, first_obs):
        raise RuntimeError('The last training successor differs from the first frozen observation')
    append(worker/f'successors.{cycle}.jsonl',[dict(source=end_period, observed=end_period+1,
        source_version=version, replay_observation=native.c.r.fp(list(successor)),
        actual_observation=native.c.r.fp(np.asarray(first_obs, dtype=np.float64).tolist()),
        post_budget=True)])
    pending = dict(period=end_period, physical_end=sim.now, score_deadline=rows[-1]['score_deadline']
                   if 'score_deadline' in rows[-1] else rows[-1]['end'] + env.tail)
    counts = L.counts()
    state_hash = native.digest(L.state())
    rng = random_state()
    actions = L.s.actions
    # Only S replay tags are retired here. Requests, resource jobs, queues, pending
    # stage observations and all physical completion callbacks stay on the same sim.
    sim.collect = False
    sim.dispatch_tags = None
    suffix = []
    try:
        previous = rows[-1]
        for p in range(end_period + 1, 169):
            if p != end_period + 1:
                prepared = timing.observation(env, sim, ctx, p, case, frozen)
            action = L.t.act([*prepared['x'], (169-p)/167], 0.)[0]
            sim, row, arriving = timing.step(env, sim, ctx, p, case, frozen, prepared, action,
                                              finalize=p == 168)
            timing.settle(env, previous, cohort)
            save_period(worker, previous, f'timing.{cycle}.jsonl' if p == end_period+1
                        else f'post_budget.{cycle}.jsonl')
            suffix.append(row)
            previous, cohort = row, arriving
        save_period(worker, suffix[-1], f'post_budget.{cycle}.jsonl')
    finally:
        L.s.actions = actions
        restore_random(rng)
    if sim.now != 168 * 24 + env.tail or not suffix[-1]['terminated']:
        raise RuntimeError('The frozen suffix did not reach the true physical terminal')
    if L.counts() != counts or native.digest(L.state()) != state_hash:
        raise RuntimeError('Frozen budget settlement changed learner state')
    native.write(worker/'budget_boundary.json', dict(
        training_gs=checkpoint, cycle=cycle, final_training_period=end_period,
        final_training_transition_terminal=False, pending_cohort_at_training_end=pending,
        final_training_cohort_settled=True, frozen_physical_windows=len(suffix), true_terminal_period=168,
        final_time=sim.now, terminal_backlog=sim.active_requests, training_counts=counts,
        frozen_severe_windows=sum(r['reward_raw'] <= -20 for r in suffix),
        frozen_censored=sum(r['censored'] for r in suffix),
        frozen_dropped=sum(r['drops'] for r in suffix)))
    return sim


def timing_episode(L, root, worker, candidate, arm, cycle, *, shadow_periods=0,
                   timing_transfer=None, train_periods=168, online_improvements=False, freeze_scheduler=False, experiment=None):
    direct = getattr(experiment, 'arm', None) == 'direct-matrix'
    prior_free = getattr(experiment, 'arm', None) == 'prior-free-matrix'
    ds_options = {'freeze_scheduler': True} if freeze_scheduler else {}
    if online_improvements:
        from research.DST_5040.deployment_improvement import ONLINE_PERIODS, online_deployment_update
        from edge_joint.online_timing_calibration import observe
    location_control = getattr(experiment, 'arm', None) == 'location' and hasattr(L.s, 'update_from_interventions')
    truncated_shadow = shadow_periods and train_periods < 168
    if (not 8 <= train_periods <= 168 or train_periods % 8
            or truncated_shadow and not ((direct or prior_free or location_control) and train_periods > shadow_periods)):
        raise ValueError('A budget boundary requires full update blocks after staged preparation')
    case = make_case(DEMAND_SEED,'T',cycle,168)
    env=native.world(case,candidate)
    if hasattr(L.t, 'system_credit') and env.cost['delay_weight'] != L.t.system_credit['delay_weight']:
        raise ValueError('Timing utility and native simulator have different delay prices')
    ctx=timing.context()
    frozen=(replace(L.cfg, freeze_ds=True),L.d,L.s,L.gate)
    collecting=(replace(L.cfg, freeze_ds=False),L.d,L.s,L.gate)
    rows=[]; previous=None; sim=None; count_stage=0; sampled=0
    stream=f'timing.{cycle}.jsonl'
    expected_successor=None; matches=0; cross_version_matches=0
    deferred_stages=[]
    paired_block = -1
    use_system = hasattr(L.t, 'system_credit')
    if shadow_periods:
        shadow_hashes=L.hashes()
        shadow_counts=L.counts()

    def prepare_opening(period, *, observation_only=False):
        nonlocal sampled, paired_block
        block, offset = divmod(period-1, 8)
        reason = None
        if use_system:
            prepared = timing.observation(env,sim,ctx,period,case,frozen)
            if period == 1 or paired_block == block:
                return prepared, None
            reason = pair_priority(prepared['x'])
            if reason is None and offset < 6:
                return prepared, None
            reason = reason or 'block_fallback'
            paired_block = block
        elif offset != 3:
            return timing.observation(env,sim,ctx,period,case,frozen), None
        rng=np.random.default_rng(native.key(L.seed,'paired',cycle,period))
        if observation_only:
            return sampled_successor(L,env,sim,ctx,period,case,rng), None
        pair=measure_pair(L,env,sim,ctx,period,case,rng,hold=2)
        pair.update(base=pair['features'],reward_sums=[a['reward_sum'] for a in pair['arms']],
                    windows=2,ds_version=L.t.current_version)
        if reason:
            pair['sampling_reason'] = reason
        sampled+=pair['physical_gs']
        return pair['prepared'],pair

    prepared, opening_pair=prepare_opening(1)
    for period in range(1, train_periods + 1):
        offset=(period-1)%8
        shadow=period<=shadow_periods
        if deferred_stages and period==shadow_periods+1:
            # Restore chronological insertion into the same FIFO replay, with no
            # extra S gradients. Normal native batches resume after this block.
            for cohort_stages in deferred_stages:
                L.sreplay.add(cohort_stages)
            append(worker/'stages.jsonl',[dict(phase='shadow_replay_admitted',period=period,
                 cohorts=len(deferred_stages),real_stage_samples=sum(map(len,deferred_stages)),
                 counts=L.counts())])
            deferred_stages.clear()
        if offset==0:
            hashes=L.hashes()
            proposal = ('causal pressure or fallback opening samples native Gaussian' if use_system
                        else 'mean except period 4 of each block samples native Gaussian')
            descriptor = dict(D=hashes['D'], S=hashes['S_online'], proposal=proposal, policy='paired-v1')
            if experiment is not None and experiment.position is not None:
                descriptor['location'] = experiment.position.fingerprint()
            L.t.bind(descriptor)
            stages=[]; pair=None; fresh=0
        obs=None if period==1 else [*prepared['x'],(169-period)/167]
        if expected_successor is not None:
            old_period, old_version, replay_obs=expected_successor
            if old_period!=period-1 or not np.array_equal(replay_obs,obs):
                raise AssertionError(f'T replay successor differed from the action observation at {period}')
            matches+=1
            cross_version_matches+=int(old_version!=L.t.current_version)
            append(worker/f'successors.{cycle}.jsonl',[dict(source=old_period, observed=period,
                source_version=old_version, observed_version=L.t.current_version,
                replay_observation=native.c.r.fp(np.asarray(replay_obs,dtype=np.float64).tolist()),
                actual_observation=native.c.r.fp(np.asarray(obs,dtype=np.float64).tolist()))])
            expected_successor=None
        eps=L.t.epsilon()
        if period==1:
            action=1
            if shadow:
                append(worker/'shadow_decisions.jsonl',[dict(period=period,advisor=None,executed=1,
                    behavior_redeploy_probability=1.,reason='initial_installation')])
        else:
            action, q, _ = L.t.act(obs,eps)
            if shadow:
                append(worker/'shadow_decisions.jsonl',[dict(period=period,advisor=int(action),
                    greedy_advisor=int(np.argmax(q)),q=np.asarray(q).tolist(),epsilon=eps,
                    executed=1,behavior_redeploy_probability=1.)])
                action=1
            if opening_pair is not None:
                pair=opening_pair
                # An earliest-in-block fork can be prepared immediately after D/S
                # optimization and before this block binds those same D/S hashes.
                pair['ds_version'] = L.t.current_version
                pair['adoption_probability']=1. if shadow else eps*.5 + (1.-eps)*int(np.argmax(q)==1)
                append(worker/f'pairs.{cycle}.jsonl',[summarize_opening(pair,period,L.t.current_version)])
            L.t.decisions+=1
        # The last completed native S clock stays fixed while its weights and replay are frozen.
        collection_clock=L.steps if shadow else L.steps+offset+1
        facts=ExternalCollection(collection_clock,168,ctx['previous'],count_stage)
        sim,row,cohort=timing.step(env,sim,ctx,period,case,collecting,prepared,action,
                                   finalize=period==168,external_collection=facts)
        fresh_stages=list(sim.transitions)
        count_stage+=len(fresh_stages)
        sim.transitions.clear()
        stages.append(fresh_stages)
        released=[]
        if previous is not None:
            timing.settle(env,rows[-1],previous);released.append(rows[-1])
            save_period(worker,rows[-1],stream)
        if period==168:
            released.append(row)
            save_period(worker,row,stream)
        rows.append(row); previous=cohort
        stopped=persistent_failure(rows if period==168 else rows[:-1])
        if stopped:
            # A stopped prefix has no actual successor; do not label it terminal.
            if period==168:
                transition(L,case,period,prepared,action,obs,None,row,released,sim.now)
            native.write(worker/'stop.json',dict(reason=stopped,period=period,cycle=cycle,
                         settled=len(rows) if period==168 else len(rows)-1,counts=L.counts(),
                         admitted_real_stages=count_stage,extra_physical_gs=sampled,
                         pending_transition_period=period if 1<period<168 else None,
                         pending_transition=None if period==168 or period==1 else dict(
                             obs=obs, action=action, ds_version=L.t.current_version, terminal=False,
                             cost=row['holding_cost']+row['switch_cost'],
                             released_P=sum(sum(r['penalized_delays']) for r in released),
                             released_N=sum(r['requests'] for r in released)),
                         true_terminal=period==168, successor_matches=matches,
                         cross_version_matches=cross_version_matches))
            break

        if period%8==0:
            used=pair if arm=='paired' else None
            if shadow:
                deferred_stages.extend(stages)
                result=None
            else:
                auxiliary=None if prior_free else deployment_objective(L,used)
                i=L.episodes
                result=ds_episode(L,make_case(DEMAND_SEED,'DS',i,8),candidate,auxiliary,stages,
                                  **ds_options)
                if (online_improvements and (direct or getattr(experiment, "return_only_credit", False))
                        and (period in ONLINE_PERIODS or cycle == 0 and period == 40)):
                    experiment.refit_direct(L, candidate, cycle, period)
                elif online_improvements and not prior_free and period in ONLINE_PERIODS:
                    d_report = online_deployment_update(L, candidate, worker, cycle, period)
                    append(worker/'online_deployment.jsonl', [d_report])
                if experiment is not None and period in (56, 104, 152):
                    experiment.fit(L,candidate,L.steps + cycle*168 + period)
        # At a block boundary D/S already reflect the next block. At a sampled
        # opening measure the pair once and retain that very proposal for action.
        next_prepared,next_pair=prepare_opening(period+1, observation_only=period==train_periods) if period<168 else (None,None)
        if period>1:
            next_obs=[*next_prepared['x'],(168-period)/167] if next_prepared is not None else None
            tr=transition(L,case,period,prepared,action,obs,next_obs,row,released,sim.now)
            if not tr.terminated:
                expected_successor=(period,tr.ds_version,tr.next_obs)
            fresh+=1
        if period%8==0:
            # The just-executed block still owns these transitions. Bind the
            # new D/S version only when the next real block opens.
            logs=update_block(L,used,fresh,match_warmup=arm=='control')
            if online_improvements:
                fit = observe(L.t, used, cycle, period)
                if fit is not None:
                    append(worker/'online_timing.jsonl', [dict(cycle=cycle, period=period, fit=fit)])
            checkpoint=L.steps+cycle*168+period
            if shadow:
                current=L.hashes()
                counts=L.counts()
                if any(current[k]!=shadow_hashes[k] for k in ('D','baseline','S_online','S_target')):
                    raise AssertionError('Frozen D/S weights changed during shadow training')
                if any(counts[k]!=shadow_counts[k] for k in ('steps','D','baseline','S','S_replay')):
                    raise AssertionError('D/S training state changed during shadow training')
                if period==shadow_periods:
                    if timing_transfer is not None:
                        from edge_joint.timing_handover import live_handover_context, transplant_timing
                        context_args=(env,sim,ctx,deferred_stages,expected_successor,next_prepared)
                        protected_context=live_handover_context(*context_args)
                        audit=transplant_timing(L,*timing_transfer)
                        if live_handover_context(*context_args)!=protected_context:
                            raise RuntimeError('Timing transfer altered the running simulator or pending scheduling experience')
                        current=L.hashes()
                        counts=L.counts()
                        native.write(worker/'handover_t_transfer.json',dict(**audit,period=period,checkpoint_gs=checkpoint,
                            state_before_and_after=protected_context,first_autonomous_period=period+1))
                    source_meta={'handover_t_source_sha256':timing_transfer[1]} if timing_transfer else {}
                    if experiment is None:
                        publish(worker/'handover.pt',dict(state=L.state(),scales=L.t.scales,checkpoint_gs=checkpoint,
                            seed=L.seed,arm=arm,cycle=cycle,kind='handover',stopped=False,staged_timing=True,**source_meta))
                    append(worker/'stages.jsonl',[dict(phase='handover',period=period,checkpoint_gs=checkpoint,
                        counts=counts,hashes=current,deferred_stage_cohorts=len(deferred_stages),
                        deferred_stage_samples=sum(map(len,deferred_stages)),physical_pair_gs=sampled)])
            else:
                record_native(root,worker,L,arm,i,result,checkpoint)
            append(worker/'updates.jsonl',[dict(cycle=cycle,period=period,counts=L.counts(),
                t_updates=len(logs),t_paired_log=logs[0] if logs else None,
                real_stage_samples=sum(map(len,stages)),native_update=result['changes'] if result is not None else None,
                successor_matches=matches,cross_version_matches=cross_version_matches)])
            native.write(worker/'progress.json',dict(cycle=cycle,period=period,counts=L.counts(),
                         physical_pair_gs=sampled,successor_matches=matches,cross_version_matches=cross_version_matches))
            if experiment is not None:
                experiment.snapshot(L,checkpoint)
            if period%56==0 or period==8:
                print('joint',cycle,period,L.counts(),flush=True)
        prepared,opening_pair=next_prepared,next_pair

    complete=period==168 and not stopped
    at_budget = period == train_periods < 168 and not stopped
    if matches!=max(0,period-2) or (expected_successor is not None) != at_budget:
        raise AssertionError('The number of matched factual timing successors is inconsistent')
    if at_budget:
        sim = finish_budget_trajectory(L,env,sim,ctx,case,frozen,rows,previous,prepared,
                                       expected_successor,worker,cycle,L.steps+cycle*168+period)
    settled=rows if period==168 or at_budget else rows[:-1]
    if settled:
        ledger=completion.attach_real_completions(settled,sim)
        admitted=[r for r in ledger if r['arrival']<settled[-1]['end']]
        result=dict(case=case,rows=settled,complete_episode=complete,
                    metrics=metrics.statistics(settled,admitted,sim.active_requests if complete else None))
        record_episode(root/'continuous',result,seed=L.seed,arm=arm,run_name=f't_{cycle:03}',phase='training',
                       checkpoint_gs=L.steps+cycle*168+period,training_start=cycle*168,policy='joint_exploration')
    return period, bool(stopped), sampled


def run(L, root, worker, candidate, arm, cycles, start_cycle=0, *, staged_timing=False,
        handover_t_from=None, until_gs=None, online_improvements=False, checkpoint_dir=None, freeze_scheduler=False,
        experiment=None):
    if (worker/'updates.jsonl').exists() or (worker/'started.json').exists():
        raise RuntimeError(f'Existing attempt at {worker}; use a fresh directory')
    stage_meta={'staged_timing':True} if staged_timing else {}
    if freeze_scheduler:
        stage_meta['freeze_scheduler'] = True
    if online_improvements:
        stage_meta['online_improvements'] = True
    inherited_source=getattr(L,'handover_t_source_sha256',None)
    if inherited_source is not None:
        stage_meta['handover_t_source_sha256']=inherited_source
    direct = getattr(experiment, 'arm', None) == 'direct-matrix'
    location_control = getattr(experiment, 'arm', None) == 'location' and hasattr(L.s, 'update_from_interventions')
    prior_free = getattr(experiment, 'arm', None) == 'prior-free-matrix'
    short_first_cycle = (direct or prior_free or location_control) and staged_timing and until_gs == 176 and start_cycle == 0
    registration={}
    timing_transfer=None
    if handover_t_from is not None:
        if start_cycle!=0 or not staged_timing or arm!='paired':
            raise ValueError('Timing transfer is only valid at the first staged paired handover')
        from edge_joint.timing_handover import checkpoint_sha256
        path=Path(handover_t_from).resolve(strict=True)
        timing_transfer=(path,checkpoint_sha256(path))
        registration['handover_t_requested_sha256']=timing_transfer[1]
    if hasattr(L.t, 'system_credit'):
        registration['system_credit'] = dict(L.t.system_credit)
    if until_gs is not None:
        current_gs = L.steps + start_cycle*168
        if start_cycle == 0 and online_improvements:
            if current_gs != 32 or (not short_first_cycle and (until_gs < 368 or (until_gs - 368) % 16)):
                raise ValueError('Cold training needs the staged 32-window warmup and complete joint blocks')
            cycles = 1 if short_first_cycle else 1 + (until_gs - 368 + 335) // 336
        else:
            if not start_cycle or current_gs < (368 if online_improvements else 704):
                raise ValueError('Continuation must begin at a complete registered cycle')
            training_period_limit(current_gs, until_gs)
            cycles = (until_gs-current_gs+335)//336
    native.write(worker/'started.json',dict(cycles=cycles,start_cycle=start_cycle,counts=L.counts(),hashes=L.hashes(),arm=arm,**stage_meta,**registration))
    began=monotonic()
    if staged_timing and start_cycle==0:
        train_before_shadow(L,root,worker,candidate,arm,experiment.snapshot if experiment is not None else None)
        if experiment is not None:
            experiment.fit(L,candidate,L.steps)
            if direct or getattr(experiment, "return_only_credit", False):
                experiment.refit_direct(L,candidate,-1,64)
            if direct or prior_free:
                experiment.snapshot(L,L.steps)
    for cycle in range(start_cycle, start_cycle + cycles):
        if cycle == 1 and online_improvements:
            from edge_joint.system_timing import configure_system_timing
            configure_system_timing(L.t, 'risk', L.t.system_credit['delay_weight'], bounded_queue=True)
        if short_first_cycle:
            # Shadow advances T alone. Each subsequent eight T periods includes an eight-period D/S episode.
            train_periods = SHADOW_PERIODS + training_period_limit(L.steps+SHADOW_PERIODS, until_gs)
        else:
            train_periods = 168 if until_gs is None or cycle == 0 else training_period_limit(L.steps+cycle*168, until_gs)
        periods,stopped,extra=timing_episode(L,root,worker,candidate,arm,cycle,train_periods=train_periods,
            shadow_periods=SHADOW_PERIODS if staged_timing and cycle==0 else 0,
            timing_transfer=timing_transfer if cycle==0 else None, online_improvements=online_improvements,
            freeze_scheduler=freeze_scheduler, experiment=experiment)
        checkpoint=L.steps+cycle*168+periods
        if timing_transfer is not None and (worker/'handover_t_transfer.json').is_file():
            stage_meta['handover_t_source_sha256']=timing_transfer[1]
        if periods < 168 and not stopped:
            stage_meta.update(kind='budget_boundary',training_period=periods)
        if experiment is not None:
            stage_meta['joint_location'] = experiment.training_state()
        publish(worker/'last.pt',dict(state=L.state(),scales=L.t.scales,checkpoint_gs=checkpoint,
                    seed=L.seed,arm=arm,cycle=cycle,stopped=stopped,**stage_meta))
        if checkpoint_dir is not None and (checkpoint in {368, 704, 1712, 3056, 4400} or checkpoint == until_gs or stopped):
            folder = checkpoint_dir / str(L.seed)
            folder.mkdir(parents=True, exist_ok=True)
            os.link(worker/'last.pt', folder/f'{checkpoint}.pt')
        if stopped:break
        if experiment is None and cycle + 1 < start_cycle + cycles:
            evaluate(L,root,worker,candidate,arm,checkpoint_gs=checkpoint,run_name=f'gs_{checkpoint}')
    native.write(worker/'finished.json',dict(checkpoint_gs=checkpoint,stopped=stopped,counts=L.counts(),
                 elapsed_seconds=monotonic()-began))
    if experiment is None:
        evaluate(L,root,worker,candidate,arm,checkpoint_gs=checkpoint)


def evaluate(L,root,worker,candidate,arm,checkpoint_gs=None,run_name='last'):
    if checkpoint_gs is None:
        checkpoint=torch.load(worker/'last.pt',weights_only=False,map_location='cpu')
        L.restore(checkpoint['state'])
        if checkpoint['state']['t']['meta'].get('timing_prior_spec'):
            from edge_joint.timing_prior import attach_timing_prior
            attach_timing_prior(L.t)
        checkpoint_gs=checkpoint['checkpoint_gs']
        del checkpoint
    case=make_case(DEMAND_SEED,'test',0,168)
    score=physical_evaluation(L,case,candidate,on_settled=lambda r: save_period(worker,r,f'{run_name}_holdout.jsonl'))
    record_episode(root,score,seed=L.seed,arm=arm,run_name=run_name,phase='holdout',
                   checkpoint_gs=checkpoint_gs,policy='joint')
    print('final',L.seed,arm,score['metrics']['reward'],score['metrics']['task_penalized'],
          score['metrics']['severe'],score['metrics']['censored'],flush=True)
