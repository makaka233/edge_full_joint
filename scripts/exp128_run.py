"""One registered EXP116/EXP128 pilot. Each physical attempt is charged once."""
import argparse
from dataclasses import asdict, replace
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import time
import traceback
from unittest.mock import patch

import cloudpickle
import numpy as np
import torch

from edge_d import placement
from edge_d.world import stable_seed
from edge_joint import adaptive_training as at, joint_timing as jt, matched_service as ms
from edge_joint.adaptive_storage import append, atomic, publish, random_state, restore_random, run_lock
from edge_joint.placement_state import execution_feedback
from edge_joint.versioned_timing import VersionedTransition
from scripts import exp088_run as timing
from scripts import exp106_physics as checkpoints


ROOT = Path('runs/results/EXP128')
BASE = '5697739c5af7073525ff86c43b3f67aab47f9b5a'
SEED = 20360128
CONFIGURATION_SEED = 20261113
HORIZON = 32
REF = Path('runs/results/EXP115')
PROTOCOL = Path('research/EXP128/PROTOCOL.md')
SHANGHAI = timezone(timedelta(hours=8))


def read(path):
    return json.loads(Path(path).read_text('utf-8'))


def write(path, value):
    atomic(path, lambda f: f.write((json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + '\n').encode('utf-8')))


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def protected():
    manifest = json.loads(subprocess.check_output(
        ['git','show','db4a39ba0823bec4df59461041069140bc48ef8f:research/EXP126/evidence/audit.json']))
    current = {name: sha(name) for name in manifest['source_SHA256']}
    if current != manifest['source_SHA256']:
        raise ValueError('Frozen historical input differs from EXP126 protection manifest')
    return current


def registration():
    formal = read(REF/'protocol.json')
    key = lambda name: stable_seed('EXP128-20261206', SEED, name)
    case = dict(id='EXP128.paired', seed=SEED, part='train', index=0, slots=32, split='train',
                population=key('population'), scene=key('scene'), decoder=key('decoder'), traffic=key('traffic'),
                lifecycle=dict(plan_seed=key('users'), mode='stable', offset=47))
    sources = subprocess.check_output(
        ['git','diff','--name-only',BASE,'HEAD','--','edge_joint','scripts','tests','research/EXP128'],
        text=True).splitlines()
    return dict(experiment='EXP128', base=BASE, source_commit=subprocess.check_output(
        ['git','rev-parse','HEAD'],text=True).strip(), protocol_sha256=sha(PROTOCOL),
        source_sha256={name: sha(name) for name in sources}, train_seed=SEED, configuration_seed=CONFIGURATION_SEED, case=case,
        candidate=formal['candidate'], physical_limit=64, arm_limit=32,
        lp_mip_seconds=10, max_seconds_per_GS=30, threads=1)


def preflight(plan):
    from scripts.exp105_staged import placeholder_scales

    measured = []
    for seed in (20261113, 20261117):
        root = REF/'multi'/f'seed{seed}'/'episodes'
        score = read(root/'test.0.last.json')
        measured.extend(row['wall_seconds'] for row in score['rows'])
    seconds = statistics.median(measured)
    # Existing measurements are frozen physical GS on this research host. The
    # envelope allows for optimizer work, preparation and full disk checkpoints.
    estimate = math.ceil(2 * plan['physical_limit'] * seconds + 45)
    original = ms.Learners(SEED, arm='multi', scales=placeholder_scales(), configuration_seed=CONFIGURATION_SEED)
    joint = ms.Learners(SEED, arm='multi', execution_feedback=True, configuration_seed=CONFIGURATION_SEED)
    hashes = original.hashes()
    assert {k: v for k, v in joint.hashes().items() if k!='D'} == {k: v for k,v in hashes.items() if k!='D'}
    for name, tensor in original.d.state_dict().items():
        assert torch.equal(tensor, joint.d.state_dict()[name])
    ms.ROOT=ROOT/'preflight_plan'
    env=ms._world(plan['case'],plan['candidate'])
    decode_ms={}
    with torch.no_grad():
        for name, learner in (('EXP116',original),('EXP128',joint)):
            sample=[]
            for _ in range(3):
                start=time.perf_counter()
                if name=='EXP128':
                    signal=execution_feedback(env,None,env.w.node_demand(),0)
                    mean=learner.d.mean_from_features(learner.d.features(env),signal)
                else:
                    mean=learner.d(env)
                at.decode_placement(learner.cfg,env,mean.numpy(),plan['case']['decoder'])
                sample.append(1000*(time.perf_counter()-start))
            decode_ms[name]=statistics.median(sample)
    return dict(machine=os.environ.get('COMPUTERNAME'), frozen_GS_samples=len(measured),
                observed_physical_seconds_per_GS=seconds, estimated_seconds=estimate,
                estimated_end=(datetime.now(SHANGHAI)+timedelta(seconds=estimate)).isoformat(),
                registered_budget=plan['physical_limit'], fresh_initial_hashes=hashes,zero_GS_decode_milliseconds=decode_ms,
                no_optimizer_or_physical_step=True)


class Recorder:
    def __init__(self, path, plan):
        self.path, self.plan = path, plan
        self.attempts = 0
        self.start = None
        self.root_ticks = time.perf_counter()

    def begin(self, gs, tail):
        if self.attempts + 1 != gs or gs > self.plan['arm_limit']:
            raise RuntimeError('An experiment window cannot be retried or expanded')
        self.attempts += 1
        self.start = time.perf_counter()
        append(self.path/'attempts.jsonl', [dict(gs=gs, state='started', tail_seconds=tail)])

    def complete(self, gs, row):
        seconds = time.perf_counter() - self.start
        if row['conservation_error'] > 1e-6 or row['capacity_error'] > 1e-8:
            raise RuntimeError('Original physical conservation or capacity limit failed')
        append(self.path/'attempts.jsonl', [dict(gs=gs, state='executed', wall_seconds=seconds,
                events=row['events'], active_matrix=row['active_matrix'])])
        if seconds > self.plan['max_seconds_per_GS']:
            raise TimeoutError(f'GS {gs} exceeded the registered synchronous cost')
        row['pilot_seconds'] = seconds

    def update(self, gs, values):
        append(self.path/'updates.jsonl',[dict(gs=gs,**values)])

    def raw(self, row):
        assert row['score_deadline'] is not None and math.isfinite(row['reward_raw'])
        row['severe_reward'] = row['reward_raw'] <= -20
        if self.plan.get('request_scores',False):
            append(self.path/'request_scores.jsonl',[{k:row[k] for k in
                ('pilot_GS','requests','completed_delays','penalized_delays','censored_requests')}])
        # One compact row, without per-request traces or duplicate cohorts.
        skip = {'completed_delays','penalized_delays','arriving_users','placement_observation','d_observation',
                'timing_observation','censored_requests','timing_audit','lifecycle'}
        append(self.path/'raw.jsonl', [{k:v for k,v in row.items() if k not in skip}])


def flow(row):
    items = [[user, access, service, round(t-row['start'], 9)] for user,access,service,t in row['arriving_users']]
    return hashlib.sha256(json.dumps(items,separators=(',',':')).encode()).hexdigest()


def push_t(agent, transition, next_obs):
    descriptor, fields = transition
    version = agent.bind(descriptor)
    agent.add([VersionedTransition(**fields, next_obs=next_obs, ds_version=version)])
    agent.factual_clock += 1


def row_stats(row, counts, demand, env, gs, phase, versions):
    matrix = np.unpackbits(np.frombuffer(bytes.fromhex(row['active_matrix']),dtype=np.uint8)).reshape(env.K, env.N)
    if not matrix.any(1).all() or np.any(matrix.T @ env.spec > env.capacity+1e-8):
        raise ValueError('Physically active matrix is not a legal placement')
    assert int(counts.sum()) == row['s_decisions']
    row.update(pilot_GS=gs, phase=phase, policy_versions=versions, exogenous_sha256=flow(row),
               feedback_demand=demand.tolist(), dispatch_counts_by_stage_node=counts.tolist(),
               dispatch_CPU_work=(counts * env.w.stages[:, 0, None]).tolist())


def physical_window(env, sim, learners, case, p, horizon, chosen, gs, *, online, recorded, previous):
    final = p == horizon
    holder = {}
    old_counts = np.zeros((env.K, env.N),dtype=np.int64) if sim is None else sim.dispatch_counts.copy()
    def boundary(e, physical, period, phase):
        if phase=='end':
            holder.update(sim=physical, counts=physical.dispatch_counts-old_counts)
    first = len(sim.requests) if sim is not None else 0
    epsilon = max(.05,.25-.20*(gs-1)/(learners.cfg.epsilon_steps-1)) if online else 0.
    external = at.ExternalCollection(gs,horizon,previous,recorded) if online else None
    with torch.no_grad():
        rows, _, _ = at.episode(replace(learners.cfg,periods=p,freeze_ds=not online),env,learners.d,learners.s,
            learners.gate,case['scene'],case['split'],case['index']+1,
            recorded_matrices=[None]*(p-1)+[chosen],continuation=(p-1,sim) if sim is not None else None,
            control=at.RolloutControl(environment_seed=case['population'],fixed_decoder_key=case['decoder'],
                                      epsilon=epsilon,sample_d=False,observe_period=1),
            simulator_factory=jt.ExecutionFeedbackSimulator,boundary=boundary,profile=True,finalize=final,
            external_collection=external)
    sim = holder['sim']
    row, = rows
    assert sim.now == p*24+(env.tail if final else 0.)
    return sim,row,sim.requests[first:],holder['counts']


def t_fields(obs, action, row, previous, case, p, horizon, decision, cost, delay, sim):
    matured = [r for r in (previous,row if p==horizon else None) if r is not None]
    assert all(sim.now >= r['score_deadline'] for r in matured)
    return dict(obs=obs,action=action,terminated=p==horizon,period=p,h=horizon+1-p,cost=cost,
                released_P=sum(sum(r['penalized_delays']) for r in matured),
                released_N=sum(r['requests'] for r in matured),released_legacy_delay_cost=delay,
                world=case['id'],source='factual',age=row['timing_audit']['deployment_age_seconds']/3600,
                command_age=row['timing_audit']['command_age_seconds']/3600,collection_step=decision,
                observation_available_micro=(p-1)*24,credit_available_micro=sim.now,
                candidate=row['candidate_matrix'])


def save_roundtrip(path, plan, payload):
    # exp106 fingerprints the live queue, callbacks, requests and regeneration.
    checkpoints.save_state(path,payload,plan)
    restored = checkpoints.load_state(path,plan)
    return restored


def d_block_diagnostics(rows, raw_scores, credit, returns, learner):
    """Compare loss gradients on exactly the same realized block; observe only."""
    cfg = learner.cfg
    base = torch.stack([value.detach() for _, _, value in credit])
    advantage = returns - base - learner.offset
    weights = cfg.gamma ** torch.arange(len(rows))
    params = tuple(learner.d.parameters())
    def norm(scores, factors):
        terms = [-score * factor * weight for score, factor, weight in zip(scores, factors, weights, strict=True)
                 if score is not None]
        if not terms:
            return 0.
        grads = torch.autograd.grad(torch.stack(terms).sum()/len(rows), params, retain_graph=True)
        return float(torch.cat([g.detach().flatten() for g in grads]).norm())
    accepted = [score if row['candidate_executed'] else None for score,row in zip(raw_scores,rows,strict=True)]
    ipw = [jt.adopted_score(score,row['candidate_executed'],row['t_adoption_propensity'])
           for score,row in zip(raw_scores,rows,strict=True)]
    samples=[]
    for i, (row, score) in enumerate(zip(rows,raw_scores,strict=True)):
        samples.append(dict(gs=row['pilot_GS'], accepted=row['candidate_executed'], t_action=row['t_action'],
            effective=credit[i][1] is not None, log_probability=float(score.detach()),
            released_credit=row['execution_credit_D'], return_target=float(returns[i]),
            baseline=float(base[i]), offset=float(learner.offset[i]), advantage=float(advantage[i]),
            adoption_probability=row['t_adoption_propensity'], policy_versions=row['policy_versions'],
            raw_reward=row.get('reward_raw'), completed_e2e=row.get('e2e_completed'),
            holding=row['holding_cost'], switch=row['switch_cost']))
    return dict(samples=samples,proposals=len(rows),accepted=sum(s is not None for s in accepted),
                keep=sum(r['t_action']==0 for r in rows), effective=sum(t[1] is not None for t in credit),
                ipw_norm=norm(ipw,advantage),accepted_no_ipw_norm=norm(accepted,advantage),
                all_proposals_norm=norm(raw_scores,advantage),all_proposals_return_only_norm=norm(raw_scores,returns),
                advantage_rms=float(advantage.square().mean().sqrt()),return_rms=float(returns.square().mean().sqrt()))


def baseline_ds(env, case, l, recorder):
    holder = dict(previous=np.zeros((env.K,env.N),dtype=np.int64), records=[])
    def boundary(e,sim,p,phase):
        if phase=='start':
            recorder.begin(p,8 if p==8 else 0)
            holder['demand']=e.w.node_demand().copy()
        else:
            elapsed=time.perf_counter()-recorder.start
            if elapsed>recorder.plan['max_seconds_per_GS']:
                raise TimeoutError(f'Baseline D/S GS {p} exceeded the registered synchronous cost')
            holder['records'].append((sim.dispatch_counts-holder['previous'],holder['demand'],elapsed))
            holder['previous']=sim.dispatch_counts.copy()
            holder['sim']=sim
    updates = at.PeriodUpdates(l.cfg,l.s,l.sreplay,1)
    ds_audit = {}
    rows, credit, transitions = at.episode(l.cfg,env,l.d,l.s,l.gate,case['scene'],case['split'],1,
        control=at.RolloutControl(environment_seed=case['population'],decoder_seed=case['decoder']),
        period_updates=updates,d_audit=ds_audit,boundary=boundary,profile=True,simulator_factory=jt.ExecutionFeedbackSimulator)
    for p,(row,(counts,demand,elapsed)) in enumerate(zip(rows,holder['records'],strict=True),1):
        row_stats(row,counts,demand,env,p,'EXP116-DS',dict(D=0,S=row['s_policy_version'],T=0))
        append(recorder.path/'attempts.jsonl',[dict(gs=p,state='executed',wall_seconds=elapsed,
                                                   events=row['events'],active_matrix=row['active_matrix'])])
        row['pilot_seconds']=elapsed
        row['t_action']=None
        row['candidate_matrix']=row['proposed_matrix']
        row['candidate_executed']=True
        recorder.raw(row)
    log=at.update(l.cfg,l.d,l.s,l.dopt,l.sreplay,l.gate,l.gopt,rows,credit,transitions,1,0,
                  period_updates=updates,d_audit=ds_audit,d_credit_offset=l.offset)
    l.steps=8;l.d_updates=1;l.value_updates=1;l.episodes=1
    recorder.update(8,dict(D=1,S=l.s.updates,T=0,details=log))
    ds_cost=sum(r['holding_cost']+r['switch_cost'] for r in rows)
    ds_delay=sum(sum(r['penalized_delays']) for r in rows)
    ds_reward=-sum(r['reward_raw'] for r in rows)
    l.t.scales=dict(C0=21*ds_cost,P0=21*ds_delay,A0=21*ds_reward,bA=-1/167,mean_cost_C0=1/167,
                    mean_P_P0=1/167,b0=-2/167,source='first eight physical DS windows')
    return rows


def train_arm(is_joint, plan, path, *, credit_rule=None, frozen_checkpoint=None):
    case=dict(plan['case']);rec=Recorder(path,plan)
    audited=credit_rule is not None
    if audited and not is_joint or frozen_checkpoint is not None and not audited:
        raise ValueError('Controlled D credit requires the continuous training organization')
    train_joint=is_joint and frozen_checkpoint is None
    cpu_start=time.process_time()
    l=ms.Learners(plan.get('train_seed',SEED),arm='multi',execution_feedback=is_joint,
                  configuration_seed=plan.get('configuration_seed',CONFIGURATION_SEED))
    frozen_digest = None
    if frozen_checkpoint is not None:
        checkpoint=torch.load(frozen_checkpoint,map_location='cpu',weights_only=False)
        if checkpoint['source']!=plan['source_commit']:
            raise ValueError('Frozen model is outside the registered source')
        l.restore(checkpoint['model'])
        frozen_digest=ms.digest(l.state())
        initial_s_actions=l.s.actions
    initial=l.hashes()
    if frozen_checkpoint is None:
        publish(path/'initial.pt',dict(source=plan['source_commit'],model=l.state()))
    env=ms._world(case,plan['candidate'])
    ds_rows=[] if is_joint else baseline_ds(env,case,l,rec)
    if not is_joint:
        case=dict(case,demand_offset=8)
        env=ms._world(case,plan['candidate'])
    horizon=case['slots'] if audited else 32 if is_joint else 24
    scale=168*env.cost['delay_weight']*env.c.latency_ref_seconds
    if train_joint:
        l.t.scales.update(A0=scale,b0=-1/168,unsealed=False)
    sim=None;ctx=timing.context();previous=None;cohort=None;t_pending=None;recorded=0
    rows=[];credit=[];credit_rewards=[];t_released=[];slog=[]
    raw_scores=[]
    updater=at.PeriodUpdates(l.cfg,l.s,l.sreplay,1) if train_joint else None
    for p in range(1,horizon+1):
        gs=p+len(ds_rows)
        rec.begin(gs,8 if p==horizon else 0)
        demand=env.w.node_demand()
        if sim is not None:
            env.old=sim.deployment.copy();sim.refresh_pressure()
        versions=dict(D=l.d_updates,S=l.s.version,T=l.t.updates)
        if is_joint:
            fx=execution_feedback(env,previous,demand,l.s.version)
            with torch.set_grad_enabled(train_joint):
                value=l.gate(at.macro_state(env,sim,demand,ctx['previous'],p-1,horizon))[1]
                mean=l.d.mean_from_features(l.d.features(env),fx)
                draw=mean.detach()
                if train_joint:
                    draw=draw+l.cfg.sigma*torch.as_tensor(l.drng.normal(size=mean.shape),dtype=mean.dtype)
                    logp=torch.distributions.Normal(mean,l.cfg.sigma).log_prob(draw).sum()
            candidate=at.decode_placement(l.cfg,env,draw.numpy(),case['decoder']).matrix
            obs,audit=(timing.observation_for_candidate(env,sim,ctx,p,l.d,candidate,demand)
                       if sim is not None else (None,None))
        else:
            info=timing.observation(env,sim,ctx,p,case,(l.cfg,l.d,l.s,l.gate))
            candidate,obs,audit=info['candidate'],info['x'],info['audit']
        if obs is not None:
            obs=[*obs,(horizon+1-p)/167]
        if t_pending is not None:
            push_t(l.t,t_pending,obs)
        eps=l.t.epsilon() if p>1 and frozen_checkpoint is None else 0.
        action,q,explored=l.t.act(obs,eps) if p>1 else (1,None,False)
        if p>1 and frozen_checkpoint is None:l.t.decisions+=1
        adopt=1. if p==1 else (1.-eps)*int(int(np.argmax(q))==1)+eps/2
        old=env.old.copy()
        sim,row,requests,counts=physical_window(env,sim,l,case,p,horizon,candidate if action else None,
            gs,online=train_joint,recorded=recorded,previous=ctx['previous'])
        expected_matrix=at.matrix_hex(candidate if action else old)
        if row['active_matrix']!=expected_matrix:
            raise AssertionError('The physical matrix differs from the accepted decision')
        rec.complete(gs,row)
        phase=('EXP129-frozen' if frozen_checkpoint is not None else 'EXP129-train') if audited else (
            'EXP128-joint' if is_joint else 'EXP116-T')
        row_stats(row,counts,demand,env,gs,phase,versions)
        was_changed=row['active_matrix']!=at.matrix_hex(old)
        if was_changed:ctx.update(anchor=demand.copy(),changed=p)
        if action:ctx['executed']=p
        ctx['previous']=demand.copy()
        row.update(candidate_matrix=at.matrix_hex(candidate),candidate_executed=bool(action),
            actual_deployment_change=was_changed,t_action=action if p>1 else None,t_eps=eps,t_q=q,
            t_explored=explored,t_adoption_propensity=adopt,timing_audit=audit)
        if previous is not None:timing.settle(env,previous,cohort)
        if p==horizon:timing.settle(env,row,requests)
        rho,cost,release=jt.release_credit(row,previous,p==horizon,l.cfg.gamma)
        row.update(execution_credit_D=rho if is_joint else None,execution_credit_T=None,
                   feedback_source_GS=gs-1 if is_joint and p>1 else None)
        descriptor=dict(D=versions['D'],S=versions['S'],execution='joint' if is_joint else 'staged')
        if p>1 and frozen_checkpoint is None:
            fields=t_fields(obs,action,row,previous,case,p,horizon,l.t.decisions,cost,release,sim)
            row['execution_credit_T']=l.t.utilities([VersionedTransition(**fields,next_obs=[0.]*74)])[0]
            t_released.append(row['execution_credit_T'])
            t_pending=(descriptor,fields)
            if p==horizon:
                push_t(l.t,t_pending,[0.]*74)
                t_pending=None
        terminal_count=0
        if train_joint:
            score=jt.proposal_score(logp,bool(action),adopt,credit_rule or 'accepted-ipw')
            row.update(d_latent=draw.tolist(),d_logp=float(logp.detach()),
                       D_credited_sample=score is not None,feedback_features_nonzero=int(fx.count_nonzero()))
            # Original final Replay insertion excludes still-pending tail jobs.
            if p==horizon:
                terminal_count=sum(r.finish is None and r.pending is not None for r in sim.requests)
                if terminal_count:del sim.transitions[-terminal_count:]
            slog.append(updater.advance(sim.transitions,gs))
            recorded+=len(sim.transitions);sim.transitions.clear();updater.cursor=0
            credit.append((None,score,value))
            if audited:raw_scores.append(logp)
            credit_rewards.append(rho)
            l.steps=gs
        if previous is not None:rec.raw(previous)
        if p==horizon:rec.raw(row)
        rows.append(row)
        previous=row;cohort=requests
        if p%8!=0 or frozen_checkpoint is not None:
            continue
        d_log={};t_logs=[]
        if is_joint:
            with torch.no_grad():
                x=at.macro_state(env,sim,env.w.node_demand(),demand,p,horizon)
                bootstrap=0. if p==horizon else float(l.gate(x)[1])
            targets=jt.bootstrap_returns(credit_rewards,l.cfg.gamma,bootstrap)
            d_detail=d_block_diagnostics(rows[-8:],raw_scores,credit,targets,l) if audited else None
            d_log=at.update(l.cfg,l.d,l.s,l.dopt,l.sreplay,l.gate,l.gopt,rows[-8:],credit,[],p//8,l.d_updates,
                period_updates=updater,d_credit_offset=l.offset,return_targets=targets,audit_candidate_gradients=audited)
            if audited:
                d_log['execution_credit_audit']=d_detail
                assert d_log['d_samples']==d_detail['effective']
                raw_scores=[]
            l.d_updates=d_log['d_updates'];l.value_updates+=1
            credit=[];credit_rewards=[]
        if len(l.t.eligible()) >= (8 if is_joint else 64):
            for _ in range(4 if is_joint else min(16,2*len(l.t.eligible()))):
                t_logs.append(l.t.update())
        for model in (l.d,l.s.online,l.t.online,l.gate):
            if not all(torch.isfinite(param).all() for param in model.parameters()):
                raise FloatingPointError('Nonfinite trained parameter')
        rec.update(gs,dict(counts=l.counts(),D=d_log,S=slog,T=t_logs,excluded_terminal_S=terminal_count,
            physical_micro=sim.now,unsettled_T_step=t_pending is not None))
        slog=[]
        if p==16:
            payload=dict(L=l,e=env,sim=sim,ctx=ctx,next_period=p+1,prepared=None,previous=previous,cohort=cohort,
                         pending=t_pending,updater=updater,recorded=recorded)
            resumed=save_roundtrip(path/'resume.g16.pkl',plan,payload)
            l,env,sim,ctx,previous,cohort,t_pending,updater,recorded=(resumed[k] for k in
                ('L','e','sim','ctx','previous','cohort','pending','updater','recorded'))
            rows[-1]=previous
    if is_joint:
        actual=sum(l.cfg.gamma**i*r['execution_credit_D'] for i,r in enumerate(rows))
        expected=sum(l.cfg.gamma**i*r['reward_raw'] for i,r in enumerate(rows))
        assert np.isclose(actual,expected,atol=1.e-8)
        total_t=(sum(r['reward_raw'] for r in rows)+rows[0]['holding_cost']+rows[0]['switch_cost'])/scale
        if frozen_checkpoint is None:
            assert np.isclose(sum(t_released),total_t,atol=1.e-10)
    else:
        actual=expected=None
        assert all(l.hashes()[k] == initial[k] for k in ('T','T_target')) and l.t.updates==0
    if frozen_checkpoint is None:
        publish(path/'last.pt',dict(source=plan['source_commit'],model=l.state(),pilot_GS=horizon if audited else 32))
    else:
        l.s.actions=initial_s_actions
        if ms.digest(l.state())!=frozen_digest:
            raise AssertionError('Frozen evaluation changed the learning state')
    return dict(initial=initial, final=l.hashes(), counts=l.counts(), attempted=rec.attempts, actual_T_decisions=len(rows)-1,
        T_adopt=sum(r['t_action']==1 for r in rows), T_keep=sum(r['t_action']==0 for r in rows),
        D_raw_discount_error=actual-expected if is_joint else None, seconds=time.perf_counter()-rec.root_ticks,
        process_cpu_seconds=time.process_time()-cpu_start,
        checkpoint_sha256={p.name:sha(p) for p in path.glob('*.pt')},
        resume_sha256=sha(path/'resume.g16.pkl') if frozen_checkpoint is None else None,
        frozen_state_unchanged=True if frozen_checkpoint is not None else None)


def capped_solver(solver, seconds):
    def call(*args, **kwargs):
        kwargs['options']=dict(kwargs.get('options') or {},time_limit=seconds)
        result=solver(*args,**kwargs)
        if result.status==1:
            raise TimeoutError(str(result.message))
        return result
    return call


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('command',choices=('preflight','run'))
    args=parser.parse_args()
    torch.set_num_threads(1)
    plan=registration()
    ROOT.mkdir(parents=True,exist_ok=True)
    if args.command=='preflight':
        protected()
        estimate=preflight(plan)
        write(ROOT/'preflight.json',dict(plan=plan,**estimate))
        print(json.dumps(estimate,ensure_ascii=False))
        return
    with run_lock(ROOT):
        sealed=read(ROOT/'preflight.json')
        assert sealed['plan']==plan, 'Source or protocol changed after the preflight'
        protected_before=protected()
        run=ROOT/'registered'
        run.mkdir(exist_ok=False)
        ms.ROOT=run
        results={}
        write(run/'protocol.json',plan)
        for arm in ('EXP116','EXP128'):
            path=run/arm;path.mkdir()
            try:
                with patch.object(placement,'linprog',capped_solver(placement.linprog,plan['lp_mip_seconds'])), \
                     patch.object(placement,'milp',capped_solver(placement.milp,plan['lp_mip_seconds'])):
                    results[arm]=train_arm(arm=='EXP128',plan,path)
            except Exception as error:
                failure=dict(type=type(error).__name__,error=str(error),trace=traceback.format_exc())
                write(path/'failure.json',failure)
                results[arm]=failure
            write(run/'results.json',results)
        assert protected()==protected_before
        write(run/'protected_sha256.json',protected_before)
        print(json.dumps(results,ensure_ascii=False))


if __name__=='__main__':
    main()
