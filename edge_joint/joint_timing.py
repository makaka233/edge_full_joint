"""EXP100 supplement: existing EXP093 learners on a continuous physical episode.

D retains its structured Gaussian actor, small existing baseline and calibrated
policy gradient. Only its return boundary is extended with a causal bootstrap.
T keeps EXP100's normalized finite-task DDQN; S keeps original stage rewards.
"""
from dataclasses import asdict, replace
from copy import deepcopy
from types import SimpleNamespace
import time
import numpy as np
import torch

from scripts import exp093_run as r, exp093_learning as ds, exp088_run as timing
from scripts.exp090_run import statistics
from edge_joint import adaptive_training as at
from edge_joint.continuous_timing import ContinuousTiming
from edge_joint.constrained_timing import Transition
from edge_joint.inventory_joint import replay_snapshot, restore_replay
from edge_joint.adaptive_storage import random_state, restore_random


H = 168


def key(*parts): return r.stable_seed('EXP100-JOINT-v1', *parts)


def bootstrap_returns(rewards, gamma, bootstrap):
    answer=[];v=float(bootstrap)
    for reward in reversed(rewards):
        v=float(reward)+gamma*v;answer.append(v)
    return torch.tensor(answer[::-1],dtype=torch.float32)


class ExecutionFeedbackSimulator(r.ForkableMeasuredSimulator):
    """Passive stage/node counters on the original ready and dispatch path."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.dispatch_counts = np.zeros(self.deployment.shape, dtype=np.int64)

    def ready(self, request, previous=None):
        stage = self.c.services[request.arrival.service][request.index]
        super().ready(request, previous)
        self.dispatch_counts[stage, request.destination] += 1


def release_credit(row, previous, terminal, gamma):
    """Apply each original delay/cost exactly once, on its causal release."""
    delay = (0. if previous is None else previous['delay_cost'])
    final_delay = row['delay_cost'] if terminal else 0.
    cost = row['holding_cost'] + row['switch_cost']
    return -(cost + delay / gamma + final_delay), cost, delay + final_delay


def adopted_score(log_probability, executed, probability):
    """Inverse propensity term for D's intervention on the current install."""
    if not 0. < probability <= 1.:
        raise ValueError('Invalid adoption propensity for an explored policy')
    return log_probability / probability if executed else None


def proposal_score(log_probability, adopted, probability, rule):
    if rule == 'accepted-ipw':
        return adopted_score(log_probability, adopted, probability)
    if rule == 'joint-proposals':
        return log_probability
    raise ValueError(f'Unknown D credit rule: {rule}')


class Learners:
    def __init__(self,seed,scales):
        self.seed=seed;self.cfg=r.settings(seed)
        self.d,self.s,self.dopt,self.sreplay,self.gate,self.gopt=at.components(self.cfg)
        self.t=ContinuousTiming(key(seed,'network'),key(seed,'sampling'),key(seed,'behavior'),'B',scales)
        self.drng=np.random.default_rng(key(seed,'D-sampling'))
        self.srng=np.random.default_rng(key(seed,'S-replay'))
        self.offset=torch.zeros(8);self.steps=0;self.episodes=0;self.d_updates=0;self.value_updates=0
        assert self.s.updates==0 and self.t.updates==0 and not len(self.sreplay) and not len(self.t.replay)
        assert not self.dopt.state and not self.gopt.state and not self.s.optimizer.state and not self.t.optimizer.state
        assert r.old.weights_digest(self.s.online.state_dict())==r.old.weights_digest(self.s.target.state_dict())

    def hashes(self):
        return dict(**r.hashes(self.d,self.s),T=r.old.weights_digest(self.t.online.state_dict()),
                    T_target=r.old.weights_digest(self.t.target.state_dict()),baseline=r.old.weights_digest(self.gate.state_dict()))

    def counts(self):
        return dict(episodes=self.episodes,steps=self.steps,D=self.d_updates,baseline=self.value_updates,
                    S=self.s.updates,T=self.t.updates,T_decisions=self.t.decisions,
                    S_replay=len(self.sreplay),T_replay=len(self.t.replay))

    def state(self):
        return dict(d=self.d.state_dict(),s=self.s.state_dict(),s_actions=self.s.actions,dopt=self.dopt.state_dict(),
                    gate=self.gate.state_dict(),gopt=self.gopt.state_dict(),sreplay=replay_snapshot(self.sreplay),
                    t=self.t.state(),drng=self.drng.bit_generator.state,srng=self.srng.bit_generator.state,
                    rng=random_state(),offset=self.offset,steps=self.steps,episodes=self.episodes,
                    d_updates=self.d_updates,value_updates=self.value_updates,hashes=self.hashes())

    def restore(self,z):
        self.d.load_state_dict(z['d']);self.s.load_state_dict(z['s']);self.s.actions=z['s_actions']
        self.dopt.load_state_dict(z['dopt']);self.gate.load_state_dict(z['gate']);self.gopt.load_state_dict(z['gopt'])
        self.sreplay.data=[];restore_replay(self.sreplay,z['sreplay']);self.t.restore(z['t'])
        self.drng.bit_generator.state=z['drng'];self.srng.bit_generator.state=z['srng']
        self.offset=z['offset'].clone();self.steps=z['steps'];self.episodes=z['episodes']
        self.d_updates=z['d_updates'];self.value_updates=z['value_updates'];restore_random(z['rng'])
        assert self.hashes()==z['hashes']


def prepare(learners,e,sim,ctx,p,c,train):
    e.w.t=(p-1)*24
    if sim is not None:e.old=sim.deployment.copy();sim.refresh_pressure()
    demand=e.w.node_demand();base=learners.d.features(e)
    x=at.macro_state(e,sim,demand,ctx['previous'],p-1,H)
    value=learners.gate(x)[1]
    tick=time.perf_counter()
    mean=learners.d.mean_from_features(base)
    draw=mean.detach()
    if train:draw=draw+learners.cfg.sigma*torch.as_tensor(learners.drng.normal(size=mean.shape),dtype=mean.dtype)
    logp=torch.distributions.Normal(mean,learners.cfg.sigma).log_prob(draw).sum() if train else None
    candidate=at.decode_placement(learners.cfg,e,draw.numpy(),c['decoder']).matrix
    seconds=time.perf_counter()-tick
    assert candidate.shape==(28,32) and candidate.any(1).all() and np.all(candidate.T@e.spec<=e.capacity+1e-8)
    obs=None;audit={}
    if sim is not None:
        raw,audit=timing.features(e,sim,demand,candidate,ctx,p)
        prior=[q for q in sim.requests if (p-2)*24<=q.arrival.time<(p-1)*24]
        complete=[q for q in prior if q.finish is not None and q.finish<=sim.now]
        stats=[len(prior),len(prior)-len(complete),sum(q.finish-q.arrival.time for q in complete)]
        phase=e.w.macro_time/86400*2*np.pi
        obs=np.r_[timing.compact48(raw),np.sin(phase),np.cos(phase),timing.slog(stats),(169-p)/167].astype(np.float32).tolist()
        assert len(obs)==54 and np.isfinite(obs).all()
        audit.update(previous_cohort_total=stats[0],previous_cohort_unfinished=stats[1],
                     deployment_age_seconds=(p-ctx['changed'])*7200,command_age_seconds=(p-ctx['executed'])*7200)
    return dict(candidate=candidate,obs=obs,audit=audit,demand=demand,logp=logp,value=value,
                latent=draw.tolist(),mean=mean.detach().tolist(),macro=x.tolist(),seconds=seconds)


def run_episode(plan,c,L,train,policy,emit,stop_after=None,learn_t=True,
                audit_candidate_gradients=False,freeze_t_replay=False,learn_d=True,learn_s=True):
    """One 168-step episode; stop_after is ONLY the discarded nonterminal smoke."""
    tick=time.perf_counter();start_hash=L.hashes();start_counts=L.counts();start_step=L.steps
    e=r.world(c,plan['candidate']);ctx=timing.context();sim=None;rows=[];cohorts=[]
    batch_credit=[];batch_rows=[];batch_rewards=[];t_pending=None;t_raw=[];t_new=0
    s_recorded=0;s_metrics=[];updates=[];rewards_d=[];rewards_t=[];gamma=L.cfg.gamma
    for p in range(1,(stop_after or H)+1):
        prepared=prepare(L,e,sim,ctx,p,c,train)
        if t_pending is not None:
            t_pending.next_obs=prepared['obs'];t_raw.append(t_pending)
            if train and not freeze_t_replay:L.t.add([t_pending]);L.t.factual_clock+=1;t_new+=1
            t_pending=None
        epsilon=L.t.epsilon() if train else 0.
        action,q,explored=(1,None,False) if p==1 else L.t.act(prepared['obs'],epsilon)
        if p>1 and policy in ('2h','24h','keep'):action=int(policy=='2h' or policy=='24h' and (p-1)%12==0)
        if train and p>1:L.t.decisions+=1
        gs=start_step+p
        epsilon_s=max(.05,.25-.20*(gs-1)/(L.cfg.epsilon_steps-1)) if train else 0.
        target=prepared['candidate'] if p==1 or action else None
        matrices=[None]*(p-1)+[target];holder=[]
        def boundary(env,physical,period,phase):
            if phase=='end':holder.append(physical)
        old=e.old.copy();first=len(sim.requests) if sim else 0
        before_decisions=sim.decisions if sim else 0
        emit('physical_start',dict(period=p,global_step=gs,train=train,tail=8 if p==H else 0))
        physical_tick=time.perf_counter()
        with torch.no_grad():
            rr=at.episode(replace(L.cfg,periods=p,freeze_ds=not train),e,L.d,L.s,L.gate,c['scene'],c['split'],c['index']+1,
                recorded_matrices=matrices,continuation=(p-1,sim) if sim else None,
                control=at.RolloutControl(environment_seed=c['population'],sample_d=False,epsilon=epsilon_s,
                                          fixed_decoder_key=c['decoder'],observe_period=1),
                boundary=boundary,profile=True,simulator_factory=r.ForkableMeasuredSimulator,finalize=p==H,
                external_collection=at.ExternalCollection(gs,H,ctx['previous'],s_recorded) if train else None)[0]
        assert len(rr)==1;sim=holder[0];row=rr[0];current=sim.requests[first:]
        assert sim.now==p*24+(8 if p==H else 0)
        emit('physical_end',dict(period=p,global_step=gs,train=train,tail=8 if p==H else 0,
             events=row['events'],seconds=time.perf_counter()-physical_tick,inflight=sim.active_requests))
        # S keeps dispatched-stage age/version even when completed after a batch boundary.
        if train:
            for tr in sim.transitions:
                tag=sim.dispatch_tags.pop((tr.request_id,tr.stage_index),None)
                if tag is not None:tr.version,tr.collection_step,tr.window_index=tag
            s_recorded+=len(sim.transitions);L.sreplay.add(sim.transitions);sim.transitions.clear();L.sreplay.prune(gs)
        if rows:timing.settle(e,rows[-1],cohorts[-1])
        if p==H:timing.settle(e,row,current)
        changed=not np.array_equal(old,sim.deployment)
        if p==1 or changed:ctx['anchor']=prepared['demand'].copy();ctx['changed']=p
        if p==1 or action:ctx['executed']=p
        ctx['previous']=prepared['demand'].copy()
        assert changed or row['switch_cost']==0
        row.update(t_action=None if p==1 else action,q_centered=q,t_epsilon=epsilon,t_explored=explored,
            candidate_matrix=at.matrix_hex(prepared['candidate']),candidate_decode_seconds=prepared['seconds'],
            timing_observation=prepared['obs'],timing_audit=prepared['audit'],macro_state=prepared['macro'],
            d_latent=prepared['latent'],d_mean=prepared['mean'],d_logp=float(prepared['logp'].detach()) if train else None,
            updates_at_action=L.counts(),actual_global_step=gs)
        rows.append(row);cohorts.append(current)
        cost=row['holding_cost']+row['switch_cost']
        prior_delay=rows[-2]['delay_cost'] if p>1 else 0.
        # D keeps gamma=.99 and its original reward, with exact causal shift.
        rd=-cost-prior_delay/gamma-(row['delay_cost'] if p==H else 0.)
        row['D_reward_causal']=rd;rewards_d.append(rd)
        if p>1:
            released=[rows[-2]]+([row] if p==H else [])
            assert all(sim.now>=z['score_deadline'] for z in released)
            P=sum(sum(z['penalized_delays']) for z in released);N=sum(z['requests'] for z in released)
            t_pending=Transition(prepared['obs'],action,[0.]*54,p==H,p,169-p,cost,P,N,
                 sum(z['delay_cost'] for z in released),c['id'],'factual',prepared['audit']['deployment_age_seconds']/3600,
                 prepared['audit']['command_age_seconds']/3600,L.t.decisions if train else p-1,
                 observation_available_micro=(p-1)*24,credit_available_micro=sim.now)
            utility=L.t.utilities([t_pending])[0];rewards_t.append(utility)
            row.update(T_utility=utility,released_P=P,released_N=N,released_cohorts=[z['period'] for z in released],
                       credit_available_micro=sim.now)
            if p==H:
                t_raw.append(t_pending)
                if train and not freeze_t_replay:L.t.add([t_pending]);L.t.factual_clock+=1;t_new+=1
                t_pending=None
        else:row.update(T_utility=None,released_P=0.,released_N=0,released_cohorts=[],credit_available_micro=sim.now)
        emit('step',dict(period=p,row={k:v for k,v in row.items() if k not in ('cpu','wired','wireless')},
                        previous_scored=rows[-2] if p>1 else None))
        if train:
            L.steps=gs;batch_credit.append((None,prepared['logp'],prepared['value']));batch_rows.append(row);batch_rewards.append(rd)
            if p%8==0:
                # Only demand/state, no second candidate draw and no extra arrival/physical step.
                if p==H:bootstrap=0.
                else:
                    e.old=sim.deployment.copy();sim.refresh_pressure()
                    with torch.no_grad():bootstrap=float(L.gate(at.macro_state(e,sim,e.w.node_demand(),ctx['previous'],p,H))[1])
                returns=bootstrap_returns(batch_rewards,gamma,bootstrap)
                before=L.hashes()
                changes=dict(frozen=True)
                if learn_d:
                    changes=at.update(L.cfg,L.d,L.s,L.dopt,L.sreplay,L.gate,L.gopt,batch_rows,batch_credit,[],
                        L.d_updates+1,L.d_updates,period_updates=SimpleNamespace(online_start=at.parameters(L.s.online),
                           target_start=at.parameters(L.s.target),cursor=0,metrics=[],budget=0),
                        d_credit_offset=L.offset,return_targets=returns,audit_candidate_gradients=audit_candidate_gradients)
                    L.d_updates+=1;L.value_updates+=1
                count_s=8*len(batch_rows) if learn_s and len(L.sreplay)>=L.cfg.s_batch else 0
                sm=[]
                for _ in range(count_s):sm.append(L.s.update(L.sreplay.sample(L.cfg.s_batch,gs,L.srng)))
                if count_s:L.s.version+=1
                count_t=min(16,2*t_new) if learn_t and len(L.t.replay)>=64 else 0
                for _ in range(count_t):emit('T_update',L.t.update())
                t_new=0
                detail=dict(period=p,global_step=gs,D=changes,D_updates=int(learn_d),baseline_updates=int(learn_d),bootstrap=bootstrap,terminated=p==H,
                    return_targets=returns.tolist(),rewards=batch_rewards.copy(),S_updates=count_s,T_updates=count_t,
                    S_loss=float(np.mean([z['s_loss'] for z in sm])) if sm else None,counts=L.counts(),
                    before=before,after=L.hashes(),KEEP_candidates=sum(z['action']=='KEEP' for z in batch_rows),
                    candidate_count=len(batch_rows),T_pending=t_pending is not None,
                    queues_preserved=True,physical_time=sim.now)
                if learn_d:assert detail['after']['D']!=before['D'] and detail['after']['baseline']!=before['baseline']
                else:assert detail['after']['D']==before['D'] and detail['after']['baseline']==before['baseline']
                if not learn_s:assert detail['after']['S_online']==before['S_online'] and detail['after']['S_target']==before['S_target']
                updates.append(detail);emit('update',detail)
                batch_rows=[];batch_credit=[];batch_rewards=[]
    if stop_after:
        return dict(complete=False,smoke=True,steps=stop_after,counts=L.counts(),before=start_hash,after=L.hashes(),
                    inflight=sim.active_requests,tail=0,seconds=time.perf_counter()-tick,
                    pending_T=t_pending is not None,physical_now=sim.now,updates=updates)
    assert t_pending is None and len(t_raw)==167
    for tr in t_raw:
        assert tr.terminated == (tr.period==H)
        if not tr.terminated:
            assert tr.next_obs==rows[tr.period]['timing_observation']
    ledger=ds.attach_real_completions(rows,sim);m=statistics(rows,ledger,sim.active_requests)
    d_actual=sum(gamma**i*v for i,v in enumerate(rewards_d))
    d_expected=sum(gamma**i*z['reward_raw'] for i,z in enumerate(rows))
    C=m['total'];P=m['penalized_sum'];c1=rows[0]['holding_cost']+rows[0]['switch_cost']
    u_expected=-(C-c1)/L.t.scales['C0']-P/L.t.scales['P0']
    assert np.isclose(d_actual,d_expected,atol=1e-7,rtol=1e-9)
    assert np.isclose(sum(rewards_t),u_expected,atol=1e-9,rtol=1e-9)
    assert sorted(v for z in rows for v in z['released_cohorts'])==list(range(1,H+1))
    assert sum(z.released_N for z in t_raw)==m['requests']
    if train:L.episodes+=1
    else:assert L.hashes()==start_hash and L.counts()==start_counts
    m.update(utility=u_expected,candidate_calls=H,candidate_seconds=sum(z['candidate_decode_seconds'] for z in rows),
             completion_rate=m['completed']/m['requests'])
    return dict(complete=True,case=c,train=train,policy=policy,rows=rows,ledger=ledger,metrics=m,
        T_components=[asdict(z) for z in t_raw],counts=L.counts(),before=start_hash,after=L.hashes(),
        trace_hash=r.fp([[q[k] for k in ('id','arrival','service','access')] for q in ledger]),
        D_credit_error=d_actual-d_expected,T_credit_error=sum(rewards_t)-u_expected,
        seconds=time.perf_counter()-tick,updates=updates)
