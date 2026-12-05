"""EXP124 continuous D/S/T collection on the unchanged EXP116 event engine.

Only this opt-in path trains. A macro boundary is never a physical terminal.
"""
from __future__ import annotations
import argparse
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import replace
from datetime import datetime, timezone, timedelta
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

import cloudpickle
import numpy as np
import torch

from edge_joint import adaptive_training as at, matched_service as m
from edge_joint.adaptive_storage import random_state, restore_random
from edge_joint.inventory_joint import replay_snapshot, restore_replay, parameters
from edge_joint.lifecycle_learning import PlannedPlacementPolicy
from edge_joint.joint_value import extract_state
from edge_joint.core_value import CoreValue
from edge_joint.core_deployment import PairPlacementPolicy
from edge_joint.system_scheduler import SystemSchedulingAgent, cohort_accounting
from edge_d.world import stable_seed
from scripts import exp088_run as old, exp106_physics as fingerprints
from scripts import exp112_checkpoint_io as io
from scripts.exp090_run import statistics

ROOT=Path('runs/results/EXP124')
GAMMA=.99
BLOCK=8


def now():return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds')
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()
def serial(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,torch.Tensor):return x.detach().cpu().tolist()
    raise TypeError(type(x).__name__)
def write(p,z):
    io.LOG=ROOT/'io_events.jsonl'
    data=json.dumps(z,ensure_ascii=False,allow_nan=False,default=serial).encode('utf8')
    io.atomic(Path(p),lambda f:f.write(data))
def append(p,z):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('a',encoding='utf8') as f:
        f.write(json.dumps(z,ensure_ascii=False,allow_nan=False,default=serial)+'\n');f.flush();os.fsync(f.fileno())
def compressed_append(p,z):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with gzip.open(p,'at',encoding='utf8') as f:
        f.write(json.dumps(z,ensure_ascii=False,allow_nan=False,default=serial)+'\n')
def tensor_hash(state):return m.c.r.old.weights_digest(state)


@contextmanager
def worker_lock():
    import msvcrt
    ROOT.mkdir(parents=True,exist_ok=True)
    with (ROOT/'worker.lock').open('a+b') as f:
        if f.tell()==0:f.write(b'0');f.flush()
        f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        try:yield
        finally:f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)


def configure():
    """Relocate every potentially writing legacy global before creating worlds."""
    from scripts import exp115_parallel
    torch.set_num_threads(1)
    m.ROOT=ROOT/'worlds';exp115_parallel.ROOT=m.ROOT;m.install('multi')
    io.LOG=ROOT/'io_events.jsonl'


def verify_execution():
    seal=read(ROOT/'execution_seal.json')
    assert seal['protocol_sha256']==sha(ROOT/'protocol.json'),'Protocol differs from execution seal'
    for filename,digest in seal['files'].items():
        assert sha(filename)==digest,'Execution source differs from seal: '+filename
    return sha(ROOT/'execution_seal.json')


def write_guard():
    import tempfile
    sys.dont_write_bytecode=True
    allowed=ROOT.resolve();tmp=allowed/'tmp';tmp.mkdir(parents=True,exist_ok=True)
    os.environ['TMP']=os.environ['TEMP']=str(tmp);tempfile.tempdir=str(tmp)
    os.environ['TORCHINDUCTOR_CACHE_DIR']=str(tmp/'torchinductor')
    def check(path):
        if isinstance(path,(str,bytes,Path)):
            q=Path(os.fsdecode(path)).resolve()
            if not q.is_relative_to(allowed):raise PermissionError('EXP124 outside-output write: '+str(q))
    def hook(event,args):
        if event=='open':
            path,mode,flags=args
            if (mode and any(c in mode for c in 'wax+')) or flags & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND):check(path)
        elif event in ('os.remove','os.rmdir','os.mkdir'):check(args[0])
        elif event in ('os.rename','os.replace'):check(args[0]);check(args[1])
    sys.addaudithook(hook)


def charge(job,period,start,tail=0,**kw):
    protocol=read(ROOT/'protocol.json')
    f=ROOT/'physical_budget.json'
    b=read(f) if f.exists() else dict(attempted=0,completed=0,tail_attempted=0,tail_completed=0,D=0,S=0,T=0,jobs={},completed_jobs={})
    b.setdefault('completed_jobs',{})
    if start:
        assert b['attempted']<protocol['hard_cap_gs'],'Global physical hard cap reached'
        assert b['jobs'].get(job,0)<protocol['job_caps'][job],(job,'physical cap')
        b['jobs'][job]=b['jobs'].get(job,0)+1
    else:b['completed_jobs'][job]=b['completed_jobs'].get(job,0)+1
    b['attempted' if start else 'completed']+=1
    b['tail_attempted' if start else 'tail_completed']+=tail
    write(f,b)
    z=dict(job=job,period=period,start=start,tail=tail,at=now(),**kw)
    append(ROOT/'physical_attempts.jsonl',z);write(ROOT/'progress.json',z)


def record_gradients(d,s,t):
    f=ROOT/'physical_budget.json';b=read(f)
    for key,value in [('D',d),('S',s),('T',t)]:b[key]+=int(value)
    write(f,b)


def causal_reward(cost,previous_delay,current_delay=0.,terminal=False,gamma=GAMMA):
    """Exact delayed-accounting transformation, not a changed physical reward."""
    return -float(cost)-float(previous_delay)/gamma-(float(current_delay) if terminal else 0.)


def nstep_targets(rewards,bootstrap,gamma=GAMMA):
    answer=[];value=float(bootstrap)
    for reward in reversed(rewards):
        value=float(reward)+gamma*value;answer.append(value)
    return list(reversed(answer))


class Learners:
    def __init__(self,seed,arm):
        # Legacy configuration registry has only the two mature seed keys. Its
        # settings differ only in seed; reuse frozen hyperparameters, never weights.
        self.seed=int(seed);self.arm=arm;self.cfg=replace(m.c.r.settings(20261113),seed=int(seed))
        self.d,self.s,_,self.replay,self.gate,_=at.components(self.cfg)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(stable_seed('EXP124-v1',seed,'D'));self.d=PlannedPlacementPolicy()
        self.dopt=torch.optim.Adam(self.d.parameters(),lr=self.cfg.d_lr)
        self.gate.requires_grad_(False)
        if arm in ('B','C'):
            self.d=PairPlacementPolicy(stable_seed('EXP124-v1',seed,'D'))
            self.dopt=torch.optim.Adam(self.d.parameters(),lr=self.cfg.d_lr)
        if arm=='C':
            legacy_config=self.s.config
            self.s=SystemSchedulingAgent(seed)
            self.s.config=legacy_config
        self.value=CoreValue(seed)
        self.drng=np.random.default_rng(stable_seed('EXP124-v1',seed,'D_sample'))
        self.trng=np.random.default_rng(stable_seed('EXP124-v1',seed,'T_sample'))
        self.supdates=at.PeriodUpdates(self.cfg,self.s,self.replay,1) if arm!='C' else None
        self.gs=self.d_updates=self.d_samples=self.t_decisions=self.s_completed=0
        self.pending=[]
    def counts(self):
        return dict(gs=self.gs,D=self.d_updates,D_candidates=self.d_samples,T=self.value.updates,T_decisions=self.t_decisions,
            macro_samples=self.gs,T_independent_samples=self.t_decisions,value_fitted_samples=self.value.samples,
            T_pending=len(self.pending),S=self.s.updates,S_actions=self.s.actions,
            S_completed=self.s.completed if self.arm=='C' else self.s_completed,
            S_replay=len(self.s.buffer) if self.arm=='C' else len(self.replay),S_version=self.s.version,
            S_trained_samples=self.s.trained_samples if self.arm=='C' else None)
    def hashes(self):
        return dict(D=tensor_hash(self.d.state_dict()),S=tensor_hash(self.s.online.state_dict()),
            S_target=tensor_hash((self.s.critic if self.arm=='C' else self.s.target).state_dict()),value=tensor_hash(self.value.online.state_dict()))
    def state(self):
        return dict(seed=self.seed,arm=self.arm,d=self.d.state_dict(),s=self.s.state_dict(),s_actions=self.s.actions,
            dopt=self.dopt.state_dict(),value=self.value.state(),replay=replay_snapshot(self.replay),
            drng=self.drng.bit_generator.state,trng=self.trng.bit_generator.state,
            srng=self.supdates.rng.bit_generator.state if self.supdates else None,sbudget=self.supdates.budget if self.supdates else 0,
            gs=self.gs,d_updates=self.d_updates,d_samples=self.d_samples,t_decisions=self.t_decisions,
            s_completed=self.s_completed,pending=self.pending,rng=random_state(),hashes=self.hashes())
    def restore(self,z):
        assert z['seed']==self.seed and z['arm']==self.arm
        self.d.load_state_dict(z['d']);self.dopt.load_state_dict(z['dopt'])
        self.s.load_state_dict(z['s']);self.s.actions=z['s_actions'];self.value.restore(z['value'])
        self.replay.data=[];restore_replay(self.replay,z['replay'])
        self.drng.bit_generator.state=z['drng'];self.trng.bit_generator.state=z['trng']
        if self.supdates:
            self.supdates.rng.bit_generator.state=z['srng'];self.supdates.budget=z['sbudget'];self.supdates.cursor=0
        for k in ('gs','d_updates','d_samples','t_decisions','s_completed','pending'):setattr(self,k,z[k])
        restore_random(z['rng']);assert self.hashes()==z['hashes']


def new_world(case,protocol):
    e=m.world(case,protocol['candidate'])
    assert e.tail==8 and e.cost['delay_weight']==10 and e.c.cpu_allocator=='finish_pf'
    assert e.N==32 and e.K==28 and len(e.w.directed)==104
    return dict(e=e,sim=None,case=case,rows=[],period=1,completed_transitions=0,previous_demand=None)


def prepare(s,L,train):
    e,sim,p=s['e'],s['sim'],s['period'];e.w.t=(p-1)*24
    if sim is not None:e.old=sim.deployment.copy();sim.refresh_pressure()
    state=extract_state(e,sim,p,168)
    tick=time.perf_counter()
    with torch.no_grad():
        if L.arm=='A':
            features=L.d.features(e);mean=L.d.mean_from_features(features)
            latent=mean+(L.cfg.sigma*torch.as_tensor(L.drng.normal(size=mean.shape),dtype=mean.dtype) if train else 0)
            logp=float(torch.distributions.Normal(mean,L.cfg.sigma).log_prob(latent).sum())
            candidate=at.decode_placement(L.cfg,e,latent.numpy(),s['case']['decoder']).matrix
        else:
            features=None;draw=L.d.sample(state,L.drng,deterministic=not(train or s.get('sample_D',False)))
            mean,latent=draw['mean'],draw['score']
            logp=float(L.d.log_prob(state,latent));candidate=L.d.decode(latent,state,time_limit=30.).matrix
    solve_seconds=time.perf_counter()-tick
    assert candidate.shape==(28,32) and candidate.any(1).all() and np.all(candidate.T@e.spec<=e.capacity+1e-8)
    q=np.asarray(L.value.q_values(state,candidate),dtype=float)
    epsilon=max(.05,.2-.15*L.gs/335) if train else 0.
    if p==1:action=1;probability=1.;explore=False
    else:
        explore=bool(train and L.trng.random()<epsilon)
        action=int(L.trng.integers(2)) if explore else int(np.argmax(q))
        probability=epsilon/2+(1-epsilon)*int(action==int(np.argmax(q)))
    return dict(state=state,features=features.detach().clone() if features is not None else None,latent=latent.detach().clone(),mean=mean.tolist(),solve_seconds=solve_seconds,
        logp=logp,candidate=candidate.copy(),action=action,probability=probability,epsilon=epsilon,explore=explore,
        q=q.tolist(),baseline=float(L.value.value(state)),D_version=L.d_updates,T_version=L.value.updates,
        S_version=L.s.version,period=p,world=s['case']['id'],demand=e.w.node_demand().copy())


def audited_scheduler(agent,base,rng,epsilon,emit,context):
    """Observe original epsilon-greedy behavior without consuming its RNG."""
    choose=base(rng,epsilon);shadow=np.random.default_rng(0)
    def select(obs,mask):
        shadow.bit_generator.state=deepcopy(rng.bit_generator.state)
        explored=bool(shadow.random()<epsilon)
        action=int(choose(obs,mask))
        if explored:
            assert int(shadow.choice(np.flatnonzero(mask)))==action
            with torch.no_grad():
                q=agent.team_q(torch.as_tensor(obs[None],device=agent.device))
                greedy=int(q.masked_fill(~torch.as_tensor(mask[None],device=agent.device),-1e9).argmax(1).item())
        else:greedy=action
        assert shadow.bit_generator.state==rng.bit_generator.state,'Audit changed policy RNG'
        emit(dict(**context,action=action,greedy=greedy,epsilon=float(epsilon),explored=explored,
            behavior_probability=float(epsilon/np.count_nonzero(mask)+(1-epsilon)*int(action==greedy)),
            legal=np.flatnonzero(mask).tolist(),observation_sha256=hashlib.sha256(np.asarray(obs).tobytes()).hexdigest()))
        return action
    return select


class AuditedSimulator(m.c.r.ForkableMeasuredSimulator):
    """Read-only stage identity hook; super.ready performs every physical action."""
    def ready(self,request,previous=None):
        self._exp123_audit.update(request=request.id,stage=request.index,time=float(self.now),
            collection_gs=self.collection_step,S_version=self.version)
        if getattr(self,'_system_agent',None) is not None:
            z=self._exp123_audit
            self._system_agent.set_context(self.env,self,request,z['global_gs'],z['D_version'],z['T_version'],z['train'])
        return super().ready(request,previous)


def physical_step(s,L,prepared,job,train):
    e,sim,p,case=s['e'],s['sim'],s['period'],s['case'];terminal=p==168
    old_events=sim.events if sim is not None else 0;tick=time.perf_counter()
    charge(job,p,True,8 if terminal else 0)
    target=prepared['candidate'] if p==1 or prepared['action'] else None
    system=L.arm=='C'
    cfg=replace(L.cfg,periods=p,freeze_ds=not train or system)
    holder=[]
    def boundary(env,physical,period,phase):
        if phase=='end':holder.append(physical)
    external=at.ExternalCollection(L.gs+1,168,s['previous_demand'],s['completed_transitions']) if train and not system else None
    audit=dict(world=case['id'],D_version=prepared['D_version'],T_version=prepared['T_version'],global_gs=L.gs+1,train=train)
    if sim is not None:
        sim._exp123_audit=audit;sim._system_agent=L.s if system else None
    def factory(*args,**kw):
        kw['observe_placement']=True
        created=AuditedSimulator(*args,**kw);created._exp123_audit=audit;created._system_agent=L.s if system else None;return created
    base_scheduler=L.s.scheduler
    stream=ROOT/'stage_decisions'/f'{job}.jsonl.gz';stream.parent.mkdir(parents=True,exist_ok=True)
    with gzip.open(stream,'at',encoding='utf8') as log:
        def emit(z):log.write(json.dumps(z)+'\n')
        if not system:L.s.scheduler=lambda rng,epsilon=0.:audited_scheduler(L.s,base_scheduler,rng,epsilon,emit,audit)
        else:
            def system_scheduler(rng,epsilon=0.):
                choose=base_scheduler(rng,epsilon)
                def action(obs,mask):
                    node=choose(obs,mask)
                    emit(dict(**L.s.last_decision,executed_action=node,
                        observation_sha256=hashlib.sha256(np.asarray(obs).tobytes()).hexdigest()))
                    return node
                return action
            L.s.scheduler=system_scheduler
        try:
            with torch.no_grad():
                rows,_,_=at.episode(cfg,e,L.d,L.s,L.gate,case['scene'],case['split'],case['index']+1,
                    recorded_matrices=[None]*(p-1)+[target],continuation=(p-1,sim) if sim is not None else None,
                    control=at.RolloutControl(environment_seed=case['population'],sample_d=False,
                        epsilon=None if train else 0.,fixed_decoder_key=case['decoder']),
                    boundary=boundary,profile=True,simulator_factory=factory,
                    finalize=terminal,external_collection=external)
        finally:
            L.s.scheduler=base_scheduler
    assert len(rows)==1
    sim=holder[0];row=rows[0]
    if s['rows']:
        prior=s['rows'][-1]
        old.settle(e,prior,[r for r in sim.requests if prior['start']<=r.arrival.time<prior['end']])
        prev_delay=prior['delay_cost']
    else:prev_delay=0.
    if terminal:old.settle(e,row,[r for r in sim.requests if row['start']<=r.arrival.time<row['end']])
    if system:
        settled=([s['rows'][-1]] if s['rows'] else [])+([row] if terminal else [])
        for scored in settled:
            cohort=[r for r in sim.requests if scored['start']<=r.arrival.time<scored['end']]
            account=cohort_accounting(cohort,scored['start'],scored['end'],scored['score_deadline'],sim.now,e.failure_penalty)
            assert abs(account['delay_cost']-scored['delay_cost'])<1e-7*max(1.,abs(scored['delay_cost']))
            append(ROOT/'credit_audit'/f'{job}.jsonl',dict(world=case['id'],period=scored['period'],**account))
    rho=causal_reward(row['holding_cost']+row['switch_cost'],prev_delay,row.get('delay_cost',0),terminal)
    row.update(rho=rho,rho_previous_delay=prev_delay,t_action=None if p==1 else prepared['action'],
        t_probability=prepared['probability'],t_epsilon=prepared['epsilon'],q_macro=prepared['q'],
        D_candidate_matrix=at.matrix_hex(prepared['candidate']),D_latent=prepared['latent'].tolist(),D_mean=prepared['mean'],
        D_behavior_logp=prepared['logp'],D_baseline=prepared['baseline'],D_version=prepared['D_version'],
        T_version=prepared['T_version'],S_version=prepared['S_version'],global_gs=L.gs+1,
        reward_settlement=dict(previous_cohort_deadline=(p-1)*24+8 if p>1 else None,current_deadline=p*24+8),
        world=case['id'],true_terminal=terminal,D_solver_seconds=prepared['solve_seconds'],D_action_dim=int(prepared['latent'].numel()))
    s['rows'].append(row);s['sim']=sim;s['period']=p+1;s['previous_demand']=prepared['demand'].copy()
    if train:
        compressed_append(ROOT/'macro_experience'/f'{job}.jsonl.gz',dict(
            world=case['id'],period=p,global_gs=L.gs+1,before=prepared['state'],
            after=None if terminal else extract_state(e,sim,p+1,168),
            D_features=prepared['features'],D_latent=prepared['latent'],D_mean=prepared['mean'],
            D_logp=prepared['logp'],candidate=prepared['candidate'],old_matrix=row['old_matrix'],active_matrix=row['active_matrix'],
            T_action=prepared['action'],T_probability=prepared['probability'],T_epsilon=prepared['epsilon'],
            q_macro=prepared['q'],D_version=prepared['D_version'],T_version=prepared['T_version'],S_version=prepared['S_version'],
            rho=rho,settlement=row['reward_settlement'],terminal=terminal))
    # This is the completed physical attempt; optimizer failure must not hide it.
    append(ROOT/'raw_steps'/f'{job}.jsonl',dict(row=row,previous_scored=s['rows'][-2] if p>1 else None))
    charge(job,p,False,8 if terminal else 0,seconds=time.perf_counter()-tick,events=sim.events-old_events,inflight=sim.active_requests)
    if train:
        if system:
            publication=L.s.publish(rho,p-1,sim.now,f"{case['id']}.{p}")
            append(ROOT/'credit_publications'/f'{job}.jsonl',publication)
            if terminal:L.s.finish_world(sim.now)
            elif (L.gs+1)%BLOCK==0:L.s.request_update()
            transitions=L.s.drain_transitions()
            if transitions:
                path=ROOT/'stage_experience'/f'{job}.jsonl.gz';path.parent.mkdir(parents=True,exist_ok=True)
                with gzip.open(path,'at',encoding='utf8') as ledger:
                    for transition in transitions:ledger.write(json.dumps(transition)+'\n')
            records=L.s.drain_updates()
            for record in records:append(ROOT/'s_updates'/f'{job}.jsonl',record)
            record_gradients(0,len(records),0)
            row['S_update']=dict(optimizer_steps=len(records),optimizer_steps_total=L.s.updates,next_policy_version=L.s.version)
            L.gs+=1;L.d_samples+=1;L.t_decisions+=int(p>1)
            prepared.update(rho=rho,global_gs=L.gs,terminal=terminal);L.pending.append(prepared)
            return row
        fresh=sim.transitions
        # Full replay observations stay in checkpoints; lightweight identity ledger is durable.
        f=ROOT/'stage_experience'/f'{job}.jsonl.gz';f.parent.mkdir(parents=True,exist_ok=True)
        with gzip.open(f,'at',encoding='utf8') as out:
            for tr in fresh:
                out.write(json.dumps(dict(world=case['id'],request=tr.request_id,stage=tr.stage_index,
                    action=tr.action,reward=tr.reward,collection_gs=tr.collection_step,S_version=tr.version,
                    admitted_gs=L.gs+1,terminated=tr.terminated))+'\n')
        L.s_completed+=len(fresh);s['completed_transitions']+=len(fresh)
        before=L.s.updates;L.supdates.cursor=0
        row['S_update']=L.supdates.advance(fresh,L.gs+1)
        record_gradients(0,L.s.updates-before,0)
        # Do not carry millions of duplicated replay arrays in the physical graph.
        sim.transitions=[];L.supdates.cursor=0
        L.gs+=1;L.d_samples+=1;L.t_decisions+=int(p>1)
        prepared.update(rho=rho,global_gs=L.gs,terminal=terminal)
        L.pending.append(prepared)
    return row


def update_macro(s,L,job,terminal=False):
    pending=L.pending
    if not pending:return None
    assert len({v['D_version'] for v in pending})==1 and len({v['T_version'] for v in pending})==1
    bootstrap=0. if terminal else L.value.value(extract_state(s['e'],s['sim'],s['period'],168),target=True)
    targets=nstep_targets([v['rho'] for v in pending],bootstrap)
    before=parameters(L.d);terms=[];differences=[];batch=[];credits=[]
    for item,target in zip(pending,targets):
        mean=L.d.mean_from_features(item['features']) if L.arm=='A' else L.d(item['state'])
        logp=torch.distributions.Normal(mean,L.cfg.sigma).log_prob(item['latent']).sum() if L.arm=='A' else L.d.log_prob(item['state'],item['latent'])
        differences.append(abs(float(logp.detach())-item['logp']))
        advantage=float(target-item['baseline'])
        weight=GAMMA**(item['period']-1)
        terms.append(-weight*logp*advantage)
        batch.append(dict(state=item['state'],candidate=item['candidate'],action=item['action'],target=float(target)))
        credits.append(dict(gs=item['global_gs'],period=item['period'],action=item['action'],bootstrap=item['period']==1,
            logp=item['logp'],rho=item['rho'],return_target=target,baseline=item['baseline'],advantage=advantage,discount=weight))
    assert max(differences)<1e-4,'D behavior changed before score-function update'
    # Audit actual parameter score-function gradient dispersion, not only score-space distances.
    gradients=[]
    for term in terms:
        components=torch.autograd.grad(term,tuple(L.d.parameters()),retain_graph=True,allow_unused=True)
        gradients.append(torch.cat([(torch.zeros_like(p) if g is None else g).detach().flatten() for p,g in zip(L.d.parameters(),components)]))
    per_action_grad=torch.stack(gradients)
    grad_norms=torch.linalg.vector_norm(per_action_grad,dim=1)
    grad_variance=float(per_action_grad.var(dim=0,unbiased=False).mean())
    loss=torch.stack(terms).mean();L.dopt.zero_grad();loss.backward()
    grad=float(torch.nn.utils.clip_grad_norm_(L.d.parameters(),5.))
    assert np.isfinite(grad) and torch.isfinite(loss)
    L.dopt.step();L.d_updates+=1
    q_before=np.asarray(L.value.q_values(pending[-1]['state'],pending[-1]['candidate']))
    value=L.value.update(batch)
    q_after=np.asarray(L.value.q_values(pending[-1]['state'],pending[-1]['candidate']))
    delta=float(torch.linalg.vector_norm(parameters(L.d)-before))
    after_mean=(L.d.mean_from_features(pending[-1]['features']) if L.arm=='A' else L.d(pending[-1]['state'])).detach()
    mean_delta=float(torch.linalg.vector_norm(after_mean-torch.as_tensor(pending[-1]['mean'])))
    z=dict(job=job,at=now(),gs=L.gs,samples=len(pending),distinct_gs=[v['global_gs'] for v in pending],
        D_update=L.d_updates,T_update=L.value.updates,D_loss=float(loss.detach()),D_grad_norm=grad,D_parameter_delta=delta,
        D_sample_gradient_norms=grad_norms.tolist(),D_parameter_gradient_within_block_variance=grad_variance,
        anchor_mean_delta=mean_delta,anchor_Q_before=q_before.tolist(),anchor_Q_after=q_after.tolist(),
        anchor_Q_delta=float(np.linalg.norm(q_after-q_before)),behavior_logp_error=max(differences),value=value,bootstrap=float(bootstrap),terminal=terminal,
        rejected_candidates=sum(v['period']>1 and v['action']==0 for v in pending),credits=credits,
        approximation='n-step target value; online co-learner S changes inside blocks; no gradient through other learners or legal decoder')
    append(ROOT/'updates'/f'{job}.jsonl',z);record_gradients(1,0,1);L.pending=[]
    return z


def model_path(L,label,smoke=False):
    return ROOT/'models'/f'{"smoke." if smoke else ""}{L.arm}.{L.seed}.{label}.pt'


def save_model(L,label,smoke=False):
    f=model_path(L,label,smoke)
    if label.startswith('gs') and f.exists():
        previous=torch.load(f,map_location='cpu',weights_only=False)
        assert previous['gs']==L.gs and previous['state']['hashes']==L.hashes(),'Immutable checkpoint identity differs'
        return f
    io.publish(f,dict(experiment='EXP124',state=L.state(),gs=L.gs,
        source=read(ROOT/'execution_seal.json') if (ROOT/'execution_seal.json').exists() else None,at=now()))
    write(f.with_suffix('.json'),dict(gs=L.gs,sha256=sha(f),hashes=L.hashes(),counts=L.counts(),path=f.as_posix()))
    return f


def save_recovery(job,s,L,world_index,finished):
    sim=s['sim'] if s else None;scheduler=sim.scheduler if sim else None
    system_agent=getattr(sim,'_system_agent',None) if sim else None
    if sim:sim.scheduler=None;sim._system_agent=None
    try:
        data=cloudpickle.dumps(dict(state=s,world_index=world_index,finished=finished,rng=random_state(),
            physical_fingerprint=fingerprints.physical_fingerprint(s['e'],sim,{}) if sim else None),protocol=5)
    finally:
        if sim:sim.scheduler=scheduler;sim._system_agent=system_agent
    f=ROOT/'recovery'/f'{job}.pt'
    io.publish(f,dict(physical=data,learning=L.state(),job=job,
        execution_seal_sha256=sha(ROOT/'execution_seal.json'),
        protocol_sha256=sha(ROOT/'protocol.json'),physical_charged=read(ROOT/'physical_budget.json')['jobs'].get(job,0)))
    if L.gs==8:
        # A restore verification consumes no event and leaves every RNG untouched.
        rng=random_state();learning=L.state()
        clone=Learners(L.seed,L.arm);restored,index,done=restore_recovery(job,clone)
        assert m.digest(learning)==m.digest(clone.state()),'Checkpoint lost optimizer/replay/random state'
        if sim is not None:
            assert restored['sim'].scheduler is None
            assert restored['period']==s['period'] and restored['sim'].now==sim.now
        restore_random(rng)
        write(ROOT/'recovery'/f'{job}.roundtrip.json',dict(gs=L.gs,world_index=index,physical_fingerprint=True,
            learning_optimizer_replay_rng_exact=True,no_physical_GS=True,no_gradient=True,sha256=sha(f)))


def restore_recovery(job,L):
    z=torch.load(ROOT/'recovery'/f'{job}.pt',map_location='cpu',weights_only=False)
    assert z['job']==job and z['protocol_sha256']==sha(ROOT/'protocol.json')
    assert z['execution_seal_sha256']==verify_execution(),'Recovery source changed'
    b=read(ROOT/'physical_budget.json')
    assert z['physical_charged']==b['jobs'].get(job,0)==b['completed_jobs'].get(job,0),'Uncommitted physical work: no automatic retry'
    p=cloudpickle.loads(z['physical']);L.restore(z['learning']);restore_random(p['rng'])
    s=p['state']
    if s and s['sim'] is not None:assert fingerprints.physical_fingerprint(s['e'],s['sim'],{})==p['physical_fingerprint']
    return s,p['world_index'],p['finished']


def result(s):
    sim=s['sim'];rows=[r for r in s['rows'] if 'score_deadline' in r]
    if not rows:return dict(rows=[],metrics=None)
    low,high=rows[0]['start'],rows[-1]['end']
    req=[r for r in sim.requests if low<=r.arrival.time<high]
    ledger=[dict(id=r.id,user=int(r.arrival.user),arrival=r.arrival.time,service=int(r.arrival.service),
        access=int(r.arrival.access),finish=r.finish,index=r.index) for r in req]
    trace=[[r.id,int(r.arrival.user),r.arrival.time,int(r.arrival.service),int(r.arrival.access)] for r in sim.requests]
    metrics=statistics(rows,ledger,sum(r.finish is None for r in req))
    return dict(rows=rows,metrics=metrics,ledger=ledger,request_trace=trace,request_identity=m.c.r.fp(trace),
        observed_until=sim.now,scored_periods=[r['period'] for r in rows],true_terminal=s['period']==169,
        unscored_periods=[r['period'] for r in s['rows'] if 'score_deadline' not in r])


def train_job(job,cfg,protocol,until=None):
    smoke=cfg['mode']=='smoke';L=Learners(cfg['seed'],cfg['arm']);limit=cfg['steps'] if until is None else until
    assert 0<=limit<=cfg['steps']
    recovery=ROOT/'recovery'/f'{job}.pt'
    if recovery.exists():s,world_index,finished=restore_recovery(job,L)
    else:
        b=read(ROOT/'physical_budget.json') if (ROOT/'physical_budget.json').exists() else {}
        assert not b.get('jobs',{}).get(job,0),'Existing uncommitted attempt cannot restart'
        s=None;world_index=0;finished=[]
        initial=model_path(L,'gs0',smoke)
        if initial.exists():
            saved=torch.load(initial,map_location='cpu',weights_only=False)
            assert saved['gs']==0 and saved['state']['hashes']==L.hashes(),'Existing initialization differs from sealed random seed'
            L.restore(saved['state'])
        else:
            save_model(L,'gs0',smoke)
            write(ROOT/'initialization'/f'{job}.json',dict(at=now(),hashes=L.hashes(),counts=L.counts(),
                from_random=True,loaded_mature_checkpoint=False,D_optimizer_states=len(L.dopt.state),S_optimizer_states=len(L.s.optimizer.state)))
        save_model(L,'last',smoke)
    assert L.gs<=limit
    tick=time.perf_counter();start=L.gs
    while L.gs<limit:
        if s is None:
            s=new_world(cfg['cases'][world_index],protocol)
            if L.arm=='C':L.s.begin_world(s['case']['id'])
        prepared=prepare(s,L,True);row=physical_step(s,L,prepared,job,True)
        terminal=s['period']==169
        if len(L.pending)==BLOCK or terminal:update_macro(s,L,job,terminal)
        if terminal:
            z=result(s);z.update(case=s['case'],training_gs=L.gs,counts=L.counts(),hashes=L.hashes())
            # Exact original-objective accounting, including the true terminal tail.
            a=sum(GAMMA**i*r['rho'] for i,r in enumerate(s['rows']))
            b=sum(GAMMA**i*r['reward_raw'] for i,r in enumerate(s['rows']))
            assert abs(a-b)<1e-7*max(1,abs(b)),(a,b)
            z['credit_identity_error']=a-b
            if L.arm=='C':
                z['S_credit_identity']=L.s.assert_credit_identity()
                assert abs(z['S_credit_identity']['discounted_publications']-b)<1e-7*max(1,abs(b))
            write(ROOT/'jobs'/job/f'world{world_index}.json',z);finished.append(dict(world=world_index,metrics=z['metrics']))
            s=None;world_index+=1
        if L.gs%8==0 or L.gs==limit or terminal or (ROOT/'PAUSE_REQUESTED').exists():
            save_recovery(job,s,L,world_index,finished)
        if L.gs%8==0 or L.gs==limit:
            save_model(L,'last',smoke)
            write(ROOT/'training_progress'/f'{job}.json',dict(at=now(),gs=L.gs,counts=L.counts(),
                seconds_per_gs=(time.perf_counter()-tick)/max(1,L.gs-start),physical_queue_continuous=s is not None,
                next_world_period=s['period'] if s else 1))
        if (ROOT/'PAUSE_REQUESTED').exists():raise SystemExit(75)
    # A finite training budget does not create a physical terminal or settle unknown costs.
    if L.pending:update_macro(s,L,job,False);save_recovery(job,s,L,world_index,finished)
    save_model(L,f'gs{L.gs}',smoke);save_model(L,'last',smoke)
    z=dict(job=job,mode=cfg['mode'],training_gs=L.gs,counts=L.counts(),hashes=L.hashes(),finished_worlds=finished,
        partial_world=result(s) if s else None,seconds=time.perf_counter()-tick,at=now(),complete=L.gs==cfg['steps'])
    write(ROOT/'jobs'/job/'summary.json',z)
    print(json.dumps(dict(job=job,gs=L.gs,counts=L.counts(),complete=z['complete'])),flush=True)
    return z


def evaluate_job(job,cfg,protocol):
    source=ROOT/cfg['checkpoint'];assert source.is_file()
    destination=ROOT/'jobs'/job/'summary.json'
    if destination.exists():
        z=read(destination);assert z['checkpoint_sha256']==sha(source);return z
    b=read(ROOT/'physical_budget.json') if (ROOT/'physical_budget.json').exists() else {}
    assert not b.get('jobs',{}).get(job,0),'Incomplete evaluation cannot silently restart'
    L=Learners(cfg['seed'],cfg['arm']);L.restore(torch.load(source,map_location='cpu',weights_only=False)['state'])
    before=L.hashes();counts=L.counts();s=new_world(cfg['case'],protocol);tick=time.perf_counter()
    if L.arm=='C':L.s.begin_world(s['case']['id'])
    s['sample_D']=cfg.get('sample_D',False)
    for _ in range(cfg['steps']):
        if job=='eval.test.C.20320111.gs336' and s['period'] in (9,85,129):
            from scripts.exp124_diagnostics import save_diagnostic_snapshot
            save_diagnostic_snapshot(s,L,job,source)
        prepared=prepare(s,L,False);physical_step(s,L,prepared,job,False)
    z=result(s);L.s.actions=counts['S_actions']
    assert L.hashes()==before and L.counts()==counts,'Frozen evaluation changed learning state'
    z.update(job=job,case=cfg['case'],checkpoint=source.as_posix(),checkpoint_sha256=sha(source),training_gs=L.gs,
        counts=counts,hashes=before,new_gradients=0,seconds=time.perf_counter()-tick,at=now(),complete=True)
    write(destination,z)
    if cfg.get('select_best',False):
        best=model_path(L,'best');meta=best.with_suffix('.json')
        if not meta.exists() or z['metrics']['reward']>read(meta)['validation_reward']:
            io.atomic(best,lambda f:f.write(source.read_bytes()))
            write(meta,dict(validation_reward=z['metrics']['reward'],validation_job=job,training_gs=L.gs,sha256=sha(best),
                selection='fixed validation only, never independent test'))
    print(json.dumps(dict(job=job,training_gs=L.gs,metrics=z['metrics'])),flush=True)
    return z


def run_job(job,until=None):
    configure();verify_execution();p=read(ROOT/'protocol.json');cfg=p['jobs'][job]
    if cfg['mode'] in ('train','smoke'):return train_job(job,cfg,p,until)
    assert until is None
    return evaluate_job(job,cfg,p)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--job',required=True);ap.add_argument('--until',type=int);args=ap.parse_args()
    configure();write_guard()
    with worker_lock():
        try:run_job(args.job,args.until)
        except SystemExit:raise
        except BaseException as ex:
            append(ROOT/'failures.jsonl',dict(job=args.job,at=now(),error=repr(ex),traceback=traceback.format_exc()))
            raise


if __name__=='__main__':main()
