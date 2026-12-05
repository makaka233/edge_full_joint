"""EXP125R2 opt-in continuous driver. Importing this module consumes zero GS.

There is intentionally no long-training CLI. The bounded diagnostic controller
must validate the Stage A gate and its sealed physical budget before calling it.
The original EXP124 driver and every frozen physical method remain unchanged.
"""
from __future__ import annotations
from dataclasses import replace
from pathlib import Path
import gzip
import cloudpickle
import hashlib
import json
import time
import numpy as np
import torch

from scripts import exp124_train as r
from edge_joint.core_deployment import CoordinatedPlacementPolicy, augment_cpu_state
from edge_joint.core_value import R2Value
from edge_joint.system_scheduler import DenseSystemSchedulingAgent, cohort_accounting
from edge_joint.inventory_joint import parameters

ROOT=Path('runs/results/EXP125R2')
NAMESPACE='EXP125-foundation-v1'  # Preserve paired network and stochastic-policy initialization.
EXPERIMENT='EXP125R2'

def configure():
    r.ROOT=ROOT
    r.configure()

def state_at(s):
    return augment_cpu_state(s['e'],s['sim'],r.extract_state(s['e'],s['sim'],s['period'],168))

class Learners(r.Learners):
    def __init__(self,seed):
        super().__init__(seed,'C')
        self.d=CoordinatedPlacementPolicy(r.stable_seed(NAMESPACE,seed,'D'))
        self.dopt=torch.optim.Adam(self.d.parameters(),lr=self.cfg.d_lr)
        legacy_config=self.s.config
        self.s=DenseSystemSchedulingAgent(r.stable_seed(NAMESPACE,seed,'S'));self.s.config=legacy_config
        self.value=R2Value(r.stable_seed(NAMESPACE,seed,'value'),horizon_base=True,balanced=True,trace_lambda=1.)
        self.drng=np.random.default_rng(r.stable_seed(NAMESPACE,seed,'D_sample'))
        self.trng=np.random.default_rng(r.stable_seed(NAMESPACE,seed,'T_sample'))

    def begin_world(self,s):
        self.s.begin_world(s['case']['id']);self.s.attach_ledger(s['e'].failure_penalty)

    def state(self):
        out=super().state();out['experiment']=EXPERIMENT;out['D_policy']='stochastic_relative_contrasts_copy_marginals'
        out['D_config']={k:getattr(self.d,k) for k in ('hidden','stages','nodes','cpu_weight','location_sigma',
            'marginal_sigma','curvature_sigma','holding_weight','resource_normalizer')}
        out['D_decoder']=self.d.decoder_version
        return out

    def restore(self,z):
        assert z['experiment']==EXPERIMENT,'Refuse to interpret an old model as EXP125R2'
        assert z['D_decoder']==self.d.decoder_version
        for k,v in z['D_config'].items():assert getattr(self.d,k)==v,(k,'policy config mismatch')
        super().restore(z)

    def counts(self):
        out=super().counts()
        out.update(value_unique_observations=self.value.ledger.unique_samples,
            value_sample_presentations=self.value.samples,
            value_target_revisions=self.value.ledger.revision_count,
            value_retained_world_samples=len(self.value.ledger.entries))
        return out

def prepare(s,L,train):
    e,sim,p=s['e'],s['sim'],s['period'];e.w.t=(p-1)*24
    if sim is not None:e.old=sim.deployment.copy();sim.refresh_pressure()
    state=L.value.contextualize(state_at(s));tick=time.perf_counter()
    with torch.no_grad():
        # The deployed distribution is the trained distribution. A mean decode
        # is never silently selected when train=False.
        draw=L.d.sample(state,L.drng,deterministic=False)
        layout=L.d.decode(draw,state,time_limit=30.)
        candidate=layout.matrix;logp=float(L.d.log_prob(state,draw['latent']))
    q=np.asarray(L.value.q_values(state,candidate),dtype=float)
    epsilon=.15 if train else 0.
    if p==1:action=1;probability=1.;explore=False
    else:
        explore=bool(train and L.trng.random()<epsilon)
        action=int(L.trng.integers(2)) if explore else int(np.argmax(q))
        probability=epsilon/2+(1-epsilon)*int(action==int(np.argmax(q)))
    return dict(state=state,features=None,latent=draw['latent'].detach().clone(),mean=draw['mean'].detach().tolist(),
        score=draw['score'].detach().tolist(),marginal=draw['marginal'].detach().tolist(),
        curvature=draw['curvature'].detach().tolist(),solve_seconds=time.perf_counter()-tick,
        logp=logp,candidate=candidate.copy(),action=action,probability=probability,epsilon=epsilon,explore=explore,
        q=q.tolist(),baseline=L.value.value(state),D_version=L.d_updates,T_version=L.value.updates,
        S_version=L.s.version,period=p,world=s['case']['id'],demand=e.w.node_demand().copy(),
        inference=draw['inference'],cpu_audit=dict(rho_with_committed=layout.cpu_rho,
            overload=layout.overload.tolist(),expected_flow=layout.expected_flow.tolist(),
            resource_used=layout.resource_used.tolist(),objective=layout.objective,cpu_weight=layout.cpu_weight,
            position_utility=layout.position_utility,count_utility=layout.count_utility.tolist(),
            cpu_proxy_cost=layout.cpu_proxy_cost,reference_burst=layout.reference_burst.tolist(),
            workload_area=layout.workload_area.tolist(),proxy_seconds=layout.proxy_seconds,
            solver_flow_load=layout.solver_flow_load.tolist(),solver_gap=layout.mip_gap,
            stage_work_rate=state['stage_work_rate'].tolist(),cpu_capacity=state['cpu_capacity'].tolist(),
            committed_work=state['cpu_committed'].tolist(),planning_seconds=24.,
            limitation='Ideal flow lower bound; not an execution stability guarantee'))

class ContinuousSimulator(r.AuditedSimulator):
    """Observe real events after/before original methods, never alter physics."""
    def arrive(self,arrival):
        super().arrive(arrival)
        if self._system_agent is not None:
            self._system_agent.ledger.register_arrival(self.requests[-1],self.now)

    def finish_stage(self,request):
        super().finish_stage(request)
        if self._system_agent is not None and request.finish is not None:
            self._system_agent.ledger.complete(request,self.now)

    def run_until(self,end):
        result=super().run_until(end)
        if self._system_agent is not None:self._system_agent.advance_credit(self.now,after_events=True)
        return result

def physical_step(s,L,prepared,job,train):
    protocol=r.read(ROOT/'protocol.json')
    if protocol.get('stage')=='long_joint':
        from scripts.exp125r6_worker import authorize_step
        authorize_step(ROOT,protocol,job,train)
    elif protocol.get('stage')=='bounded_joint':
        from scripts.exp125r4_joint import authorize_step
        authorize_step(ROOT,protocol,job,train)
    else:
        gate=r.read(ROOT/'stage_a_gate.json')
        assert gate.get('passed') is True,'EXP125 Stage A has not passed; physical work is forbidden'
        assert protocol.get('explicit_stage_B_authorization') is True,'EXP125R2 has no authorization for physical calibration'
        assert protocol['stage']=='B' and 0<protocol['hard_cap_gs']<=100
        assert job in protocol['job_caps'],'Physical job not preregistered'
        assert gate['execution_seal_sha256']==r.verify_execution(),'Gate is not bound to this execution source'
    if (ROOT/'PAUSE_REQUESTED').exists():raise SystemExit(75)
    e,sim,p,case=s['e'],s['sim'],s['period'],s['case'];terminal=p==168
    tick=time.perf_counter();old_events=sim.events if sim is not None else 0
    r.charge(job,p,True,8 if terminal else 0)
    cfg=replace(L.cfg,periods=p,freeze_ds=True);holder=[]
    audit=dict(world=case['id'],D_version=L.d_updates,T_version=L.value.updates,global_gs=L.gs+1,train=train)
    if sim is not None:sim._exp123_audit=audit;sim._system_agent=L.s
    def boundary(env,physical,period,phase):
        if phase=='end':holder.append(physical)
    def factory(*args,**kw):
        kw['observe_placement']=True
        created=ContinuousSimulator(*args,**kw);created._exp123_audit=audit;created._system_agent=L.s
        return created
    target=prepared['candidate'] if p==1 or prepared['action'] else None
    base=L.s.scheduler;stream=ROOT/'stage_decisions'/f'{job}.jsonl.gz';stream.parent.mkdir(parents=True,exist_ok=True)
    with gzip.open(stream,'at',encoding='utf8') as log:
        def scheduler(rng,epsilon=0.):
            choose=base(rng,epsilon)
            def action(obs,mask):
                node=choose(obs,mask);log.write(json.dumps(L.s.last_decision)+'\n');return node
            return action
        L.s.scheduler=scheduler
        try:
            with torch.no_grad():
                rows,_,_=r.at.episode(cfg,e,L.d,L.s,L.gate,case['scene'],case['split'],case['index']+1,
                    recorded_matrices=[None]*(p-1)+[target],continuation=(p-1,sim) if sim is not None else None,
                    control=r.at.RolloutControl(environment_seed=case['population'],sample_d=False,
                        epsilon=None if train else 0.,fixed_decoder_key=case['decoder']),
                    boundary=boundary,profile=True,simulator_factory=factory,finalize=terminal,external_collection=None)
        finally:L.s.scheduler=base
    assert len(rows)==1
    sim=holder[0];row=rows[0];prev_delay=0.
    if s['rows']:
        prior=s['rows'][-1];r.old.settle(e,prior,[x for x in sim.requests if prior['start']<=x.arrival.time<prior['end']])
        prev_delay=prior['delay_cost']
    if terminal:r.old.settle(e,row,[x for x in sim.requests if row['start']<=x.arrival.time<row['end']])
    for scored in (([s['rows'][-1]] if s['rows'] else [])+([row] if terminal else [])):
        cohort=[x for x in sim.requests if scored['start']<=x.arrival.time<scored['end']]
        account=cohort_accounting(cohort,scored['start'],scored['end'],scored['score_deadline'],sim.now,e.failure_penalty)
        assert np.isclose(account['delay_cost'],scored['delay_cost'],rtol=1e-8,atol=1e-8)
        r.append(ROOT/'credit_audit'/f'{job}.jsonl',dict(period=scored['period'],**account))
    cost=row['holding_cost']+row['switch_cost']
    rho=r.causal_reward(cost,prev_delay,row.get('delay_cost',0),terminal)
    # Release only the rho produced by this completed physical decision period.
    # Prediction before this step used the previous immutable history context.
    # This also runs in frozen evaluation: observing history is not optimizing.
    L.value.observe_reward(rho,case['id'],p)
    # S has already received residence/deadline credit at real events. Only the
    # once-only deployment cost is released here. Never publish rho again to S.
    L.s.publish_cost(cost,p-1,sim.now)
    row.update(rho=rho,rho_previous_delay=prev_delay,t_action=None if p==1 else prepared['action'],
        t_probability=prepared['probability'],q_macro=prepared['q'],D_candidate_matrix=r.at.matrix_hex(prepared['candidate']),
        D_latent=prepared['latent'].tolist(),D_mean=prepared['mean'],D_behavior_logp=prepared['logp'],
        D_score=prepared['score'],D_marginal=prepared['marginal'],D_curvature=prepared['curvature'],
        D_baseline=prepared['baseline'],D_version=prepared['D_version'],T_version=prepared['T_version'],
        S_version=prepared['S_version'],global_gs=L.gs+1,world=case['id'],true_terminal=terminal,
        D_solver_seconds=prepared['solve_seconds'],D_inference=prepared['inference'],D_capacity_audit=prepared['cpu_audit'])
    s['rows'].append(row);s['sim']=sim;s['period']=p+1;s['previous_demand']=prepared['demand'].copy()
    r.append(ROOT/'raw_steps'/f'{job}.jsonl',dict(row=row,previous_scored=s['rows'][-2] if p>1 else None))
    r.append(ROOT/'credit_prefix'/f'{job}.jsonl',dict(period=p,event_identity=L.s.assert_credit_identity(),
        ledger=L.s.ledger.audit()))
    for record in L.s.drain_credit_records():
        r.compressed_append(ROOT/'credit_publications'/f'{job}.jsonl.gz',record)
    r.charge(job,p,False,8 if terminal else 0,seconds=time.perf_counter()-tick,events=sim.events-old_events,inflight=sim.active_requests)
    if train:
        if terminal:L.s.finish_world(sim.now)
        elif (L.gs+1)%8==0:L.s.request_update()
        for tr in L.s.drain_transitions():r.compressed_append(ROOT/'stage_experience'/f'{job}.jsonl.gz',tr)
        records=L.s.drain_updates()
        for record in records:r.append(ROOT/'s_updates'/f'{job}.jsonl',record)
        r.record_gradients(0,len(records),0)
        L.gs+=1;L.d_samples+=1;L.t_decisions+=int(p>1)
        prepared.update(rho=rho,global_gs=L.gs,terminal=terminal,
            after=None if terminal else L.value.contextualize(state_at(s)));L.pending.append(prepared)
        r.compressed_append(ROOT/'macro_experience'/f'{job}.jsonl.gz',dict(
            before=prepared['state'],after=prepared['after'],
            latent=prepared['latent'],score=prepared['score'],candidate=prepared['candidate'],
            T_action=prepared['action'],rho=rho,logp=prepared['logp'],global_gs=L.gs,
            versions=[prepared['D_version'],prepared['S_version'],prepared['T_version']],terminal=terminal,
            world=case['id'],period=p))
    return row

def update_macro(s,L,job,terminal=False):
    data=L.pending
    if not data:return None
    assert len({x['D_version'] for x in data})==1 and len({x['T_version'] for x in data})==1
    assert data[0]['D_version']==L.d_updates and data[0]['T_version']==L.value.updates,'Stale D/T behavior version'
    assert bool(data[-1]['terminal'])==bool(terminal),'Update boundary is not a physical endpoint'
    # Validate fresh policy credit before any critic/ledger/optimizer mutation.
    logps=[L.d.log_prob(x['state'],x['latent']) for x in data]
    for x,logp in zip(data,logps):
        assert abs(float(logp.detach())-x['logp'])<1e-4,'Stale D behavior'
    # The critic revises retained factual experience across update boundaries.
    # Only the fresh candidates below produce a current-behavior actor gradient.
    propagated=L.value.ingest_block([dict(state=x['state'],candidate=x['candidate'],action=x['action'],
        rho=x['rho'],after=x['after'],world=x['world'],period=x['period'],terminal=x['terminal'],
        global_gs=x['global_gs'],versions=[x['D_version'],x['S_version'],x['T_version']]) for x in data])
    targets=propagated['fresh_targets'];value=propagated['metrics'];bootstrap=value['bootstrap']
    before=parameters(L.d);terms=[];credits=[]
    for x,target,logp in zip(data,targets,logps):
        advantage=target-x['baseline'];weight=r.GAMMA**(x['period']-1)
        terms.append(-weight*logp*advantage)
        credits.append(dict(gs=x['global_gs'],rho=x['rho'],target=target,baseline=x['baseline'],
            advantage=advantage,action=x['action'],logp=x['logp'],discount=weight))
    loss=torch.stack(terms).mean();L.dopt.zero_grad();loss.backward()
    grad=float(torch.nn.utils.clip_grad_norm_(L.d.parameters(),5.))
    if not np.isfinite(grad):raise FloatingPointError('Nonfinite D gradient')
    L.dopt.step();L.d_updates+=1
    out=dict(gs=L.gs,unique_candidates=len(data),D_update=L.d_updates,T_update=L.value.updates,
        D_gradient=grad,D_clipped=grad>5.,D_parameter_delta=float(torch.linalg.vector_norm(parameters(L.d)-before)),
        value=value,credits=credits,bootstrap=bootstrap,terminal=terminal,
        rejected_candidates=sum(x['period']>1 and x['action']==0 for x in data),
        limitation='Old rows revise the behavior-continuation critic only; fresh actor uses a bootstrapped return. Changing co-learners remain a policy-evaluation approximation; no replayed actor gradient or decoder gradient')
    for revision in propagated['target_revision']:
        r.compressed_append(ROOT/'target_revisions'/f'{job}.jsonl.gz',revision)
    r.append(ROOT/'updates'/f'{job}.jsonl',out);r.record_gradients(1,0,1);L.pending=[]
    return out

def tree_digest(obj):
    """Exact array/dataclass-aware state identity; never truncated repr arrays."""
    from dataclasses import is_dataclass, fields
    h=hashlib.sha256()
    def add(x):
        h.update(type(x).__qualname__.encode())
        if isinstance(x,torch.Tensor):
            a=x.detach().cpu().contiguous().numpy();h.update(str(a.dtype).encode());h.update(str(a.shape).encode());h.update(a.tobytes())
        elif isinstance(x,np.ndarray):h.update(str(x.dtype).encode());h.update(str(x.shape).encode());h.update(x.tobytes())
        elif isinstance(x,dict):
            for k in sorted(x,key=lambda a:repr(a)):add(k);add(x[k])
        elif isinstance(x,(list,tuple)):
            for v in x:add(v)
        elif isinstance(x,set):
            for v in sorted(x,key=lambda a:repr(a)):add(v)
        elif is_dataclass(x):
            for f in fields(x):add(f.name);add(getattr(x,f.name))
        else:h.update(repr(x).encode())
    add(obj);return h.hexdigest()

def save_recovery(job,s,L):
    sim=s['sim'] if s else None
    scheduler=sim.scheduler if sim else None;agent=getattr(sim,'_system_agent',None) if sim else None
    if sim:sim.scheduler=None;sim._system_agent=None
    try:
        payload=cloudpickle.dumps(dict(state=s,rng=r.random_state(),
            fingerprint=r.fingerprints.physical_fingerprint(s['e'],sim,{}) if sim else None),protocol=5)
    finally:
        if sim:sim.scheduler=scheduler;sim._system_agent=agent
    learning=L.state();path=ROOT/'recovery'/f'{job}.pt'
    r.io.publish(path,dict(experiment=EXPERIMENT,job=job,physical=payload,learning=learning,
        learning_sha256=tree_digest(learning),protocol_sha256=r.sha(ROOT/'protocol.json'),
        source_sha256=r.sha(ROOT/'execution_seal.json'),
        charged=r.read(ROOT/'physical_budget.json')['jobs'].get(job,0)))
    return path

def restore_recovery(job,L):
    saved=torch.load(ROOT/'recovery'/f'{job}.pt',map_location='cpu',weights_only=False)
    assert saved['experiment']==EXPERIMENT and saved['job']==job
    assert saved['protocol_sha256']==r.sha(ROOT/'protocol.json')
    assert saved['source_sha256']==r.verify_execution()
    budget=r.read(ROOT/'physical_budget.json')
    assert saved['charged']==budget['jobs'].get(job,0)==budget['completed_jobs'].get(job,0),'Uncommitted attempt: no implicit retry'
    L.restore(saved['learning']);assert tree_digest(L.state())==saved['learning_sha256']
    state=cloudpickle.loads(saved['physical']);r.restore_random(state['rng']);s=state['state']
    if s and s['sim'] is not None:
        assert r.fingerprints.physical_fingerprint(s['e'],s['sim'],{})==state['fingerprint']
        assert s['sim'].scheduler is None and s['sim']._system_agent is None
    return s

if __name__=='__main__':
    # Explicit status instead of a silent import/no-op or an accidental long run.
    configure()
    gate=r.read(ROOT/'stage_a_gate.json') if (ROOT/'stage_a_gate.json').exists() else {'passed':False,'reason':'Stage A incomplete'}
    print(json.dumps(dict(experiment=EXPERIMENT,stage_a=gate,
        automatic_physical_launch=False,automatic_long_training=False),ensure_ascii=False))
    raise SystemExit(0 if gate.get('passed') else 78)
