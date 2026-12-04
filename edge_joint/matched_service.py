"""EXP115 adapters: original learning/physics, separate organizations and states."""
from copy import deepcopy
from dataclasses import replace,asdict
from pathlib import Path
import time
import numpy as np
import torch
from edge_joint import service_engine, runtime as core, physical_checkpoint
from edge_joint.runtime_io import atomic_json,file_lock
from edge_joint.timing_physics import ForkableMeasuredSimulator
base_world=core.world
from edge_joint import adaptive_training as at
from edge_joint.adaptive_storage import random_state,restore_random
from edge_joint.inventory_joint import replay_snapshot,restore_replay
from edge_joint.lifecycle_learning import PlannedPlacementPolicy,PlannedTiming
from edge_joint.lifecycle_recovery import stamp,assert_no_uncommitted_work
from edge_d.user_lifecycle import UserPlan,LifecycleDemandWorld
from edge_d.resource_catalog import adapt
from edge_s.agent import SchedulingAgent,resource_advantage
from edge_d._engine.edge_rl.agents import SchedulingAgent as OriginalS
from comparison.monolithic_service.environment import MeasuredMonolithicSimulator,MONO_COLUMNS,aggregate
from edge_joint import checkpoint_io as io

ROOT=Path('runs/results/mainline');ARM='multi';WORKER_ROOT=None
read,write,sha,digest,now=core.read,core.write,core.sha,core.digest,core.now
key=lambda *x:core.stable_seed('EXP115-v1',*x)

class PairedDemand(LifecycleDemandWorld):
    def arrivals(self,start,end,rng):
        # New registered random keys, same Poisson generator. Independent of policy/reset.
        return super().arrivals(start,end,np.random.default_rng(key(self.traffic_key,self.plan_period,'traffic')))

def world(case,candidate,diagnostic=None):
    with file_lock(ROOT/f"plan_locks/{case['lifecycle']['plan_seed']}.lock"):
        return _world(case,candidate,diagnostic)

def _world(case,candidate,diagnostic=None):
    env=base_world(case,candidate,diagnostic);spec=case['lifecycle']
    path=ROOT/f"plans/{spec['plan_seed']}.json";cfg=read(core.FROZEN/'user_lifecycle.json')
    if path.exists():plan=UserPlan.load(path)
    else:plan=UserPlan.generate(cfg,spec['plan_seed'],spec['mode'],env.w.regions);plan.save(path)
    assert plan.config==cfg and plan.seed==spec['plan_seed'] and plan.mode==spec['mode']
    env=adapt(env,read(core.FROZEN/'resources.json'),plan,spec['offset'],ARM)
    env.w.__class__=PairedDemand;env.w.traffic_key=case['traffic']
    for _ in range(case.get('demand_offset',0)):env.w.advance()
    f=ROOT/f"plan_identities/{spec['plan_seed']}.json"
    ident=dict(identity=plan.identity,sha256=sha(path))
    if f.exists():assert read(f)==ident
    else:write(f,ident)
    return env

class MonolithicSchedulingAgent(SchedulingAgent):
    """Project out only next-stage inputs; retain causal resource Q prior."""
    def __init__(self,seed,resource_q_prior=True):
        super().__init__(seed,resource_q_prior=resource_q_prior)
        layer=self.online.encoder[0]
        with torch.random.fork_rng(devices=[]):projected=torch.nn.Linear(19,layer.out_features)
        with torch.no_grad():projected.weight.copy_(layer.weight[:,MONO_COLUMNS]);projected.bias.copy_(layer.bias)
        self.online.encoder[0]=projected;self.target=deepcopy(self.online).requires_grad_(False)
        self.optimizer=torch.optim.Adam(self.online.parameters(),lr=self.config.learning_rate)
        self.features=19;self.config.stages=aggregate(self.config.stages,self.config.services)
        self.config.services=[[i] for i in range(10)]
    def team_q(self,x,target=False):
        q=OriginalS.team_q(self,x,target)
        if self.resource_q_prior:
            full=x.new_zeros((*x.shape[:-1],24));full[...,list(MONO_COLUMNS)]=x
            q=q+resource_advantage(full,self.config.latency_ref_seconds)
        return q

class Learners:
    def __init__(self,seed,scales=None,mode='current_version',arm=None,timing_objective='normalized',timing_prior='none'):
        self.arm=arm or ARM;self.seed=seed;self.cfg=core.settings(seed)
        self.d,self.s,self.dopt,self.sreplay,self.gate,self.gopt=at.components(self.cfg)
        with torch.random.fork_rng(devices=[]):torch.manual_seed(key(seed,'D'));self.d=PlannedPlacementPolicy()
        self.dopt=torch.optim.Adam(self.d.parameters(),lr=self.cfg.d_lr)
        if self.arm=='mono':self.s=MonolithicSchedulingAgent(seed,self.cfg.s_resource_q_prior)
        else:
            from edge_joint.runtime import placeholder_scales
            self.t=PlannedTiming(key(seed,'T'),key(seed,'T_sampling'),key(seed,'T_behavior'),'B',scales or placeholder_scales(),
                                 sampling_mode=mode,objective=timing_objective,prior=timing_prior)
        self.drng=np.random.default_rng(key(seed,'D_sampling'));self.srng=np.random.default_rng(key(seed,'S_sampling'))
        self.offset=torch.zeros(8);self.steps=self.episodes=self.d_updates=self.value_updates=0
        assert all(not x.state for x in (self.dopt,self.gopt,self.s.optimizer))
        assert not hasattr(self,'t') if self.arm=='mono' else not self.t.optimizer.state

    @classmethod
    def from_state(cls,seed,state):
        timing=state.get('t',{})
        learner=cls(seed,timing.get('meta',{}).get('scales'),
                    mode=timing.get('versioning',{}).get('mode','current_version'),arm=state['arm'],
                    timing_objective=timing.get('objective','normalized'),timing_prior=timing.get('prior','none'))
        learner.restore(state)
        return learner

    def hashes(self):
        h=dict(**core.hashes(self.d,self.s),baseline=core.weights_digest(self.gate.state_dict()))
        if hasattr(self,'t'):h.update(T=core.weights_digest(self.t.online.state_dict()),T_target=core.weights_digest(self.t.target.state_dict()))
        return h
    def counts(self):
        z=dict(episodes=self.episodes,steps=self.steps,D=self.d_updates,baseline=self.value_updates,S=self.s.updates,S_actions=self.s.actions,S_replay=len(self.sreplay))
        if hasattr(self,'t'):z.update(T=self.t.updates,T_decisions=self.t.decisions,T_replay=len(self.t.replay))
        return z
    def state(self):
        z=dict(arm=self.arm,d=self.d.state_dict(),s=self.s.state_dict(),s_actions=self.s.actions,dopt=self.dopt.state_dict(),
            gate=self.gate.state_dict(),gopt=self.gopt.state_dict(),sreplay=replay_snapshot(self.sreplay),
            drng=self.drng.bit_generator.state,srng=self.srng.bit_generator.state,rng=random_state(),offset=self.offset,
            steps=self.steps,episodes=self.episodes,d_updates=self.d_updates,value_updates=self.value_updates,hashes=self.hashes())
        if hasattr(self,'t'):z['t']=self.t.state()
        return z
    def restore(self,z):
        assert z['arm']==self.arm and ('t' in z)==(self.arm=='multi')
        self.d.load_state_dict(z['d']);self.s.load_state_dict(z['s']);self.s.actions=z['s_actions']
        self.dopt.load_state_dict(z['dopt']);self.gate.load_state_dict(z['gate']);self.gopt.load_state_dict(z['gopt'])
        self.sreplay.data=[];restore_replay(self.sreplay,z['sreplay'])
        if hasattr(self,'t'):self.t.restore(z['t'])
        self.drng.bit_generator.state=z['drng'];self.srng.bit_generator.state=z['srng'];self.offset=z['offset'].clone()
        for k in ('steps','episodes','d_updates','value_updates'):setattr(self,k,z[k])
        restore_random(z['rng']);assert self.hashes()==z['hashes']

class MonoSimulator(MeasuredMonolithicSimulator):
    def __init__(self,*args,**kw):super().__init__(*args,**kw);self.owners={}
    snapshot=ForkableMeasuredSimulator.snapshot

def install(arm,seed=None):
    global ARM,WORKER_ROOT,write
    assert arm in ('multi','mono');ARM=arm
    WORKER_ROOT=ROOT/arm/f'seed{seed}' if seed is not None else None
    write=core.write=atomic_json
    core.world=world
    io.LOG=(WORKER_ROOT or ROOT)/'checkpoint_io.jsonl'

def annotate(engine,L,z,name,train):
    engine.annotate(z,name)
    z.update(arm=L.arm,model_hashes=L.hashes(),model_counts=L.counts(),train=train,reset=True)
    z['metrics']['S_actions']=sum(r['s_decisions'] for r in z['rows'])
    z['metrics']['D_candidates']=len(z['rows'])
    if L.arm=='mono':
        assert not hasattr(L,'t') and 't' not in L.state()
        assert z['metrics']['S_actions']<=z['metrics']['requests']
        assert all(r['action'] in ('BOOTSTRAP','REDEPLOY') for r in z['rows'])
        z['no_T_network_optimizer_replay']=True
    rows=z['rows'];flow=[]
    for r in rows:
        flow.append(core.fp([[a[0],a[1],a[2],round(a[3]-r['start'],9)] for a in r['arriving_users']]))
    z['external_step_hashes']=flow
    core.publish_result(engine.root,engine.plan,name,z)
    light=read(engine.root/f'compact/{name}.json')
    for r in light['rows']:r.pop('arriving_users',None)
    write(engine.root/f'compact/{name}.json',light)
    return z

class Engine(service_engine.ServiceEngine):
    def __init__(self,root,p):super().__init__(root,p,WORKER_ROOT or ROOT)
    def charge(self,p,name,period,start,tail=0,**more):
        if start and WORKER_ROOT is not None:
            allocation=p['planned_training_per_arm_seed']+168*(len(p['validation'][ARM])+4*len(p['tests'][ARM]))
            assert self.budget()['attempted']<allocation,'Worker physical allocation exhausted; audit required'
        return super().charge(p,name,period,start,tail,**more)
    def cached(self,name):
        z=super().cached(name)
        return None if z is not None and z.get('complete_episode') is False else z
    def save(self,L,name,**meta):
        io.publish(self.root/f'models/{name}.pt',dict(identity=core.fp(self.plan),seed=L.seed,arm=L.arm,state=L.state(),**meta))
    def load(self,name):
        z=torch.load(self.root/f'models/{name}.pt',map_location='cpu',weights_only=False)
        assert z['identity']==core.fp(self.plan) and z['arm']==ARM==z['state']['arm']
        L=Learners.from_state(z['seed'],z['state'])
        assert digest(L.state())==digest(z['state']);return L,z
    def ds_episode(self,L,case,name,engineering=False,train=True):
        if (ROOT/'PAUSE_REQUESTED').exists() or (self.broot/'PAUSE_REQUESTED').exists():raise service_engine.Paused('Safe episode boundary')
        assert not self.cached(name),'Complete result must be restored via pending checkpoint'
        cfg=replace(L.cfg,periods=case['slots'],freeze_ds=not train)
        assert not train or cfg.periods==8
        rng=random_state();before=L.counts();hashes=L.hashes();tstate=digest(L.t.state()) if hasattr(L,'t') else None
        index=L.d_updates+1;env=world(case,self.plan['candidate']);holder={};starts={};tick=time.perf_counter()
        def boundary(e,sim,period,phase):
            if phase=='start':
                starts[period]=(time.perf_counter(),sim.events if sim else 0)
                self.charge(self.plan,name,period,True,8 if period==cfg.periods else 0)
            else:
                holder['sim']=sim
                if period<cfg.periods:self.charge(self.plan,name,period,False,events=sim.events-starts[period][1],seconds=time.perf_counter()-starts[period][0])
        up=at.PeriodUpdates(cfg,L.s,L.sreplay,index) if train else None;audit={} if train else None
        factory=ForkableMeasuredSimulator if ARM=='multi' else MonoSimulator
        rows,credit,trans=at.episode(cfg,env,L.d,L.s,L.gate,case['scene'],case['split'],index,
            control=at.RolloutControl(environment_seed=case['population'],decoder_seed=case['decoder'],fixed_decoder_key=None if train else case['decoder'],sample_d=None if train else False,epsilon=None if train else 0.),
            period_updates=up,d_audit=audit,boundary=boundary,profile=True,simulator_factory=factory)
        sim=holder['sim'];assert sim.now==cfg.periods*24+8
        self.charge(self.plan,name,cfg.periods,False,8,events=sim.events-starts[cfg.periods][1],seconds=time.perf_counter()-starts[cfg.periods][0])
        changes={}
        if train:
            self.gradients(name,dict(S=L.s.updates-before['S']),engineering)
            changes=at.update(cfg,L.d,L.s,L.dopt,L.sreplay,L.gate,L.gopt,rows,credit,trans,index,L.d_updates,period_updates=up,d_audit=audit,d_credit_offset=L.offset)
            L.d_updates+=1;L.value_updates+=1;L.steps+=8;L.episodes+=1
            self.gradients(name,dict(D=1,baseline=1),engineering)
            assert L.s.updates-before['S']==64 and all(L.hashes()[k]!=hashes[k] for k in ('D','baseline','S_online'))
        else:L.s.actions=before['S_actions'];restore_random(rng);assert L.hashes()==hashes
        if hasattr(L,'t'):assert digest(L.t.state())==tstate
        ledger=core.attach_real_completions(rows,sim);m=core.statistics(rows,ledger,sim.active_requests)
        m['completion_rate']=m['completed']/m['requests']
        if ARM=='mono':
            assert sim.internal_wire==0 and all(q.index<=1 for q in sim.requests)
            assert sim.decisions==sum(q.first_ready is not None for q in sim.requests)
        z=dict(case=case,run=name,stage='DS' if train else 'evaluation',seed=L.seed,train=train,rows=rows,ledger=ledger,metrics=m,changes=changes,
            counts=L.counts(),before=hashes,after=L.hashes(),true_terminal=True,bootstrap_used=False,seconds=time.perf_counter()-tick,
            internal_wire_mbit_hops=sim.internal_wire,entry_wire_mbit_hops=sim.entry_wire,
            updates=dict(D=int(train),baseline=int(train),S=L.s.updates-before['S'],T=0),protocol=core.fp(self.plan))
        core.publish_result(self.root,self.plan,name,z);annotate(self,L,z,name,train)
        if train:self.pending(L,name)
        return z
    def long_episode(self,L,case,name,train=False,policy=None,stop_after=None,engineering=False):
        assert L.arm=='multi' and hasattr(L,'t')
        if not train:
            assert stop_after is None,'Frozen evaluation pauses only at a true episode boundary'
            return self.frozen_evaluation(L,case,name,policy)
        active=self.root/'states/current.json'
        if train and active.exists() and read(active)['job']==name:
            rng=random_state()
            try:
                s=physical_checkpoint.load_state(self.root/'states/current.pkl',self.plan)
                from edge_joint.lifecycle_recovery import assert_no_uncommitted_work
                assert_no_uncommitted_work(s,self.broot)
            finally:restore_random(rng)
        z=super().long_episode(L,case,name,train,policy,stop_after,engineering)
        actual=self.resumed_learners if train else L
        annotate(self,actual,z,name,train)
        if train:self.pending(actual,name)
        return z
    def frozen_evaluation(self,L,case,name,policy,*,stop_after=168):
        # Same EXP106 physics/observations/actions/settlement. Only pause granularity differs.
        from functools import partial
        from edge_joint.versioned_timing import VersionedTransition
        from edge_joint.constrained_timing import fingerprint
        physical=physical_checkpoint;before=digest(L.state());rng=random_state()
        v=fingerprint(service_engine.version(L,self.plan))
        saved={k:getattr(physical,k) for k in ('ROOT','charge','record_gradient','save_state','append','Transition')}
        failed=self.root/f'failed_attempts/io_read_pause/{name}.jsonl';expected={};matched=[]
        if failed.exists():
            import json
            expected={x['period']:x for x in [json.loads(line) for line in failed.read_text(encoding='utf8').splitlines()]}
        def append(path,z):
            if Path(path).parent.name=='node_dispatch':z['choices'].clear();return
            if Path(path).parent.name=='prefix' and z['period'] in expected:
                previous=expected[z['period']]['previous_scored'];current=z['previous_scored']
                fields=('period','old_matrix','proposed_matrix','active_matrix','trace_sha256','requests','reward_raw','penalized_delays','holding_cost','switch_cost','backlog_out','t_action','q_centered')
                assert all(core.fp(previous.get(k))==core.fp(current.get(k)) for k in fields),'Recovered evaluation physical prefix differs'
                assert core.fp(expected[z['period']]['credit'])==core.fp(z['credit']),'Recovered evaluation credit differs'
                matched.append(z['period'])
            saved['append'](path,z)
        def gradient(*args,**kwargs):raise AssertionError('Frozen evaluation attempted a gradient update')
        physical.ROOT=self.root;physical.charge=lambda run,period,start,tail=0,**kw:self.charge(self.plan,run,period,start,tail,**kw)
        physical.record_gradient=gradient;physical.save_state=lambda *args,**kwargs:None
        physical.append=append;physical.Transition=partial(VersionedTransition,ds_version=v)
        try:
            state=physical.initial(self.plan,L,case)
            z=physical.execute(self.plan,state,name,stop_after,train=False,policy=policy)
            L.s.actions=state['initial_S_actions'];restore_random(rng)
            assert digest(L.state())==before,'Frozen evaluation altered complete learning state'
            z.update(run=name,stage='evaluation',seed=L.seed,policy=policy,train=False,ds_version=v,
                     full_DS_state_frozen=True,true_reset=True,pause_boundary='complete168-step evaluation')
            core.publish_result(self.root,self.plan,name,z);annotate(self,L,z,name,False)
            service_engine.enforce_result_safety(z,False)
            if expected:
                assert set(matched)==set(expected)
                write(self.root/f'recovery/{name}.json',dict(matched_scored_prefixes=len(matched),frozen_state_preserved=True,failed_prefix_sha=sha(failed),physical_flow_reward_credit_match=True,at=now().isoformat()))
            return z
        finally:
            for k,val in saved.items():setattr(physical,k,val)
            restore_random(rng)
    def evaluate(self,L,case,name,policy=None):
        z=self.cached(name)
        if z is not None:
            assert z['case']==case and z['model_hashes']==L.hashes() and not z['train'];return z
        before=digest(L.state())
        z=self.long_episode(L,case,name,False,policy) if ARM=='multi' else self.ds_episode(L,case,name,train=False)
        assert digest(L.state())==before
        return z
