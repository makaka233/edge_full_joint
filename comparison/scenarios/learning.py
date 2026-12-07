"""Five scheme interfaces; reuse Gaussian PG, masked DDQN and timing DDQN.

The static scheme has one Gaussian action per real 168-step episode. Its actor
and existing small baseline consume the full discounted *observed* return at
termination. S keeps learning online. There is no nonterminal D bootstrap.
"""
from copy import deepcopy
from dataclasses import replace,asdict
from math import isfinite
from pathlib import Path
import time
import cloudpickle
import numpy as np
import torch
from . import environment as sc
from edge_joint import matched_service as m,adaptive_training as at
from edge_joint.adaptive_storage import random_state,restore_random
from edge_joint.inventory_joint import replay_snapshot,restore_replay,parameters
from edge_joint.lifecycle_learning import PlannedPlacementPolicy,PlannedTiming
from edge_joint.versioned_timing import VersionedTransition
from edge_d.world import LoadAwareHeuristic,stable_seed
from edge_s.agent import SReplay
from scripts import exp088_run as timing
from scripts import exp112_checkpoint_io as checkpoint_io
from scripts.exp090_run import statistics

def atomic(path,writer):
    from unittest.mock import patch
    assert Path(path).resolve().is_relative_to(sc.ROOT.resolve()),'EXP116 cannot write historical checkpoints'
    with patch.object(checkpoint_io,'LOG',sc.ROOT/'io_events.jsonl'):
        checkpoint_io.atomic(path,writer)

def publish(path,state):atomic(path,lambda f:torch.save(state,f))

class Paused(RuntimeError):pass

SCHEMES={
 'adaptive':dict(name='分阶段服务冗余部署与动态任务调度方案',organization='multi',learn=['D','S','T'],cycle='adaptive'),
 'aggregate':dict(name='完整服务聚合部署与动态任务调度方案',organization='mono',learn=['D','S'],cycle='2h'),
 'deterministic':dict(name='分阶段服务冗余部署与确定性任务调度方案',organization='multi',learn=['D','T'],cycle='adaptive'),
 'static':dict(name='静态分阶段服务冗余部署与动态任务调度方案',organization='multi',learn=['D','S'],cycle='static'),
 'periodic':dict(name='固定周期分阶段服务冗余部署与动态任务调度方案',organization='multi',learn=['D','S'],cycle='2h')}

class DeterministicScheduler(LoadAwareHeuristic):
    """Observation-only scheduler adapter; no network, optimizer or Replay."""
    updates=0
    actions=0

class Learners:
    def __init__(self,scheme,seed):
        self.scheme=scheme;self.seed=seed;self.cfg=m.c.r.settings(seed)
        if scheme!='deterministic':
            self.d,self.s,self.dopt,self.sreplay,self.gate,self.gopt=at.components(self.cfg)
            if scheme=='aggregate':self.s=m.MonolithicSchedulingAgent(seed,self.cfg.s_resource_q_prior)
        else:
            self.s=DeterministicScheduler()
            torch.manual_seed(stable_seed('EXP019',seed,'macro-initial'));self.gate=at.Gate()
            self.gate.hidden.requires_grad_(False);self.gate.policy.requires_grad_(False)
            self.gopt=torch.optim.Adam((p for p in self.gate.parameters() if p.requires_grad),lr=.001)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(m.key(seed,'D'));self.d=PlannedPlacementPolicy()
        self.dopt=torch.optim.Adam(self.d.parameters(),lr=self.cfg.d_lr)
        if 'T' in SCHEMES[scheme]['learn']:
            from scripts.exp105_staged import placeholder_scales
            self.t=PlannedTiming(m.key(seed,'T'),m.key(seed,'T_sampling'),m.key(seed,'T_behavior'),'B',placeholder_scales(),sampling_mode='current_version')
        self.offset=torch.zeros(8);self.steps=self.episodes=self.d_updates=self.value_updates=0
    def hashes(self):
        h=dict(D=m.c.r.old.weights_digest(self.d.state_dict()),baseline=m.c.r.old.weights_digest(self.gate.state_dict()))
        if hasattr(self.s,'online'):
            h.update(S_online=m.c.r.old.weights_digest(self.s.online.state_dict()),S_target=m.c.r.old.weights_digest(self.s.target.state_dict()))
        if hasattr(self,'t'):h.update(T=m.c.r.old.weights_digest(self.t.online.state_dict()),T_target=m.c.r.old.weights_digest(self.t.target.state_dict()))
        return h
    def counts(self):
        z=dict(D=self.d_updates,baseline=self.value_updates,training_gs=self.steps,episodes=self.episodes)
        if hasattr(self,'sreplay'):z.update(S=self.s.updates,S_actions=self.s.actions,S_replay=len(self.sreplay))
        if hasattr(self,'t'):z.update(T=self.t.updates,T_replay=len(self.t.replay),T_decisions=self.t.decisions)
        return z
    def state(self):
        z=dict(scheme=self.scheme,seed=self.seed,d=self.d.state_dict(),gate=self.gate.state_dict(),dopt=self.dopt.state_dict(),
            gopt=self.gopt.state_dict(),offset=self.offset,steps=self.steps,episodes=self.episodes,d_updates=self.d_updates,
            value_updates=self.value_updates,rng=random_state(),hashes=self.hashes())
        if hasattr(self,'sreplay'):z.update(s=self.s.state_dict(),s_actions=self.s.actions,sreplay=replay_snapshot(self.sreplay))
        if hasattr(self,'t'):z['t']=self.t.state()
        return z
    def restore(self,z):
        assert z['scheme']==self.scheme and z['seed']==self.seed
        assert ('t' in z)==hasattr(self,'t') and ('s' in z)==hasattr(self,'sreplay')
        for k in ('d','gate','dopt','gopt'):getattr(self,k).load_state_dict(z[k])
        if 's' in z:
            self.s.load_state_dict(z['s']);self.s.actions=z['s_actions'];self.sreplay.data=[];restore_replay(self.sreplay,z['sreplay'])
        if 't' in z:self.t.restore(z['t'])
        for k in ('steps','episodes','d_updates','value_updates'):setattr(self,k,z[k])
        self.offset=z['offset'].clone();restore_random(z['rng']);assert self.hashes()==z['hashes']

def save(L,path,identity,**meta):
    state=L.state();publish(Path(path),dict(identity=identity,state=state,scheme=L.scheme,learner_seed=L.seed,format='EXP115' if 'arm' in state else 'EXP116',**meta))
def load(path,identity):
    z=torch.load(path,map_location='cpu',weights_only=False);assert z['identity']==identity
    if z.get('format')=='EXP115':
        # Historical complete state does not store seed; save it at envelope.
        seed=z['learner_seed']
        L=m.Learners(seed,z['state'].get('t',{}).get('meta',{}).get('scales'),arm=z['state']['arm']);L.scheme=z['scheme']
    else:L=Learners(z['state']['scheme'],z['state']['seed'])
    L.restore(z['state'])
    assert m.digest(L.state())==m.digest(z['state']);return L,z

def require_timing_scales(L):
    scales=L.t.scales
    if (scales.get('unsealed') or not scales.get('source') or
        scales.get('source_steps') not in (8,5040) or not scales.get('source_hashes') or
        any(not isfinite(scales.get(key,0)) or scales.get(key,0)<=0 for key in ('C0','P0')) or
        not isfinite(scales.get('b0',float('nan')))):
        raise ValueError('T training requires sealed C0/P0 from this seed (8 GS engineering smoke or 5040 GS formal baseline)')
    return scales

def calibrate_timing_smoke(L,path,identity):
    """Seal the existing timing utility from one completed local DS smoke episode."""
    result=sc.read(path)
    if (result['protocol']!=identity or result['scheme']!=L.scheme or
        result['case']['seed']!=L.seed or not result['train'] or not result['complete_episode'] or
        len(result['rows'])!=8 or result['after']!=L.hashes()):
        raise ValueError('T smoke calibration requires the completed 8-GS DS result that produced the current model')
    rows=result['rows']
    cost=sum(r['holding_cost']+r['switch_cost'] for r in rows)
    penalty=sum(sum(r['penalized_delays']) for r in rows)
    if not all(isfinite(value) and value>0 for value in (cost,penalty)):
        raise ValueError('T smoke calibration requires positive finite cost and penalty totals')
    scales=dict(C0=cost/8*168,P0=penalty/8*168,A0=-sum(r['reward_raw'] for r in rows)/8*168,
        bA=-1/167,mean_cost_C0=1/167,mean_P_P0=1/167,b0=-2/167,source_steps=8,
        source='engineering smoke: this seed DS training',source_hashes={Path(path).as_posix():sc.sha(path)})
    m.c.seal_scales(L,scales)

def actor_update(L,features,macro,latent,returns,offset_index=0):
    """Original Gaussian likelihood, smooth-L1 baseline, clip5 and Adam."""
    mean=L.d.mean_from_features(features,None);_,value=L.gate(macro)
    target=value.new_tensor(returns);adv=target-value.detach();center=L.offset[offset_index].detach().clone()
    logp=torch.distributions.Normal(mean,L.cfg.sigma).log_prob(torch.tensor(latent,dtype=mean.dtype)).sum()
    before=parameters(L.d);loss=-logp*(adv-center)
    L.gopt.zero_grad(set_to_none=True);torch.nn.functional.smooth_l1_loss(value,target).backward()
    vg=float(torch.nn.utils.clip_grad_norm_(L.gate.parameters(),5.,error_if_nonfinite=True));L.gopt.step()
    L.dopt.zero_grad(set_to_none=True);loss.backward()
    dg=float(torch.nn.utils.clip_grad_norm_(L.d.parameters(),5.,error_if_nonfinite=True));L.dopt.step()
    L.offset[offset_index].lerp_(adv.detach(),at.D_CREDIT_CALIBRATION_RATE)
    L.d_updates+=1;L.value_updates+=1
    return dict(return_target=float(target),value=float(value.detach()),advantage=float(adv-center),D_gradient=dg,
        baseline_gradient=vg,D_change=float((parameters(L.d)-before).norm()),actual_D_actions=1,
        bootstrap=0.,true_terminal=True,credit='all real cohort rewards, gamma=.99, including terminal8s')

def freeze_config(L,**kw):
    # JointConfig already exposes freeze_s. The deterministic scheduler has no
    # fictitious learner and must never collect S learning transitions.
    return replace(L.cfg,freeze_s=L.scheme=='deterministic',**kw)

def summarize(rows,sim):
    ledger=m.c.legacy.ds.attach_real_completions(rows,sim)
    users={ (a[3],a[2],a[1]):a[0] for r in rows for a in r.get('arriving_users',[]) }
    for q in ledger:q['user']=users[(q['arrival'],q['service'],q['access'])]
    metrics=statistics(rows,ledger,sim.active_requests)
    metrics['completion_rate']=metrics['completed']/max(1,metrics['requests'])
    return ledger,metrics

class Runner:
    def __init__(self,protocol,root):
        self.p=protocol;self.root=Path(root);self.identity=sc.fp(protocol)
        for d in ('models','episodes','compact','states','updates'): (self.root/d).mkdir(parents=True,exist_ok=True)
    def charge(self,name,period,start,**extra):
        path=sc.ROOT/'budget.json';b=sc.read(path)
        if start:assert b['attempted']<self.p['physical_limit']
        b['attempted' if start else 'completed']+=1;sc.write(path,b)
        m.c.timing.append(sc.ROOT/'attempts.jsonl',dict(run=name,root=str(self.root),period=period,start=start,at=m.now().isoformat(),**extra))
    def output(self,L,name,cs,rows,sim,before,seconds,updates,train,extra=None):
        ledger,metrics=summarize(rows,sim)
        for r in rows:
            assert np.isfinite(r['reward_raw'])
            assert r['conservation_error']<1e-5 and r['capacity_error']<1e-5
            if not r['changed_bits']:assert r['switch_cost']==0
            r['penalized_delay_sum']=sum(r['penalized_delays'])
        z=dict(protocol=self.identity,scheme=L.scheme,scheme_name=SCHEMES[L.scheme]['name'],case=cs,run=name,train=train,
            before=before,after=L.hashes(),counts=L.counts(),updates=updates,rows=rows,metrics=metrics,seconds=seconds,
            ledger=ledger,external_step_hashes=[sc.fp([[a[0],a[1],a[2],round(a[3]-r['start'],9)] for a in r['arriving_users']]) for r in rows],
            physical_snapshot=sc.fp(sim.snapshot()),internal_wire=sim.internal_wire,entry_wire=sim.entry_wire,
            scenario_identity=sim.env.scenario_identity,complete_episode=len(rows)==cs['slots'],reset=True,**(extra or {}))
        if L.scheme=='aggregate':
            assert sim.internal_wire==0 and sim.decisions==sum(q.first_ready is not None for q in sim.requests)
            assert all(q.index<=1 for q in sim.requests) and not hasattr(L,'t')
        if L.scheme=='static':assert len({r['active_matrix'] for r in rows})==1
        sc.write(self.root/f'episodes/{name}.json',z)
        light={k:v for k,v in z.items() if k!='ledger'}
        light['rows']=[{k:v for k,v in r.items() if k not in ('arriving_users','penalized_delays','completed_delays','censored_requests','d_observation')} for r in rows]
        light['ledger_sha']=sc.sha(self.root/f'episodes/{name}.json');sc.write(self.root/f'compact/{name}.json',light)
        save(L,self.root/'models/last.pt',self.identity,job=name,result_sha=sc.sha(self.root/f'episodes/{name}.json'))
        print(m.now().isoformat(),name,metrics['task_e2e'],updates,flush=True);return z
    def ds(self,L,cs,name,train=True,family='S1',level=1.):
        assert L.scheme!='static' or not train,'Static training requires continuous168 initial-action credit'
        assert not train or cs['slots']==8
        env=sc.world(cs,self.p['candidate'],SCHEMES[L.scheme]['organization'],family,level)
        before=L.hashes();counts=L.counts();rng=random_state();actions=L.s.actions;holder={};tick=time.perf_counter()
        cfg=freeze_config(L,periods=cs['slots'],freeze_ds=not train,macro_mode='keep' if L.scheme=='static' else 'redeploy')
        def boundary(e,sim,p,phase):
            if phase=='end':holder['sim']=sim
            self.charge(name,p,phase=='start')
        up=at.PeriodUpdates(cfg,L.s,L.sreplay,L.episodes+1) if train and hasattr(L,'sreplay') else None
        factory=m.MonoSimulator if L.scheme=='aggregate' else m.c.r.ForkableMeasuredSimulator
        rows,credit,trans=at.episode(cfg,env,L.d,L.s,L.gate,cs['scene'],cs['split'],L.episodes+1,
            control=at.RolloutControl(environment_seed=cs['population'],decoder_seed=cs['decoder'],
                fixed_decoder_key=None if train else cs['decoder'],sample_d=None if train else False,epsilon=None if train else 0.),
            boundary=boundary,period_updates=up,simulator_factory=factory,profile=True)
        changes={}
        if train:
            if L.scheme=='deterministic':
                # Same EXP093 batched PG and baseline. S optimizer branch absent.
                returns=at.credit_targets(rows,cfg.gamma);values=torch.stack([v for _,_,v in credit]);adv=returns-values.detach()
                centered=adv-L.offset;discounts=cfg.gamma**torch.arange(len(rows))
                loss=sum(-lp*a*w for (_,lp,_),a,w in zip(credit,centered,discounts) if lp is not None)/len(rows)
                L.gopt.zero_grad(set_to_none=True);torch.nn.functional.smooth_l1_loss(values,returns).backward()
                vg=float(torch.nn.utils.clip_grad_norm_(L.gate.parameters(),5.,error_if_nonfinite=True));L.gopt.step()
                L.dopt.zero_grad(set_to_none=True);loss.backward();dg=float(torch.nn.utils.clip_grad_norm_(L.d.parameters(),5.,error_if_nonfinite=True));L.dopt.step()
                L.offset.lerp_(adv.detach(),at.D_CREDIT_CALIBRATION_RATE);changes=dict(D_gradient=dg,baseline_gradient=vg,S_learner_absent=True)
            else:
                changes=at.update(cfg,L.d,L.s,L.dopt,L.sreplay,L.gate,L.gopt,rows,credit,trans,L.episodes+1,L.d_updates,
                    period_updates=up,d_credit_offset=L.offset)
            L.d_updates+=1;L.value_updates+=1;L.episodes+=1;L.steps+=cs['slots']
        else:L.s.actions=actions;restore_random(rng);assert L.hashes()==before
        updates={k:L.counts()[k]-counts[k] for k in ('D','baseline','S','T') if k in counts}
        return self.output(L,name,cs,rows,holder['sim'],before,time.perf_counter()-tick,updates,train,dict(changes=changes))

    def evaluate(self,L,cs,name,family='S1',level=1.,resume=False):
        if L.scheme=='static' or hasattr(L,'t'):
            return self.continuous(L,cs,name,train=False,family=family,level=level,resume=resume)
        assert not resume
        self.resumed=L
        return self.ds(L,cs,name,train=False,family=family,level=level)

    def continuous(self,L,cs,name,train=True,stop_after=None,family='S1',level=1.,resume=False,
                   checkpoint_extra=None,settled_guard=None):
        """Queue-preserving static D/S or frozen-D/S timing rollouts.

        Checkpoints contain actual queues, cohorts, pending credit, replay, all
        optimizer/target/RNG states. A prefix never receives an invented tail.
        """
        horizon=cs['slots']
        assert L.scheme=='static' or hasattr(L,'t')
        assert 1<=horizon<=168 and (horizon==168 or (not train and L.scheme!='static'))
        file=self.root/f'states/{name}.pkl'
        if resume:
            with file.open('rb') as f:s=cloudpickle.load(f)
            assert s['protocol']==self.identity and s['case']==cs
            assert s['family']==family and s['level']==level
            restore_random(s['rng']);L=s['L']
            assert s['snapshot_hash']==sc.fp(s['sim'].snapshot())
            assert s['learning_hash']==m.digest(L.state())
        else:
            assert not file.exists(),'Existing real state requires explicit resume'
        if train and hasattr(L,'t'):
            scales=require_timing_scales(L)
            sc.write(self.root/f'updates/{name}.scales.json',scales)
        if not resume:
            env=sc.world(cs,self.p['candidate'],SCHEMES[L.scheme]['organization'],family,level)
            s=dict(e=env,L=L,sim=None,ctx=timing.context(),rows=[],cohorts=[],next=1,case=cs,
                initial_hashes=L.hashes(),initial_counts=L.counts(),initial_learning=m.digest(L.state()),initial_rng=random_state(),
                initial_actions=L.s.actions,protocol=self.identity,seconds=0.,family=family,level=level,batch_new=0)
            if L.scheme=='static':
                with torch.no_grad():
                    features=L.d.features(env);mean=L.d(env);macro=at.macro_state(env,None,env.w.node_demand(),None,0,168)
                rng=np.random.default_rng(stable_seed('EXP019',cs['population'],cs['split'],cs['scene'],0,'policy'))
                # Account for the fixed redeploy choice draw used by original D/S.
                rng.random();latent=mean.numpy()+L.cfg.sigma*rng.normal(size=mean.shape) if train else mean.numpy()
                decode_key=stable_seed('EXP019',cs['decoder'],cs['split'],cs['scene'],0,'decode') if train else cs['decoder']
                matrix=at.decode_placement(L.cfg,env,latent,decode_key).matrix
                s.update(features=features,macro=macro,latent=latent,matrix=matrix,up=at.PeriodUpdates(L.cfg,L.s,L.sreplay,L.episodes+1) if train else None)
            else:
                desc=dict(D=L.hashes()['D'],S=L.hashes().get('S_online','LoadAwareHeuristic:'+sc.sha('edge_d/world.py')),
                    execution=self.p['execution_identity'],scenario=dict(family=family,level=level),config=asdict(freeze_config(L,freeze_ds=True)))
                if train:L.t.bind(desc)
                s['prepared']=timing.observation(env,None,s['ctx'],1,cs,(freeze_config(L,freeze_ds=True),L.d,L.s,L.gate))
        tick=time.perf_counter();env=s['e'];end=horizon if stop_after is None else stop_after
        assert s['next']<=end<=horizon
        def checkpoint():
            s['rng']=random_state();s['learning_hash']=m.digest(L.state());s['snapshot_hash']=sc.fp(s['sim'].snapshot())
            if checkpoint_extra is not None:
                s['coadapt']=checkpoint_extra()
            atomic(file,lambda f:cloudpickle.dump(s,f,protocol=5))
        for period in range(s['next'],end+1):
            if (sc.ROOT/'PAUSE_REQUESTED').exists() and s['sim'] is not None:
                checkpoint();self.resumed=L;return dict(paused=True,next_period=period)
            sim=s['sim'];self.charge(name,period,True)
            if L.scheme=='static':
                cfg=freeze_config(L,periods=period,freeze_ds=not train,macro_mode='keep')
                holder={}
                def boundary(e,ss,p,phase):
                    if phase=='end':holder['sim']=ss
                prior=len(sim.requests) if sim is not None else 0
                with torch.no_grad():
                    rr=at.episode(cfg,env,L.d,L.s,L.gate,cs['scene'],cs['split'],L.episodes+1,
                        recorded_matrices=[s['matrix']]+[None]*(period-1),continuation=(period-1,sim) if sim is not None else None,
                        external_collection=at.ExternalCollection(L.steps+period,168,s['ctx']['previous']) if train else None,
                        boundary=boundary,simulator_factory=m.c.r.ForkableMeasuredSimulator,profile=True,finalize=period==168,
                        control=at.RolloutControl(environment_seed=cs['population'],decoder_seed=cs['decoder'],sample_d=False,
                            epsilon=None if train else 0.))[0]
                assert len(rr)==1;row=rr[0];sim=holder['sim'];cohort=sim.requests[prior:]
                s['ctx']['previous']=env.w.node_demand().copy()
                assert np.array_equal(sim.deployment,s['matrix'])
                if train:
                    row['s_boundary']=s['up'].advance(sim.transitions,L.steps+period)
            else:
                a=L.t;prepared=s['prepared'];obs=None if period==1 else [*prepared['x'],(169-period)/167]
                eps=a.epsilon() if train else 0.
                called=False
                if period==1:action,q,explored=1,None,False
                else:
                    action,q,explored=a.act(obs,eps)
                    called=True
                    if train:a.decisions+=1
                sim,row,cohort=timing.step(env,sim,s['ctx'],period,cs,(freeze_config(L,freeze_ds=True),L.d,L.s,L.gate),prepared,action,finalize=period==horizon)
                nxt=timing.observation(env,sim,s['ctx'],period+1,cs,(freeze_config(L,freeze_ds=True),L.d,L.s,L.gate)) if period<horizon else None
                row.update(t_called=called,t_action=action if called else None,q_centered=q,t_epsilon=eps,t_explored=explored)
            if s['rows']:timing.settle(env,s['rows'][-1],s['cohorts'][-1])
            if period==horizon:timing.settle(env,row,cohort)
            s['rows'].append(row);s['cohorts'].append(cohort)
            if L.scheme!='static' and period>1:
                released=[s['rows'][-2]]+([row] if period==horizon else [])
                assert all(sim.now>=r['score_deadline'] for r in released)
                P=sum(sum(r['penalized_delays']) for r in released);N=sum(r['requests'] for r in released)
                audit=prepared['audit']
                tr=VersionedTransition(obs,action,[*nxt['x'],(168-period)/167] if nxt else [0.]*len(obs),period==horizon,period,169-period,
                    row['holding_cost']+row['switch_cost'],P,N,sum(r['delay_cost'] for r in released),cs['id'],'factual',
                    audit['deployment_age_seconds']/3600,audit['command_age_seconds']/3600,a.decisions if train else period-1,
                    observation_available_micro=(period-1)*24,credit_available_micro=sim.now,ds_version=a.current_version)
                row.update(released_P=P,released_N=N,released_cohorts=[r['period'] for r in released],utility_train=a.utilities([tr])[0])
                if train:a.add([tr]);s['batch_new']+=1;a.factual_clock+=1
            if L.scheme!='static':
                s['prepared']=nxt
                if train and period%8==0:
                    count=min(16,2*s['batch_new']) if len(a.eligible())>=64 else 0
                    for _ in range(count):m.c.timing.append(self.root/f'updates/{name}.jsonl',dict(period=period,**a.update()))
                    s['batch_new']=0
            s.update(sim=sim,next=period+1)
            self.charge(name,period,False,events=sim.events,tail=8 if period==horizon else 0)
            if settled_guard is not None:
                settled_guard(s['rows'])
            if period%8==0:
                s['seconds']+=time.perf_counter()-tick;tick=time.perf_counter();checkpoint()
                sc.write(sc.ROOT/'progress.json',dict(run=name,period=period,counts=L.counts(),budget=sc.read(sc.ROOT/'budget.json'),at=m.now().isoformat()))
                print(m.now().isoformat(),name,period,L.counts(),flush=True)
        s['seconds']+=time.perf_counter()-tick
        self.resumed=L
        if end<horizon:
            checkpoint();sc.write(self.root/f'prefix.{name}.json',dict(next_period=s['next'],complete=False,rows=s['rows'][:-1],counts=L.counts(),snapshot=sc.sha(file)))
            return dict(complete=False,next_period=s['next'],counts=L.counts())
        extra={}
        if L.scheme=='static' and train:
            target=sum(L.cfg.gamma**i*r['reward_raw'] for i,r in enumerate(s['rows']))
            extra['D_credit']=actor_update(L,s['features'],s['macro'],s['latent'],target)
        if train:L.steps+=horizon;L.episodes+=1
        else:
            L.s.actions=s['initial_actions'];restore_random(s['initial_rng'])
            assert m.digest(L.state())==s['initial_learning'],'Frozen evaluation altered learning state'
        if L.scheme!='static':
            assert L.hashes()['D']==s['initial_hashes']['D']
            if 'S_online' in L.hashes():assert L.hashes()['S_online']==s['initial_hashes']['S_online']
            L.s.actions=s['initial_actions']
            C=sum(r['holding_cost']+r['switch_cost'] for r in s['rows'][1:]);P=sum(sum(r['penalized_delays']) for r in s['rows'])
            if horizon>1:
                assert np.isclose(sum(r.get('utility_train',0.) for r in s['rows']),-C/L.t.scales['C0']-L.t.lam*P/L.t.scales['P0'])
            commands=[r['t_action'] for r in s['rows'] if r.get('t_called')]
            assert len(commands)==horizon-1 and all(a in (0,1) for a in commands)
            extra['timing_decisions']=dict(calls=len(commands),KEEP=commands.count(0),REDEPLOY=commands.count(1),
                matrix_changes=sum(r['active_matrix']!=r['old_matrix'] for r in s['rows'][1:]))
            extra['timing_scales']=L.t.scales
        updates={k:L.counts()[k]-s['initial_counts'][k] for k in ('D','baseline','S','T') if k in s['initial_counts']}
        z=self.output(L,name,cs,s['rows'],s['sim'],s['initial_hashes'],s['seconds'],updates,train,extra)
        s['completed_result_sha']=sc.sha(self.root/f'episodes/{name}.json');checkpoint();return z


class CoadaptSimulator(m.c.r.ForkableMeasuredSimulator):
    """Preserve dispatch-origin clocks for pending transitions at the real tail."""

    def end_replay(self):
        start = len(self.transitions)
        super().end_replay()
        for tr in self.transitions[start:]:
            tr.version,tr.collection_step,tr.window_index = self.dispatch_tags.pop((tr.request_id,tr.stage_index))


def scheduling_sample(tr):
    return [tr.collection_step,tr.request_id,tr.stage_index,tr.version,tr.action,float(tr.reward),
            np.packbits(tr.mask).tobytes().hex(),np.packbits(tr.next_mask).tobytes().hex(),bool(tr.terminated)]


class CoadaptScheduling:
    """Update the real S learner per GS from a continuous, fixed-policy actor."""

    def __init__(self, learner, replay, clock, index, emit):
        self.replay = replay
        self.clock = clock
        self.emit = emit
        self.update = at.PeriodUpdates(learner.cfg,learner.s,replay,index)
        self.recorded = 0
        self.layouts = {}
        self.previous_demand = None

    def checkpoint(self):
        return dict(S=self.update.s.state_dict(), replay=replay_snapshot(self.replay),
                    rng=self.update.rng.bit_generator.state, clock=self.clock,
                    budget=self.update.budget, recorded=self.recorded,
                    layouts=self.layouts, previous_demand=self.previous_demand)

    def collect_episode(self,cfg,env,d,s,g,scene,split,index,**settings):
        recorded = at.ExternalCollection(self.clock+1,168,self.previous_demand,self.recorded)
        settings.update(external_collection=recorded,simulator_factory=CoadaptSimulator)
        return at.episode(replace(cfg,freeze_ds=False),env,d,s,g,scene,split,index,**settings)

    def observe_step(self,step,env,sim,ctx,period,case,model,prepared,action,finalize=False):
        from unittest.mock import patch
        # Delegate candidate, activation, observations and scoring to the original timing step.
        previous_demand = prepared['demand'].copy()
        with patch.object(timing,'episode',self.collect_episode):
            sim,row,cohort = step(env,sim,ctx,period,case,model,prepared,action,finalize=finalize)
        first_clock = self.clock - period + 1
        self.clock += 1
        self.layouts[self.clock] = sim.deployment.copy()
        self.previous_demand = previous_demand
        transitions = sim.transitions
        if self.recorded + len(transitions) > sim.decisions:
            raise AssertionError('S stage recorded more than once')
        for tr in transitions:
            stages = env.c.services[sim.requests[tr.request_id].arrival.service]
            assert first_clock < tr.collection_step <= self.clock and tr.version == model[2].version
            assert np.array_equal(tr.mask,self.layouts[tr.collection_step][stages[tr.stage_index]]) and tr.mask[tr.action]
            if not tr.terminated:
                assert np.array_equal(tr.next_mask,sim.deployment[stages[tr.stage_index+1]])
        self.emit('S_experience',dict(period=period,clock=self.clock,behavior_version=model[2].version,
                                      action=action,layout=row['active_matrix'],candidate=row['candidate_matrix'],
                                      samples=[scheduling_sample(tr) for tr in transitions]))
        self.recorded += len(transitions)
        summary = self.update.advance(transitions,self.clock)
        self.update.cursor = 0
        sim.transitions = []
        if finalize:
            assert self.recorded == sim.decisions and not sim.dispatch_tags
        row['coadapt_S'] = summary
        return sim,row,cohort
