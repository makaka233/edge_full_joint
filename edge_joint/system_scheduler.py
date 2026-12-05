"""EXP124 global-event masked actor-critic with conserved system reward.

This opt-in learner does not alter the simulator, routes, masks or local stage
transition code. Its own successor is the next actual global scheduling event.
"""
from __future__ import annotations
from copy import deepcopy
from dataclasses import dataclass
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from edge_s.agent import original_s_config, resource_advantage


GAMMA=.99
CENTRAL_DIM=1381
POLICY_NORMALIZER=4096.


def event_discount(delta_seconds, gamma=GAMMA):
    if delta_seconds < -1e-8:raise ValueError('Event time reversed')
    return float(gamma**(max(0.,float(delta_seconds))/24.))


def compensated_release(rho, macro_index, publication_time, gamma=GAMMA):
    """Publish legally known rho once, preserving its original macro discount."""
    if macro_index < 0 or publication_time < 24*(macro_index+1)-1e-7:
        raise ValueError('Macro reward cannot be released before its window ends')
    return float(gamma**(macro_index-float(publication_time)/24.)*rho)


def cohort_accounting(requests, start, end, deadline, observed_at, penalty):
    """Reconstruct the integral of resident requests only after legal settlement.

N is the actual cohort size and is never used before arrivals close. Completion
after the original deadline cannot rewrite either the integral or its penalty.
"""
    if observed_at < deadline-1e-8 or observed_at < end-1e-8:
        raise ValueError('Cohort denominator or deadline outcome is not yet known')
    points=[];delays=[];censored=0;ids=[]
    for request in requests:
        arrival=float(request.arrival.time)
        if not start <= arrival < end:raise ValueError('Wrong arrival cohort')
        finish=request.finish
        if finish is not None and finish > observed_at+1e-8:
            raise ValueError('Future completion result is unavailable')
        ontime=finish is not None and finish<=deadline
        stop=float(finish) if ontime else float(deadline)
        if stop<arrival:raise ValueError('Completion predates arrival')
        points.extend(((arrival,1),(stop,-1)))
        delays.append(stop-arrival+(0. if ontime else float(penalty)))
        censored+=int(not ontime);ids.append(request.id)
    if len(set(ids))!=len(ids):raise ValueError('Request counted twice')
    active=0;previous=float(start);integral=0.
    grouped={}
    for time,delta in points:grouped[time]=grouped.get(time,0)+delta
    for time,delta in sorted(grouped.items()):
        integral+=active*(time-previous);active+=delta;previous=time
        if active<0:raise AssertionError('Negative resident request count')
    assert active==0
    total=integral+float(penalty)*censored
    assert abs(total-sum(delays))<=1e-8*max(1.,abs(total))
    count=len(requests)
    return dict(requests=count,residence_integral=integral,penalty_sum=float(penalty)*censored,
        total_penalized_delay=total,delay_cost=10*total/count if count else 0.,censored=censored,
        observed_at=float(observed_at),deadline=float(deadline),denominator_known=True)


class MaskedActor(nn.Module):
    def __init__(self, hidden=32, resource_q_prior=True, latency_ref=1.):
        super().__init__();self.resource_q_prior=resource_q_prior;self.latency_ref=latency_ref
        self.encoder=nn.Sequential(nn.Linear(24,hidden),nn.Tanh(),nn.Linear(hidden,hidden),nn.Tanh())
        # Nonlinearity is essential: a linear pooled-context term would add
        # the same scalar to every logit and disappear in the softmax.
        self.head=nn.Sequential(nn.Linear(2*hidden,hidden),nn.Tanh(),nn.Linear(hidden,1))
    def forward(self,obs,mask):
        h=self.encoder(obs);global_h=h.mean(-2,keepdim=True).expand_as(h)
        logits=self.head(torch.cat((h,global_h),-1)).squeeze(-1)
        if self.resource_q_prior:logits=logits+resource_advantage(obs,self.latency_ref)
        if not torch.all(mask.any(-1)):raise ValueError('No legal scheduling node')
        return logits.masked_fill(~mask,-torch.inf)


class CentralValue(nn.Module):
    def __init__(self):
        super().__init__();self.net=nn.Sequential(nn.Linear(CENTRAL_DIM,64),nn.Tanh(),nn.Linear(64,32),nn.Tanh(),nn.Linear(32,1))
    def forward(self,x):return self.net(x).squeeze(-1)


def central_state(env,sim,request,global_gs):
    """Current physical summary; no trajectory scan or future completion reads.

All 896 deployed relations and all 104 link backlogs remain identity ordered.
Job moments reduce aggregate aliasing but are not a proof of Markov sufficiency.
"""
    capacity=np.asarray(env.w.nodes[:,0],dtype=float)
    cpu_work=np.asarray([r.outstanding() for r in sim.cpu])/capacity
    cpu_count=np.asarray([len(r.jobs) for r in sim.cpu])
    moments=[]
    for n,r in enumerate(sim.cpu):
        remaining=[max(0.,j.remaining-j.rate*(sim.now-r.last))/capacity[n] for j in r.jobs.values()]
        moments.extend((sum(x*x for x in remaining),max(remaining,default=0.)))
    wire=np.asarray([r.outstanding()/r.capacity for r in sim.wired])
    wireless=np.asarray([r.outstanding()/r.capacity for r in sim.wireless])
    demand=np.asarray(env.w.node_demand())
    regional=np.stack([demand[np.asarray(env.w.regions)==i].sum(0) for i in range(4)])
    stage=env.c.services[request.arrival.service][request.index]
    plan=env.w.user_plan.summary(env.w.plan_period)
    x=np.r_[sim.deployment.astype(float).ravel(),
        np.log1p(cpu_work),np.log1p(cpu_count),np.log1p(np.maximum(sim.inflight_cpu,0)/capacity),
        np.log1p(moments),np.log1p(wire),np.log1p(wireless),
        (sim.deployment.T@env.spec/env.capacity).ravel(),regional.ravel()/8.,plan,
        np.eye(28)[stage],np.eye(32)[request.source],
        [sim.now/4032.,max(0.,4032.-sim.now)/4032.,np.log1p(sim.active_requests),
         np.log1p(max(0.,sim.now-request.arrival.time)),(global_gs%168)/168.]]
    assert x.shape==(CENTRAL_DIM,),(x.shape,CENTRAL_DIM)
    if not np.isfinite(x).all():raise ValueError('Nonfinite system observation')
    return x.astype(np.float32)


@dataclass
class GlobalTransition:
    obs:np.ndarray
    mask:np.ndarray
    central:np.ndarray
    action:int
    probability:float
    logp:float
    value:float
    time:float
    request:int
    stage:int
    global_gs:int
    versions:tuple
    reward:float=0.
    next_central:np.ndarray|None=None
    next_obs:np.ndarray|None=None
    next_mask:np.ndarray|None=None
    next_request:int|None=None
    next_stage:int|None=None
    next_time:float|None=None
    next_versions:tuple|None=None
    bootstrap_versions:tuple|None=None
    discount:float|None=None
    terminal:bool=False


class SystemSchedulingAgent:
    """Fresh global event experience, one update per requested real interval.

Boundary updates wait until the next real ready event. This closes the previous
transition before changing S parameters; no fake boundary successor is created.
"""
    def __init__(self,seed,resource_q_prior=True,learning_rate=.0003,gamma=GAMMA):
        self.config=original_s_config(seed);self.c=self.config;self.features=24;self.device=torch.device('cpu')
        self.gamma=float(gamma);self.resource_q_prior=bool(resource_q_prior)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(seed)+941)
            self.online=MaskedActor(resource_q_prior=resource_q_prior,latency_ref=self.config.latency_ref_seconds)
            self.critic=CentralValue()
        self.optimizer=torch.optim.Adam(self.online.parameters(),lr=learning_rate)
        self.critic_optimizer=torch.optim.Adam(self.critic.parameters(),lr=learning_rate)
        assert not ({id(p) for p in self.online.parameters()} & {id(p) for p in self.critic.parameters()})
        self.actions=self.updates=self.version=self.completed=self.trained_samples=0
        self.pending=None;self.buffer=[];self.update_due=False;self.context=None
        self.update_history=[];self.transition_audit=[];self.last_decision=None
        self.decision_logger=None
        self.world=None;self.publications=[];self.publication_ids=set();self.prefix_discounted=0.
        self.discounted_releases=self.discounted_assigned=0.;self._world_time=0.

    def begin_world(self,world_id):
        if self.pending is not None or self.buffer:raise ValueError('Cannot discard unfinished global experience')
        self.world=world_id;self.publications=[];self.publication_ids=set();self.prefix_discounted=0.
        self.discounted_releases=self.discounted_assigned=0.;self._world_time=0.;self.update_due=False

    def set_context(self,env,sim,request,global_gs,D_version,T_version,train):
        self.context=dict(env=env,sim=sim,request=request,global_gs=int(global_gs),D_version=int(D_version),T_version=int(T_version),train=bool(train))

    def set_test_context(self,*,time,central,request,stage,global_gs,D_version=0,T_version=0,train=True):
        """Zero-GS deterministic fixture hook; production uses real set_context."""
        self.context=dict(time=float(time),central=np.asarray(central,dtype=np.float32),request=int(request),stage=int(stage),
            global_gs=int(global_gs),D_version=int(D_version),T_version=int(T_version),train=bool(train))

    def _context(self):
        if self.context is None:raise ValueError('A true global ready context is required')
        c=self.context
        if 'sim' in c:
            sim,r=c['sim'],c['request']
            return float(sim.now),central_state(c['env'],sim,r,c['global_gs']),r.id,r.index,c
        return c['time'],c['central'],c['request'],c['stage'],c

    def scheduler(self,rng,epsilon=0.):
        # Legacy epsilon is not the behavior policy of this new actor.
        def act(obs,mask):return self.act(obs,mask,rng)
        return act

    def act(self,obs,mask,rng,epsilon=None):
        obs=np.asarray(obs,dtype=np.float32);mask=np.asarray(mask,dtype=bool)
        if obs.shape!=(32,24) or mask.shape!=(32,) or not mask.any():raise ValueError('Invalid stage observation/mask')
        time,central,rid,stage,c=self._context();train=c['train']
        if time<self._world_time-1e-8:raise ValueError('Global scheduling order reversed')
        self._world_time=time
        versions=(c['D_version'],self.version,c['T_version'])
        closed=self.pending if train else None
        if closed is not None:self._close(time,central,obs,mask,rid,stage,versions,False)
        if train and self.update_due and self.buffer:
            with torch.no_grad():bootstrap=float(self.critic(torch.from_numpy(central)))
            self._update(bootstrap,time)
            versions=(c['D_version'],self.version,c['T_version'])
            if closed is not None:
                # Actual successor action uses the freshly updated actor; the
                # bootstrap prediction used the preceding critic version.
                closed.next_versions=versions
                self.transition_audit[-1]['next_versions']=versions
        with torch.no_grad():
            logits=self.online(torch.from_numpy(obs),torch.from_numpy(mask))
            probability=torch.softmax(logits,-1).numpy().astype(float)
            probability=probability/probability.sum()
            action=int(rng.choice(32,p=probability)) if train else int(np.argmax(probability))
            value=float(self.critic(torch.from_numpy(central))) if train else 0.
        self.actions+=1
        self.last_decision=dict(world=self.world,time=time,request=rid,stage=stage,action=action,
            probability=float(probability[action]),logp=math.log(float(probability[action])),
            entropy=float(-(probability[probability>0]*np.log(probability[probability>0])).sum()),
            legal=np.flatnonzero(mask).tolist(),greedy=int(np.argmax(probability)),versions=versions,train=train)
        if train:
            self.pending=GlobalTransition(obs.copy(),mask.copy(),central.copy(),action,float(probability[action]),
                math.log(float(probability[action])),value,time,int(rid),int(stage),c['global_gs'],versions)
        if self.decision_logger is not None:self.decision_logger(deepcopy(self.last_decision))
        return action

    def _close(self,time,central,obs,mask,rid,stage,versions,terminal):
        p=self.pending
        if p is None:return
        if time < p.time-1e-8:raise ValueError('Global event successor predates action')
        p.next_time=float(time);p.discount=event_discount(time-p.time,self.gamma);p.terminal=bool(terminal)
        p.next_central=None if central is None else np.asarray(central,dtype=np.float32).copy()
        p.next_obs=None if obs is None else np.asarray(obs,dtype=np.float32).copy()
        p.next_mask=None if mask is None else np.asarray(mask,dtype=bool).copy()
        p.next_request=rid;p.next_stage=stage;p.next_versions=versions;p.bootstrap_versions=versions
        self.buffer.append(p);self.completed+=1
        self.discounted_assigned+=self.gamma**(p.time/24)*p.reward
        self.transition_audit.append(dict(world=self.world,request=p.request,stage=p.stage,time=p.time,action=p.action,
            probability=p.probability,versions=p.versions,next_request=rid,next_stage=stage,next_time=float(time),
            next_versions=versions,bootstrap_versions=versions,delta_seconds=float(time-p.time),discount=p.discount,reward=p.reward,
            terminal=bool(terminal),global_gs=p.global_gs))
        self.pending=None

    def publish(self,rho,macro_index,time,publication_id=None):
        key=publication_id if publication_id is not None else (self.world,int(macro_index))
        if key in self.publication_ids:raise ValueError('System reward publication duplicated')
        released=compensated_release(float(rho),int(macro_index),float(time),self.gamma)
        if time<self._world_time-1e-8:raise ValueError('Reward publication arrived out of causal order')
        discounted=self.gamma**(float(time)/24)*released
        if self.pending is None:
            if self.actions and self.world is None:raise ValueError('Missing world identity')
            # A genuine no-S-action prefix, not a fabricated policy transition.
            self.prefix_discounted+=discounted
        else:self.pending.reward+=event_discount(float(time)-self.pending.time,self.gamma)*released
        self.discounted_releases+=discounted;self.publication_ids.add(key);self._world_time=float(time)
        record=dict(world=self.world,id=key,macro_index=int(macro_index),time=float(time),rho=float(rho),released=released,
            discounted=discounted,assigned_event=None if self.pending is None else [self.pending.request,self.pending.stage,self.pending.time])
        self.publications.append(record)
        self.assert_credit_identity()
        return record

    def assert_credit_identity(self):
        pending=0. if self.pending is None else self.gamma**(self.pending.time/24)*self.pending.reward
        assigned=self.prefix_discounted+self.discounted_assigned+pending
        if abs(assigned-self.discounted_releases)>1e-8*max(1.,abs(self.discounted_releases)):
            raise AssertionError('Global event credit duplicated or omitted')
        return dict(discounted_publications=self.discounted_releases,discounted_event_rewards=assigned,
            prefix_no_action=self.prefix_discounted,error=assigned-self.discounted_releases,
            pending_unclosed_reward=pending,publications=len(self.publications))

    def request_update(self):self.update_due=True

    def finish_world(self,time):
        if self.pending is not None:self._close(float(time),None,None,None,None,None,None,True)
        self.assert_credit_identity()
        if self.buffer:self._update(0.,float(time))
        self.update_due=False
        return self.assert_credit_identity()

    @torch.enable_grad()
    def _update(self,bootstrap,at_time):
        data=self.buffer
        if not data:return None
        if len({x.versions[1] for x in data})!=1 or data[0].versions[1]!=self.version:
            raise AssertionError('Fresh actor batch contains stale policy versions')
        targets=[];g=float(bootstrap)
        for tr in reversed(data):g=tr.reward+(0. if tr.terminal else tr.discount*g);targets.append(g)
        targets=np.asarray(targets[::-1],dtype=np.float32)
        before=torch.cat([p.detach().flatten().clone() for p in self.online.parameters()])
        cbefore=torch.cat([p.detach().flatten().clone() for p in self.critic.parameters()])
        self.optimizer.zero_grad(set_to_none=True);self.critic_optimizer.zero_grad(set_to_none=True)
        loss_total=value_total=entropy_total=error_total=0.;max_logp_error=0.;n=len(data)
        for start in range(0,n,512):
            chunk=data[start:start+512];obs=torch.from_numpy(np.stack([x.obs for x in chunk]));mask=torch.from_numpy(np.stack([x.mask for x in chunk]))
            central=torch.from_numpy(np.stack([x.central for x in chunk]));act=torch.tensor([x.action for x in chunk])
            logits=self.online(obs,mask);distribution=torch.distributions.Categorical(logits=logits)
            logp=distribution.log_prob(act);old=torch.tensor([x.logp for x in chunk],dtype=torch.float32)
            max_logp_error=max(max_logp_error,float((logp.detach()-old).abs().max()))
            target=torch.from_numpy(targets[start:start+len(chunk)]);baseline=torch.tensor([x.value for x in chunk])
            weight=torch.tensor([self.gamma**(x.time/24) for x in chunk],dtype=torch.float32)
            # No local stage reward, heuristic label or entropy action bonus.
            aloss=-(weight*logp*(target-baseline)).sum()/POLICY_NORMALIZER
            value=self.critic(central);vloss=F.smooth_l1_loss(value,target,reduction='sum')/n
            aloss.backward();vloss.backward()
            loss_total+=float(aloss.detach());value_total+=float(vloss.detach())
            entropy_total+=float(distribution.entropy().detach().sum())/n
            error_total+=float((value.detach()-target).abs().sum())/n
        if max_logp_error>2e-5:raise AssertionError(('S policy changed before fresh on-policy update',max_logp_error))
        grad=float(torch.nn.utils.clip_grad_norm_(self.online.parameters(),5.))
        cgrad=float(torch.nn.utils.clip_grad_norm_(self.critic.parameters(),5.))
        if not np.isfinite([loss_total,value_total,grad,cgrad]).all():raise FloatingPointError('Nonfinite global scheduling gradient')
        self.optimizer.step();self.critic_optimizer.step();self.updates+=1;self.version+=1;self.trained_samples+=n
        after=torch.cat([p.detach().flatten() for p in self.online.parameters()]);cafter=torch.cat([p.detach().flatten() for p in self.critic.parameters()])
        z=dict(world=self.world,at_time=float(at_time),updates=self.updates,version=self.version,samples=n,total_samples=self.trained_samples,
            first_global_gs=data[0].global_gs,last_global_gs=data[-1].global_gs,actor_loss=loss_total,value_loss=value_total,
            grad_norm=grad,critic_grad_norm=cgrad,parameter_delta=float(torch.linalg.vector_norm(after-before)),
            critic_parameter_delta=float(torch.linalg.vector_norm(cafter-cbefore)),entropy=entropy_total,value_MAE=error_total,
            max_behavior_logp_error=max_logp_error,bootstrap=float(bootstrap),reward_nonzero=sum(x.reward!=0 for x in data),
            different_request_successors=sum(x.next_request is not None and x.next_request!=x.request for x in data),
            policy_normalizer=POLICY_NORMALIZER,
            approximations='finite block bootstrap, gradient clipping and evolving D/T; no differentiating through physical actions or co-learners')
        self.update_history.append(z);self.buffer=[];self.update_due=False
        return z

    def drain_updates(self):
        out=self.update_history;self.update_history=[];return out
    def drain_transitions(self):
        out=self.transition_audit;self.transition_audit=[];return out
    def for_evaluation(self):
        """Clone model identity without copying/discarding the training experience."""
        result=SystemSchedulingAgent(self.config.seed,self.resource_q_prior,
            self.optimizer.param_groups[0]['lr'],self.gamma)
        result.online.load_state_dict(deepcopy(self.online.state_dict()))
        result.critic.load_state_dict(deepcopy(self.critic.state_dict()))
        for name in ('actions','updates','version','completed','trained_samples'):
            setattr(result,name,getattr(self,name))
        return result
    def state_dict(self):
        return deepcopy(dict(algorithm='EXP124_global_event_actor_critic',seed=self.config.seed,online=self.online.state_dict(),critic=self.critic.state_dict(),
            optimizer=self.optimizer.state_dict(),critic_optimizer=self.critic_optimizer.state_dict(),gamma=self.gamma,
            resource_q_prior=self.resource_q_prior,policy_normalizer=POLICY_NORMALIZER,
            actions=self.actions,updates=self.updates,version=self.version,completed=self.completed,trained_samples=self.trained_samples,
            pending=self.pending,buffer=self.buffer,update_due=self.update_due,world=self.world,
            publications=self.publications,publication_ids=self.publication_ids,prefix_discounted=self.prefix_discounted,
            discounted_releases=self.discounted_releases,discounted_assigned=self.discounted_assigned,world_time=self._world_time,
            update_history=self.update_history,transition_audit=self.transition_audit,last_decision=self.last_decision))
    def load_state_dict(self,z):
        assert z['algorithm']=='EXP124_global_event_actor_critic' and z['seed']==self.config.seed
        assert z['resource_q_prior']==self.resource_q_prior and z['policy_normalizer']==POLICY_NORMALIZER
        self.online.load_state_dict(z['online']);self.critic.load_state_dict(z['critic'])
        self.optimizer.load_state_dict(z['optimizer']);self.critic_optimizer.load_state_dict(z['critic_optimizer'])
        for k in ('gamma','actions','updates','version','completed','trained_samples','pending','buffer','update_due','world',
                  'publications','publication_ids','prefix_discounted','discounted_releases','discounted_assigned',
                  'update_history','transition_audit','last_decision'):setattr(self,k,deepcopy(z[k]))
        self._world_time=z['world_time'];self.context=None


# EXP125 is opt-in. The EXP124 class and its saved-model format above are kept
# byte-for-byte compatible with the historical experiment.
CREDIT_FEATURES_PER_COHORT = 12
CREDIT_STATE_DIM = 3 * CREDIT_FEATURES_PER_COHORT
CENTRAL_DIM125 = CENTRAL_DIM + CREDIT_STATE_DIM


@dataclass
class _CreditCohort:
    index: int
    count: int = 0
    active: dict = None
    integral: float = 0.
    completed_count: int = 0
    completed_delay: float = 0.
    published_delay: float = 0.
    censored: int = 0
    finalized: bool = False

    def __post_init__(self):
        if self.active is None:self.active = {}


class EventCreditLedger:
    """Causal residence accounting with a denominator revealed at window close.

    Before the cohort closes no normalized delay is published. Afterwards every
    observed event can publish the newly accumulated residence. Original-deadline
    failure penalties are added exactly once. No future completion is required.
    The callback receives an ORIGINAL-discounted contribution, not a duplicate
    macro reward: gamma**cohort_index * (-10 * delta_delay / actual_N).
    """
    def __init__(self, penalty, gamma=GAMMA, window=24., tail=8., callback=None):
        if penalty < 0 or window <= 0 or tail < 0 or not 0 < gamma <= 1:
            raise ValueError('Invalid credit ledger configuration')
        self.penalty=float(penalty);self.gamma=float(gamma)
        self.window=float(window);self.tail=float(tail);self.callback=callback
        self.time=0.;self.cohorts={};self.cost_ids=set();self.serial=0;self.arrival_ids=set()
        self.discounted_delay=0.;self.discounted_cost=0.;self.records=[]

    def _cohort(self,index):
        if index not in self.cohorts:self.cohorts[index]=_CreditCohort(index)
        return self.cohorts[index]

    def _emit(self, amount, index, kind, time, details):
        if not amount:return
        self.serial+=1
        discounted=self.gamma**index*float(amount)
        record=dict(id=self.serial,cohort=index,kind=kind,time=float(time),
                    amount=float(amount),discounted=discounted,
                    released=discounted/self.gamma**(float(time)/self.window),**details)
        self.records.append(record)
        if self.callback is not None:self.callback(record)
        if kind=='delay':self.discounted_delay+=discounted
        else:self.discounted_cost+=discounted

    def advance(self,time,*,after_events=False):
        """Observe time, without advancing or editing the physical simulator.

        At an exact deadline the failure outcome is deferred until all events at
        that timestamp have executed. A completion exactly on the deadline is
        therefore counted as on-time, independent of callback order.
        """
        time=float(time)
        if time < self.time-1e-8:raise ValueError('Credit event time reversed')
        for k,c in self.cohorts.items():
            if c.finalized:continue
            end=(k+1)*self.window;deadline=end+self.tail
            elapsed=max(0.,min(time,deadline)-min(self.time,deadline))
            c.integral+=len(c.active)*elapsed
            final=time>deadline+1e-9 or (after_events and time>=deadline-1e-9)
            if final:
                c.censored=len(c.active);c.finalized=True
            if time>=end-1e-9 and c.count:
                accrued=c.integral+(self.penalty*c.censored if c.finalized else 0.)
                increment=accrued-c.published_delay
                if increment < -1e-7:raise AssertionError('Known delay decreased')
                self._emit(-10*max(0.,increment)/c.count,k,'delay',time,
                           dict(denominator=c.count,delay_increment=max(0.,increment),
                                residence=c.integral,censored=c.censored,settled=c.finalized))
                c.published_delay=accrued
            if final:c.active.clear()
        self.time=time

    def register_arrival(self,request,time=None):
        time=float(request.arrival.time if time is None else time)
        if abs(float(request.arrival.time)-time)>1e-7:
            raise ValueError('Arrivals must be registered at their actual event')
        self.advance(time)
        k=int(math.floor(float(request.arrival.time)/self.window))
        c=self._cohort(k)
        if c.finalized or request.id in self.arrival_ids:raise ValueError('Duplicate or late arrival')
        self.arrival_ids.add(int(request.id));c.count+=1;c.active[int(request.id)]=float(request.arrival.time)

    def complete(self,request,time=None):
        time=float(request.finish if time is None else time)
        if request.finish is None or abs(float(request.finish)-time)>1e-7:
            raise ValueError('Only an actually observed completion may be credited')
        self.advance(time)
        k=int(math.floor(float(request.arrival.time)/self.window));c=self.cohorts[k]
        deadline=(k+1)*self.window+self.tail
        if c.finalized:return  # Late completion never rewrites the frozen score.
        if request.id not in c.active:raise ValueError('Completion missing an arrival')
        c.active.pop(request.id)
        if time<=deadline+1e-9:
            c.completed_count+=1;c.completed_delay+=time-float(request.arrival.time)

    def publish_cost(self,cost,index,time):
        if index in self.cost_ids:raise ValueError('Macro cost already published')
        if time < (index+1)*self.window-1e-8:raise ValueError('Cost published before window close')
        self.advance(time,after_events=True)
        self.cost_ids.add(int(index));self._emit(-float(cost),int(index),'cost',time,{})

    def features(self,time=None):
        time=self.time if time is None else float(time)
        if abs(time-self.time)>1e-7:raise ValueError('Advance the ledger before reading its features')
        current=int(math.floor(time/self.window));features=[]
        for k in range(current-2,current+1):
            c=self.cohorts.get(k);end=(k+1)*self.window;deadline=end+self.tail
            if c is None:features.extend([0.]*CREDIT_FEATURES_PER_COHORT);continue
            # log1p retains sign-free accumulated values; no clipping hides a
            # severe pending return. N_so_far is distinguished from known N.
            features.extend([1.,np.log1p(c.count),float(time>=end),
                np.log1p(c.completed_count),np.log1p(c.completed_delay),
                np.log1p(len(c.active)),np.log1p(c.integral),np.log1p(c.published_delay),
                max(0.,end-time)/self.window,max(0.,deadline-time)/self.window,
                float(c.finalized),np.log1p(c.censored)])
        return np.asarray(features,dtype=np.float32)

    def audit(self):
        unpaid=sum(c.integral-c.published_delay for c in self.cohorts.values() if not c.finalized)
        return dict(time=self.time,publications=self.serial,discounted_delay=self.discounted_delay,
                    discounted_cost=self.discounted_cost,discounted_total=self.discounted_delay+self.discounted_cost,
                    unresolved_cohorts=[k for k,c in self.cohorts.items() if not c.finalized],
                    unnormalized_unpublished_residence=float(unpaid),
                    closed_denominators={str(k):c.count for k,c in self.cohorts.items() if self.time>=(k+1)*self.window})

    def drain_records(self):
        records=self.records;self.records=[];return records

    def state_dict(self):
        return deepcopy({k:v for k,v in vars(self).items() if k!='callback'})

    def load_state_dict(self,state):
        callback=self.callback;self.__dict__.update(deepcopy(state));self.callback=callback

    @classmethod
    def from_observed_simulator(cls,sim,penalty,gamma=GAMMA):
        """Read-only reconstruction for an OLD snapshot, never future arrivals.

        This supplies an observation, not new training experience. A resumed
        EXP125 run restores its serialized ledger instead of reconstructing it.
        """
        ledger=cls(penalty,gamma);events=[];now=float(sim.now)
        for r in sim.requests:
            if float(r.arrival.time)>now:continue
            events.append((float(r.arrival.time),0,r))
            if r.finish is not None and float(r.finish)<=now:events.append((float(r.finish),1,r))
        for time,kind,r in sorted(events,key=lambda x:(x[0],x[1],x[2].id)):
            if kind==0:ledger.register_arrival(r,time)
            else:ledger.complete(r,time)
        ledger.advance(now,after_events=True);ledger.records=[]
        return ledger


def central_state125(env,sim,request,global_gs,ledger=None):
    """Identity-ordered physical state plus legally known scoring liabilities."""
    ledger=ledger or EventCreditLedger.from_observed_simulator(sim,env.failure_penalty)
    physical=central_state(env,sim,request,global_gs)
    # EXP124 used cumulative learning GS here. During frozen evaluation that
    # counter stays constant, although physical time continues to advance.
    # A critic observation must not change merely because another training
    # checkpoint is being evaluated at the very same physical state.
    physical[-1]=min(max(float(sim.now),0.),4032.)/4032.
    x=np.r_[physical,ledger.features(float(sim.now))]
    assert x.shape==(CENTRAL_DIM125,)
    if not np.isfinite(x).all():raise ValueError('Nonfinite EXP125 system observation')
    return x.astype(np.float32)


class ScaledCentralValue(nn.Module):
    """Unbounded SiLU value, internally standardized with output preservation."""
    def __init__(self):
        super().__init__()
        self.features=nn.Sequential(nn.Linear(CENTRAL_DIM125,64),nn.SiLU(),nn.Linear(64,32),nn.SiLU())
        self.head=nn.Linear(32,1)
        self.register_buffer('location',torch.tensor(0.))
        self.register_buffer('scale',torch.tensor(1.))
        self.register_buffer('count',torch.tensor(0.,dtype=torch.float64))
        self.register_buffer('sum_target',torch.tensor(0.,dtype=torch.float64))
        self.register_buffer('sum_square',torch.tensor(0.,dtype=torch.float64))

    def normalized(self,x):return self.head(self.features(x)).squeeze(-1)
    def forward(self,x):return self.location+self.scale*self.normalized(x)

    @torch.no_grad()
    def update_statistics(self,targets,optimizer=None):
        target=torch.as_tensor(targets,dtype=torch.float64)
        if not torch.isfinite(target).all():raise ValueError('Nonfinite value target')
        self.count.add_(target.numel());self.sum_target.add_(target.sum());self.sum_square.add_((target*target).sum())
        new_location=(self.sum_target/self.count).float()
        new_scale=((self.sum_square/self.count-(self.sum_target/self.count).square()).clamp_min(1.)).sqrt().float()
        ratio=self.scale/new_scale
        self.head.weight.mul_(ratio)
        self.head.bias.copy_((self.scale*self.head.bias+self.location-new_location)/new_scale)
        # Moment reset is explicit after a coordinate change; it does not reset
        # network predictions, features, actor parameters or physical state.
        if optimizer is not None:
            for p in self.head.parameters():optimizer.state.pop(p,None)
        self.location.copy_(new_location);self.scale.copy_(new_scale)


class DenseSystemSchedulingAgent(SystemSchedulingAgent):
    """EXP125 same event policy with causal residence credit and known liabilities."""
    def __init__(self,seed,resource_q_prior=True,learning_rate=.0003,gamma=GAMMA):
        super().__init__(seed,resource_q_prior,learning_rate,gamma)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(seed)+125941);self.critic=ScaledCentralValue()
        self.critic_optimizer=torch.optim.Adam(self.critic.parameters(),lr=learning_rate)
        self.ledger=None

    def attach_ledger(self,penalty):
        if self.ledger is not None:raise ValueError('Cannot replace a live credit ledger')
        self.ledger=EventCreditLedger(penalty,self.gamma,callback=self._receive_credit)

    def begin_world(self,world_id):
        super().begin_world(world_id);self.ledger=None

    def advance_credit(self,time,after_events=False):
        if self.ledger is None:raise ValueError('Attach the causal credit ledger first')
        self.ledger.advance(time,after_events=after_events)

    def _receive_credit(self,record):
        time=record['time'];discounted=record['discounted']
        if time<self._world_time-1e-8:raise ValueError('Reward release reversed event time')
        if self.pending is None:self.prefix_discounted+=discounted
        else:self.pending.reward+=discounted/self.gamma**(self.pending.time/24)
        self.discounted_releases+=discounted;self._world_time=time
        # The ledger's strictly increasing serial and once-only cohort/cost
        # accounting replace a growing set of millions of publication IDs.
        self.publication_ids={(self.world,record['id'])}
        self.publications.append(dict(world=self.world,**record))
        self.assert_credit_identity()

    def publish(self,*args,**kwargs):
        raise RuntimeError('EXP125 uses residence ledger + publish_cost; publishing macro rho would double-count delay')

    def publish_cost(self,cost,macro_index,time):
        if self.ledger is None:raise ValueError('Missing causal ledger')
        self.ledger.publish_cost(cost,macro_index,time)

    def drain_credit_records(self):
        records=self.publications;self.publications=[]
        if self.ledger is not None:self.ledger.drain_records()
        return records

    def _context(self):
        if self.context is None:raise ValueError('A true global ready context is required')
        c=self.context
        if 'sim' not in c:return super()._context()
        sim,r=c['sim'],c['request'];self.advance_credit(float(sim.now))
        return float(sim.now),central_state125(c['env'],sim,r,c['global_gs'],self.ledger),r.id,r.index,c

    @torch.enable_grad()
    def _update(self,bootstrap,at_time):
        data=self.buffer
        if not data:return None
        if len({x.versions[1] for x in data})!=1 or data[0].versions[1]!=self.version:
            raise AssertionError('Fresh actor batch contains stale policy versions')
        targets=[];g=float(bootstrap)
        for tr in reversed(data):g=tr.reward+(0. if tr.terminal else tr.discount*g);targets.append(g)
        targets=np.asarray(targets[::-1],dtype=np.float32)
        before=torch.cat([p.detach().flatten().clone() for p in self.online.parameters()])
        cbefore=torch.cat([p.detach().flatten().clone() for p in self.critic.parameters()])
        self.critic.update_statistics(targets,self.critic_optimizer)
        self.optimizer.zero_grad(set_to_none=True);self.critic_optimizer.zero_grad(set_to_none=True)
        loss_total=value_total=error_total=entropy_total=0.;max_logp_error=0.;n=len(data)
        for start in range(0,n,512):
            chunk=data[start:start+512];obs=torch.from_numpy(np.stack([x.obs for x in chunk]));mask=torch.from_numpy(np.stack([x.mask for x in chunk]))
            central=torch.from_numpy(np.stack([x.central for x in chunk]));act=torch.tensor([x.action for x in chunk])
            dist=torch.distributions.Categorical(logits=self.online(obs,mask));logp=dist.log_prob(act)
            old=torch.tensor([x.logp for x in chunk],dtype=torch.float32)
            max_logp_error=max(max_logp_error,float((logp.detach()-old).abs().max()))
            target=torch.from_numpy(targets[start:start+len(chunk)]);baseline=torch.tensor([x.value for x in chunk])
            weight=torch.tensor([self.gamma**(x.time/24) for x in chunk],dtype=torch.float32)
            aloss=-(weight*logp*(target-baseline)).sum()/POLICY_NORMALIZER
            normalized=self.critic.normalized(central)
            normalized_target=(target-self.critic.location)/self.critic.scale
            vloss=F.mse_loss(normalized,normalized_target,reduction='sum')/n
            aloss.backward();vloss.backward()
            value=self.critic.location+self.critic.scale*normalized.detach()
            loss_total+=float(aloss.detach());value_total+=float(vloss.detach())
            error_total+=float((value-target).abs().sum())/n
            entropy_total+=float(dist.entropy().detach().sum())/n
        if max_logp_error>2e-5:raise AssertionError(('Stale S on-policy batch',max_logp_error))
        grad=float(torch.nn.utils.clip_grad_norm_(self.online.parameters(),5.))
        cgrad=float(torch.nn.utils.clip_grad_norm_(self.critic.parameters(),5.))
        if not np.isfinite([loss_total,value_total,grad,cgrad]).all():raise FloatingPointError('Nonfinite S gradient')
        self.optimizer.step();self.critic_optimizer.step();self.updates+=1;self.version+=1;self.trained_samples+=n
        after=torch.cat([p.detach().flatten() for p in self.online.parameters()]);cafter=torch.cat([p.detach().flatten() for p in self.critic.parameters()])
        z=dict(world=self.world,at_time=float(at_time),updates=self.updates,version=self.version,samples=n,total_samples=self.trained_samples,
            first_global_gs=data[0].global_gs,last_global_gs=data[-1].global_gs,actor_loss=loss_total,value_loss=value_total,
            grad_norm=grad,critic_grad_norm=cgrad,parameter_delta=float(torch.linalg.vector_norm(after-before)),
            critic_parameter_delta=float(torch.linalg.vector_norm(cafter-cbefore)),entropy=entropy_total,value_MAE=error_total,
            max_behavior_logp_error=max_logp_error,bootstrap=float(bootstrap),reward_nonzero=sum(x.reward!=0 for x in data),
            different_request_successors=sum(x.next_request is not None and x.next_request!=x.request for x in data),
            target_location=float(self.critic.location),target_scale=float(self.critic.scale),
            normalized_value_loss=True,head_optimizer_moments_reset_on_rescaling=True,
            policy_normalizer=POLICY_NORMALIZER,
            approximations='finite block bootstrap, clipping, changing D/T; causal denominator delay remains before cohort close')
        self.update_history.append(z);self.buffer=[];self.update_due=False
        return z

    def for_evaluation(self):
        result=DenseSystemSchedulingAgent(self.config.seed,self.resource_q_prior,self.optimizer.param_groups[0]['lr'],self.gamma)
        result.online.load_state_dict(deepcopy(self.online.state_dict()));result.critic.load_state_dict(deepcopy(self.critic.state_dict()))
        for name in ('actions','updates','version','completed','trained_samples'):setattr(result,name,getattr(self,name))
        return result

    def state_dict(self):
        z=super().state_dict();z['algorithm']='EXP125_causal_residence_actor_critic'
        z['ledger']=None if self.ledger is None else self.ledger.state_dict()
        return z

    def load_state_dict(self,z):
        if z['algorithm']!='EXP125_causal_residence_actor_critic':raise ValueError('Wrong S model identity')
        base=deepcopy(z);base['algorithm']='EXP124_global_event_actor_critic';super().load_state_dict(base)
        self.ledger=None
        if z['ledger'] is not None:
            self.ledger=EventCreditLedger(z['ledger']['penalty'],self.gamma,callback=self._receive_credit)
            self.ledger.load_state_dict(z['ledger'])
