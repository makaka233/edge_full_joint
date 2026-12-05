"""Zero-physical-GS checks for EXP124 global scheduling credit and policy."""
from copy import deepcopy
from types import SimpleNamespace as NS
import numpy as np
import pytest
import torch

from edge_joint.system_scheduler import (CENTRAL_DIM, GAMMA, POLICY_NORMALIZER,
    SystemSchedulingAgent, MaskedActor, central_state, cohort_accounting,
    compensated_release, event_discount)


def observation():
    obs=np.zeros((32,24),np.float32);obs[:,0]=1.;obs[:,7]=1.;obs[:,8]=1.
    obs[:,2]=np.arange(32)/32.;mask=np.ones(32,bool)
    return obs,mask


def event(agent,time,rng,rid=None,gs=1,D=0,T=0,train=True):
    agent.set_test_context(time=time,central=np.full(CENTRAL_DIM,time/4032,np.float32),
        request=int(time) if rid is None else rid,stage=0,global_gs=gs,D_version=D,T_version=T,train=train)
    return agent.act(*observation(),rng)


def test_complete_168_discount_conservation_including_real_tail():
    agent=SystemSchedulingAgent(10);agent.begin_world('full');rng=np.random.default_rng(23)
    costs=rng.uniform(0,1,168);delay=rng.uniform(1,50,168)
    original=-costs-delay
    for t in range(168):
        event(agent,24*t+1,rng,gs=t+1)
        event(agent,24*t+12,rng,rid=1000+t,gs=t+1)
        rho=-costs[t]-(delay[t-1]/GAMMA if t else 0.)-(delay[t] if t==167 else 0.)
        agent.publish(rho,t,24*(t+1)+(8 if t==167 else 0))
    expected=sum(GAMMA**t*r for t,r in enumerate(original))
    assert agent.discounted_releases==pytest.approx(expected,rel=1e-12)
    identity=agent.assert_credit_identity()
    assert identity['discounted_event_rewards']==pytest.approx(expected,rel=1e-12)
    # A unit test may inspect closure without training on the synthetic world.
    agent._close(4040,None,None,None,None,None,None,True)
    assert agent.buffer[-1].terminal
    assert sum(x.reward!=0 for x in agent.buffer)==168
    assert len(agent.publications)==168
    assert agent.assert_credit_identity()['error']==pytest.approx(0.,abs=1e-9)


def test_nonterminal_prefix_residual_is_unpublished_current_cohort():
    agent=SystemSchedulingAgent(11);agent.begin_world('prefix');rng=np.random.default_rng(2)
    cost=np.array([.3,.4,.2]);delay=np.array([3.,5.,7.])
    for t in range(3):
        event(agent,24*t+2,rng,gs=t+1)
        agent.publish(-cost[t]-(delay[t-1]/GAMMA if t else 0),t,24*(t+1))
    raw=sum(GAMMA**t*(-cost[t]-delay[t]) for t in range(3))
    assert agent.discounted_releases-raw==pytest.approx(GAMMA**2*delay[2])
    assert not agent.pending.terminal
    assert len(agent.publications)==3
    with pytest.raises(ValueError,match='duplicated'):agent.publish(1,2,72)
    with pytest.raises(ValueError,match='before'):compensated_release(1,2,71)


def req(i,arrival,finish):return NS(id=i,arrival=NS(time=arrival),finish=finish)


def test_cohort_residence_failure_and_late_completion_accounting():
    from scripts.exp088_run import request_metrics
    requests=[req(1,0,5),req(2,23,40),req(3,20,None)]
    z=cohort_accounting(requests,0,24,32,40,10)
    assert z['residence_integral']==5+9+12
    assert z['penalty_sum']==20
    assert z['total_penalized_delay']==46
    assert z['delay_cost']==pytest.approx(10*46/3)
    assert z['delay_cost']==pytest.approx(10*request_metrics(requests,32,10)['e2e_penalized'])
    requests[-1].finish=39
    assert cohort_accounting(requests,0,24,32,40,10)['total_penalized_delay']==46
    with pytest.raises(ValueError,match='not yet known'):cohort_accounting(requests,0,24,32,31,10)
    with pytest.raises(ValueError,match='Future'):cohort_accounting(requests,0,24,32,38,10)
    with pytest.raises(ValueError,match='twice'):cohort_accounting([requests[0]]*2,0,24,32,40,10)
    assert cohort_accounting([req(4,0,0)],0,24,32,40,10)['total_penalized_delay']==0


def test_system_objective_can_disagree_with_own_request_objective():
    # Algebraic two-request fixture, not a physical claim about an optimal node.
    quick_own=[req(1,0,1),req(2,0,10)]
    slower_own=[req(1,0,2),req(2,0,2)]
    a=cohort_accounting(quick_own,0,24,32,32,10)
    b=cohort_accounting(slower_own,0,24,32,32,10)
    assert quick_own[0].finish<slower_own[0].finish
    assert a['delay_cost']>b['delay_cost']


def test_next_global_event_and_deferred_real_update_under_no_grad():
    agent=SystemSchedulingAgent(12);agent.begin_world('actual');rng=np.random.default_rng(31)
    event(agent,1,rng,rid=1)
    event(agent,2,rng,rid=99)
    agent.publish(-5,0,24)
    agent.request_update()
    assert agent.updates==0
    assert agent.pending.request==99
    # Integration invokes scheduling from a legacy no_grad physical wrapper.
    with torch.no_grad():event(agent,25,rng,rid=2,gs=2,D=1,T=1)
    assert agent.updates==agent.version==1
    z=agent.drain_updates()[0]
    assert z['samples']==2 and z['different_request_successors']==2
    assert z['parameter_delta']>0 and z['critic_parameter_delta']>0
    assert z['policy_normalizer']==POLICY_NORMALIZER
    audit=agent.drain_transitions()
    assert audit[0]['next_request']==99
    assert audit[-1]['next_time']==25 and not audit[-1]['terminal']
    assert audit[-1]['bootstrap_versions']==(1,0,1)
    assert audit[-1]['next_versions']==(1,1,1)
    assert agent.pending.versions==(1,1,1)
    assert agent.completed==2 and agent.actions==3
    assert agent.assert_credit_identity()['error']==pytest.approx(0,abs=1e-10)


def test_same_time_events_and_terminal_only_at_true_finish():
    agent=SystemSchedulingAgent(13);agent.begin_world('ties');rng=np.random.default_rng(12)
    event(agent,1,rng,rid=1);event(agent,1,rng,rid=2)
    assert agent.buffer[0].discount==1.
    agent.publish(-3,0,24)
    agent.finish_world(32)
    assert agent.pending is None and not agent.buffer
    assert agent.drain_transitions()[-1]['terminal']
    assert agent.updates==1
    assert event_discount(0)==1
    with pytest.raises(ValueError):event_discount(-1)


def test_restore_includes_pending_credit_optimizers_and_external_rng():
    a=SystemSchedulingAgent(14);a.begin_world('restore');rng=np.random.default_rng(17)
    event(a,1,rng,rid=1);a.publish(-2,0,24);a.request_update()
    saved=a.state_dict();rng_saved=deepcopy(rng.bit_generator.state)
    b=SystemSchedulingAgent(14);b.load_state_dict(saved)
    rng2=np.random.default_rng();rng2.bit_generator.state=rng_saved
    assert event(a,25,rng,rid=2,gs=2)==event(b,25,rng2,rid=2,gs=2)
    assert a.last_decision==b.last_decision
    for x,y in zip(a.online.parameters(),b.online.parameters()):assert torch.equal(x,y)
    for x,y in zip(a.critic.parameters(),b.critic.parameters()):assert torch.equal(x,y)
    assert a.assert_credit_identity()==b.assert_credit_identity()
    assert a.optimizer.state_dict()['state'].keys()==b.optimizer.state_dict()['state'].keys()


def test_masks_and_optimizer_ownership():
    agent=SystemSchedulingAgent(15);obs,mask=observation();mask[:30]=False;obs[:,7]=mask
    logits=agent.online(torch.from_numpy(obs),torch.from_numpy(mask))
    p=logits.softmax(-1)
    assert torch.all(p[:30]==0) and float(p.sum().detach())==pytest.approx(1.)
    assert not ({id(p) for g in agent.optimizer.param_groups for p in g['params']} &
        {id(p) for g in agent.critic_optimizer.param_groups for p in g['params']})
    with pytest.raises(ValueError):agent.online(torch.from_numpy(obs),torch.zeros(32,dtype=torch.bool))


def fake_state():
    class Resource:
        def __init__(self):self.capacity=10.;self.jobs={};self.last=0.
        def outstanding(self):return 0.
    env=NS(w=NS(nodes=np.ones((32,3))*10,regions=np.arange(32)%4,
        node_demand=lambda:np.ones((32,10)),user_plan=NS(summary=lambda p:np.zeros(20)),plan_period=0),
        c=NS(services=[[0,1,2]]),spec=np.ones((28,2)),capacity=np.ones((32,2))*100)
    sim=NS(cpu=[Resource() for _ in range(32)],wired=[Resource() for _ in range(104)],
        wireless=[Resource() for _ in range(32)],now=1.,deployment=np.zeros((28,32),int),
        inflight_cpu=np.zeros(32),active_requests=1,requests=[])
    request=NS(id=1,arrival=NS(service=0,time=0),index=0,source=0,finish=None)
    sim.requests=[request]
    return env,sim,request


def test_central_state_has_no_pregenerated_request_or_future_finish_leakage():
    env,sim,r=fake_state();before=central_state(env,sim,r,1)
    assert before.shape==(CENTRAL_DIM,) and np.isfinite(before).all()
    sim.requests.extend([NS(id=2,arrival=NS(time=23),finish=None),NS(id=3,arrival=NS(time=22),finish=23)])
    assert np.array_equal(before,central_state(env,sim,r,1))
    # No completion result, including a future cached result, is read by S state.
    r.finish=100
    assert np.array_equal(before,central_state(env,sim,r,1))
    sim.deployment[0,0]=1
    assert not np.array_equal(before,central_state(env,sim,r,1))


def test_prefix_without_s_action_is_not_fabricated_experience():
    a=SystemSchedulingAgent(16);a.begin_world('empty');a.publish(-1,0,24)
    assert a.assert_credit_identity()['prefix_no_action']==-1.
    assert not a.buffer and a.pending is None and a.actions==0
    event(a,25,np.random.default_rng(2),gs=2)
    assert a.pending.reward==0.


def test_evaluation_clone_does_not_discard_source_experience_and_logs_actions():
    a=SystemSchedulingAgent(17);a.begin_world('train');rng=np.random.default_rng(1)
    event(a,1,rng,rid=5);a.publish(-5,0,24)
    b=a.for_evaluation();b.begin_world('eval');logs=[];b.decision_logger=logs.append
    event(b,1,rng,train=False)
    assert len(logs)==1 and not logs[0]['train']
    assert b.pending is None and not b.publications
    assert a.pending.request==5 and a.pending.reward!=0 and len(a.publications)==1
    for p,q in zip(a.online.parameters(),b.online.parameters()):assert torch.equal(p,q)


def test_frozen_exp114_environment_readout_without_physical_events():
    import json
    from pathlib import Path
    from scripts import exp114_run as frozen
    from edge_joint.adaptive_physics import PeriodSimulator
    from edge_joint.joint_action_design import decode_scores
    from edge_d._engine.edge_rl.physics import Request
    from edge_d._engine.edge_rl.model import Arrival
    path=Path('runs/results/EXP114/protocol.json')
    if not path.exists():pytest.skip('Frozen local EXP114 identity absent')
    case=json.loads(path.read_text(encoding='utf8'))['cases'][0]
    if not (frozen.ROOT/f"plans/{case['plan']}.json").exists():pytest.skip('Read-only frozen user plan absent')
    env=frozen.world(case,'multi')
    assert env.c.cpu_allocator=='finish_pf' and env.N==32 and env.K==28 and len(env.c.links)==52
    matrix=decode_scores(-np.ones((28,32)),env.spec,env.capacity).matrix
    sim=PeriodSimulator(env,matrix,lambda obs,mask:int(np.flatnonzero(mask)[0]),0,0,False,observe_placement=True)
    r=Request(1,Arrival(sim.now,0,0,0))
    state=central_state(env,sim,r,1)
    assert state.shape==(CENTRAL_DIM,) and np.isfinite(state).all()
    obs,mask=sim.observation(r)
    actor=SystemSchedulingAgent(18);actor.set_context(env,sim,r,1,0,0,False)
    assert mask[actor.act(obs,mask,np.random.default_rng(2))]
    assert sim.events==0 and sim.now==env.w.t and not sim.heap
