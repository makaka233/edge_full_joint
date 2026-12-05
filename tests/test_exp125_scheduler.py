"""EXP125 zero-physical-GS credit, observation, update and recovery checks."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace as NS
import json
import numpy as np
import pytest
import torch

from edge_joint.system_scheduler import (
    CENTRAL_DIM125, GAMMA, DenseSystemSchedulingAgent, EventCreditLedger,
    ScaledCentralValue, central_state, central_state125, cohort_accounting)


def request(i,arrival,finish=None):
    return NS(id=i,arrival=NS(time=float(arrival),service=0),finish=finish,index=0,source=0)


def test_exact_deadline_completion_and_denominator_no_lookahead():
    ledger=EventCreditLedger(10.)
    a=request(1,1.);b=request(2,23.)
    ledger.register_arrival(a);ledger.advance(22.)
    assert not ledger.records  # N is not yet known.
    ledger.register_arrival(b);ledger.advance(24.,after_events=True)
    assert ledger.cohorts[0].count==2
    assert ledger.discounted_delay==pytest.approx(-10*(23+1)/2)
    ledger.advance(26.)
    assert len(ledger.records)==2
    ledger.advance(32.)  # Do not censor ahead of same-time completion callbacks.
    a.finish=32.;ledger.complete(a);ledger.advance(32.,after_events=True)
    assert ledger.cohorts[0].censored==1
    assert ledger.cohorts[0].completed_count==1
    assert ledger.discounted_delay==pytest.approx(-10*(31+9+10)/2)
    old=ledger.discounted_delay;b.finish=39.;ledger.complete(b)
    assert ledger.discounted_delay==old
    with pytest.raises(ValueError,match='Duplicate'):ledger.register_arrival(request(1,40))


def test_complete_168_cohort_credit_matches_original_reward_and_delayed_rho():
    rng=np.random.default_rng(125);ledger=EventCreditLedger(10.)
    requests=[];events=[];costs=rng.uniform(0,1,168)
    for k in range(168):
        for j in range(6):
            arrival=24*k+float(rng.uniform(.01,23.99))
            finish=arrival+float(rng.uniform(.01,45)) if j<5 else None
            r=request(len(requests),arrival,finish);requests.append(r)
            events.append((arrival,0,r))
            if finish is not None and finish<=4040:events.append((finish,1,r))
        events.append((24*(k+1),2,k))
    for time,kind,payload in sorted(events,key=lambda x:(x[0],x[1])):
        if kind==0:ledger.register_arrival(payload,time)
        elif kind==1:ledger.complete(payload,time)
        else:ledger.publish_cost(costs[payload],payload,time)
    ledger.advance(4040,after_events=True)
    delay=[]
    for k in range(168):
        cohort=[r for r in requests if 24*k<=r.arrival.time<24*(k+1)]
        # Unknown post-terminal completions must stay unknown at observed_at.
        known=[deepcopy(r) for r in cohort]
        for r in known:
            if r.finish is not None and r.finish>4040:r.finish=None
        delay.append(cohort_accounting(known,24*k,24*(k+1),24*(k+1)+8,4040,10)['delay_cost'])
    original=sum(GAMMA**k*(-costs[k]-delay[k]) for k in range(168))
    rho=[-costs[k]-(delay[k-1]/GAMMA if k else 0)-(delay[k] if k==167 else 0) for k in range(168)]
    delayed=sum(GAMMA**k*r for k,r in enumerate(rho))
    assert ledger.audit()['unresolved_cohorts']==[]
    assert ledger.audit()['discounted_total']==pytest.approx(original,rel=1e-12)
    assert delayed==pytest.approx(original,rel=1e-12)
    assert sum(r['kind']=='delay' for r in ledger.records)>168


def test_prefix_ledger_exposes_unsettled_debt_without_unknown_finish():
    ledger=EventCreditLedger(10.);a=request(1,23.)
    ledger.register_arrival(a);ledger.publish_cost(.1,0,24)
    assert ledger.audit()['discounted_total']==pytest.approx(-10.1)
    assert ledger.audit()['unresolved_cohorts']==[0]
    ledger.advance(28.)
    assert ledger.audit()['discounted_total']==pytest.approx(-50.1)
    a.finish=29.;ledger.complete(a)
    ledger.advance(32,after_events=True)
    assert ledger.audit()['discounted_total']==pytest.approx(-60.1)
    assert ledger.cohorts[0].censored==0
    with pytest.raises(ValueError,match='already'):ledger.publish_cost(.1,0,32)


def test_peer_cost_can_reverse_own_request_benefit():
    # Algebraic accounting counterexample; no claim of simulated optimality.
    def total(finishes):
        l=EventCreditLedger(10.)
        requests=[request(i,0) for i in range(2)]
        for r in requests:l.register_arrival(r)
        for i in np.argsort(finishes):requests[i].finish=finishes[i];l.complete(requests[i])
        l.advance(32,after_events=True)
        return l.discounted_delay
    assert total([1.,10.])<total([2.,2.])


def event(agent,time,rng,rid=1):
    agent.advance_credit(time)
    agent.set_test_context(time=time,central=np.full(CENTRAL_DIM125,time/4032,np.float32),
                           request=rid,stage=0,global_gs=int(time//24)+1,train=True)
    obs=np.zeros((32,24),np.float32);obs[:,0]=1.;obs[:,7]=1.;obs[:,8]=1.
    obs[:,2]=np.arange(32)/32
    return agent.act(obs,np.ones(32,bool),rng)


def test_real_fresh_update_restore_and_non_same_request_successor():
    a=DenseSystemSchedulingAgent(125);a.begin_world('test');a.attach_ledger(10.)
    rng=np.random.default_rng(125);r=request(1,0);a.ledger.register_arrival(r)
    event(a,1,rng,1);event(a,2,rng,2);a.publish_cost(.1,0,24)
    event(a,25,rng,3);a.request_update()
    saved=a.state_dict();rngstate=deepcopy(rng.bit_generator.state)
    b=DenseSystemSchedulingAgent(125);b.load_state_dict(saved)
    rng2=np.random.default_rng();rng2.bit_generator.state=rngstate
    with torch.no_grad():
        assert event(a,26,rng,4)==event(b,26,rng2,4)
    assert a.updates==b.updates==1
    for x,y in zip(a.online.parameters(),b.online.parameters()):assert torch.equal(x,y)
    for x,y in zip(a.critic.parameters(),b.critic.parameters()):assert torch.equal(x,y)
    assert a.ledger.audit()==b.ledger.audit()
    assert a.last_decision==b.last_decision
    record=a.drain_updates()[0]
    assert record['parameter_delta']>0 and record['critic_parameter_delta']>0
    assert record['different_request_successors']==3
    assert record['reward_nonzero']>=2
    assert a.assert_credit_identity()['error']==pytest.approx(0,abs=1e-9)
    assert a.pending.versions[1]==1
    with pytest.raises(RuntimeError,match='double-count'):a.publish(-10,1,48)


def test_value_scale_change_preserves_raw_output_and_has_no_tanh_bound():
    torch.manual_seed(25);v=ScaledCentralValue();x=torch.randn(4,CENTRAL_DIM125)
    before=v(x).detach().clone();v.update_statistics([-1000.,-100.,-50.,-5.])
    assert torch.allclose(v(x),before,atol=4e-5)
    with torch.no_grad():v.head.bias.fill_(100.)
    assert float(v(x).detach().min())>1000


def test_historical_known_credit_alias_is_fixed_without_future_information():
    import cloudpickle
    filename=Path('runs/results/EXP124/diagnostic_snapshots/eval.test.C.20320111.gs336.p9.pt')
    if not filename.exists():pytest.skip('Protected local EXP124 snapshot unavailable')
    saved=torch.load(filename,map_location='cpu',weights_only=False)
    physical=cloudpickle.loads(saved['physical'])['state'];env,sim=physical['e'],physical['sim']
    current=next(r for r in sim.requests if r.finish is None and r.index<len(env.c.services[r.arrival.service]))
    old_before=central_state(env,sim,current,9);before=central_state125(env,sim,current,9)
    assert np.array_equal(before,central_state125(env,sim,current,337))
    completed=next(r for r in sim.requests if 168<=r.arrival.time<192 and r.finish is not None and r.finish+.01<sim.now)
    finish=completed.finish;completed.finish+=.01
    old_after=central_state(env,sim,current,9);after=central_state125(env,sim,current,9)
    assert np.array_equal(old_before,old_after)
    assert not np.array_equal(before,after)
    completed.finish=finish
    baseline=central_state125(env,sim,current,9)
    # Invalid future cache must not influence the current observation.
    future=request(999999,sim.now+1,sim.now+2);sim.requests.append(future)
    assert np.array_equal(baseline,central_state125(env,sim,current,9))
    sim.requests.pop();current.finish=sim.now+5
    assert np.array_equal(baseline,central_state125(env,sim,current,9))
    result=dict(physical_GS=0,snapshot=str(filename),time=sim.now,
                input_dimension=CENTRAL_DIM125,old_alias=True,new_alias=False,
                changed_features=np.flatnonzero(before!=after).tolist(),
                maximum_state_change=float(np.max(np.abs(before-after))),
                future_data_ignored=True,historical_file_modified=False,
                limit='Synthetic alteration of already completed history in memory; not a physical causal fork.')
    out=Path('runs/results/EXP125/zero_gs/S_state_alias.json');out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
