"""P3: optimized exact 28-stage observations + exogenous risk sampling audits."""
import hashlib
import json
import numpy as np
import pytest

from edge_d.world import make_world
from edge_d._engine.edge_rl.model import Arrival
from edge_joint.physical_rebuild.cancellable import CancellablePeriodSimulator
from edge_joint.physical_rebuild.p3_exact_fast import FastExactPeriodSimulator
from edge_joint.physical_rebuild.p2_sampling import BlockOutcome
from edge_joint.physical_rebuild.p3_risk_sampling import (
    plan_from_arrivals,estimate_with_plan,canonical_tape)
from research.PHYSICAL_REBUILD_P0.smoke import make_legal_layout


def _tape(seed=2240, limit=50., rate=4.5):
    rng=np.random.default_rng(seed)
    time=0.
    records=[]
    while True:
        time+=rng.exponential(1./rate)
        if time>=limit:break
        records.append(Arrival(time, len(records), int(rng.integers(32)),
                               int(rng.integers(10))))
    return records


def _run(sclass, *,seed=20261210, t=50., scheduler='cost', background=False,
         do_redeploy=False, timeout=1.5):
    world=make_world(seed,0,'holdout')
    obs=[]
    def policy(x,mask):
        obs.append(x.copy())
        if scheduler=='first':return int(np.flatnonzero(mask)[0])
        legal=np.flatnonzero(mask)
        return int(legal[np.argmin(x[legal,2]+x[legal,5])])
    sim=sclass(world,make_legal_layout(world),policy,1,0,False,
               request_timeout_seconds=timeout)
    if background:sim.add_background('BG-cpu','cpu',0,work=100.0)
    arrivals=_tape(seed+45,t,rate=7.5)
    sim.add_arrivals(arrivals)
    if do_redeploy:
        sim.run_until(t/2)
        sim.redeploy(make_legal_layout(world,first_host=1))
    sim.run_until(t+timeout)
    assert sim.verify()[0] < 1e-6
    return sim,obs


@pytest.mark.parametrize('seed,background,redeploy',[
    (20261210,False,False),
    (20261211,True,False),
    (20261212,False,True),
    (20261213,True,True),
])
def test_p3_physical_results_and_observation_bitwise_equivalent(seed,background,redeploy):
    old,prior=_run(CancellablePeriodSimulator,seed=seed,background=background,do_redeploy=redeploy)
    new,revised=_run(FastExactPeriodSimulator,seed=seed,background=background,do_redeploy=redeploy)
    assert len(prior)==len(revised)
    assert len(prior)>0
    for a,b in zip(prior,revised):
        assert np.array_equal(a,b)
    assert old.events==new.events
    assert old.stale_events==new.stale_events
    assert old.timed_out_requests==new.timed_out_requests
    assert old.physical_completions==new.physical_completions
    assert len(old.requests)==len(new.requests)
    for x,y in zip(old.requests,new.requests):
        assert x.lifecycle_status==y.lifecycle_status
        assert x.destination==y.destination
        assert x.index==y.index
        assert x.finish==y.finish
        assert x.timed_out_at==y.timed_out_at
        assert x.discarded_work==y.discarded_work


def test_p3_fast_layer_does_not_mutate_original_resource_class():
    old,_=_run(CancellablePeriodSimulator,t=9.,scheduler='first')
    new,_=_run(FastExactPeriodSimulator,t=9.,scheduler='first')
    assert type(old.cpu[0]).__name__=='Resource'
    assert type(new.cpu[0]).__name__=='EmptyFastResource'


def test_p3_unvalidated_observation_mode_uses_original():
    env=make_world(20261210,0,'holdout')
    env.c.s_competition_context=False
    sim=FastExactPeriodSimulator(env,make_legal_layout(env),lambda x,mask:int(np.flatnonzero(mask)[0]),
                                 1,0,False,request_timeout_seconds=1.5)
    assert not sim._obs_supported
    sim.add_arrivals([Arrival(.1,0,0,0)])
    sim.run_until(1.6)
    sim.verify()


def test_p3_risk_plan_uses_only_exogenous_data():
    tape=[Arrival(24*i+.1,k,0,k%10) for k,i in enumerate(range(300))]
    tape.extend(Arrival(24*123+.1+(i+1)/100.,300+i,0,i%10) for i in range(200))
    p=plan_from_arrivals(tape,seed=13,budget=16,complete_tape=True)
    assert 123 in p.certainty
    assert len(p.selected)==16
    assert p.selected==tuple(sorted(p.selected))
    assert sum(p.weights)==pytest.approx(300.)
    assert canonical_tape(list(reversed(tape)))==p.tape_sha256


def test_p3_risk_sampling_preserves_ht_totals_for_constant_blocks():
    arrivals=[Arrival(i*24+.2,i,1,3) for i in range(300)]
    p=plan_from_arrivals(arrivals,seed=20,budget=16,complete_tape=True)
    outcomes=tuple(BlockOutcome(i,(.4,),0) for i in range(300))
    result=estimate_with_plan(outcomes,p,arrivals=arrivals)
    assert result['requests_estimate']==pytest.approx(300.)
    assert result['penalized_mean_seconds']==pytest.approx(.4)
    assert result['timeout_fraction']==0
    assert not result['reliable']
    assert not result['training_authorized']


def test_p3_risk_sampling_catches_concentrated_rare_burst():
    arrivals=[]
    k=0
    for i in range(300):
        arrivals.append(Arrival(i*24+.1,k,0,0));k+=1
        if i in (103,254):
            for j in range(60):
                arrivals.append(Arrival(i*24+.2+j*.2,k,0,3));k+=1
    p=plan_from_arrivals(arrivals,seed=112,budget=16,complete_tape=True)
    assert {103,254}.issubset(set(p.certainty))
    blocks=tuple(BlockOutcome(i,(11.5,)*61,61) if i in (103,254)
                 else BlockOutcome(i,(.4,),0) for i in range(300))
    r=estimate_with_plan(blocks,p)
    assert r['timeout_fraction']>0
    assert r['p99_penalized_seconds']==pytest.approx(11.5)
    assert not r['training_authorized']


def test_p3_risk_sampling_input_guards():
    arrivals=[Arrival(12.,1,0,0)]
    with pytest.raises(RuntimeError,match='Complete exogenous'):
        plan_from_arrivals(arrivals)
    with pytest.raises(ValueError,match='sampling budget'):
        plan_from_arrivals(arrivals,complete_tape=True,budget=4)
    with pytest.raises(ValueError,match='only current-period'):
        plan_from_arrivals([Arrival(7200.5,1,0,0)],complete_tape=True)
    plan=plan_from_arrivals(arrivals,complete_tape=True)
    with pytest.raises(ValueError,match='digest mismatch'):
        estimate_with_plan(tuple(BlockOutcome(i,(.3,),0) for i in range(300)),
                           plan,arrivals=[Arrival(13.,1,0,0)])


def test_p3_risk_sample_does_not_recover_physical_successor():
    tape=[Arrival(i*24+.1,i,0,0) for i in range(300)]
    plan=plan_from_arrivals(tape,complete_tape=True)
    sample=estimate_with_plan(tuple(BlockOutcome(i,(.1,),0) for i in range(300)),plan)
    assert sample['training_authorized'] is False
    assert 'successor_state' not in sample


def test_p3_fast_runner_p1_reward_matches_standard_cross_boundary():
    from edge_joint.physical_rebuild.macro_reference import FullPhysicalMacroRunner
    tape=[Arrival(2.0,1,0,0),Arrival(23.9,2,2,1),
          Arrival(7199.95,3,0,3)]
    records=[]
    for cls in (CancellablePeriodSimulator,FastExactPeriodSimulator):
        env=make_world(20261210,0,'holdout')
        sim=cls(env,make_legal_layout(env),lambda obs,mask:int(np.flatnonzero(mask)[0]),
                1,0,False,request_timeout_seconds=1.5)
        r=FullPhysicalMacroRunner(sim,scheduler_identity='P3-static-pick',
                                  environment_identity='P3-boundary')
        first=r.step_macro(tape,decision_identity='KEEP',tape_complete=True)
        second=r.step_macro([],decision_identity='KEEP',tape_complete=True)
        score=next(x for x in first['released_rewards']+second['released_rewards'] if x['period']==0)
        records.append((score,r.sim.verify(),r.sim.events))
    assert records[0]==records[1]


def test_p3_fast_physical_checkpoint_restores_to_original_engine_without_changing_results():
    from edge_joint.physical_rebuild.checkpoint import snapshot,restore
    env=make_world(20261210,0,'holdout')
    sim=FastExactPeriodSimulator(env,make_legal_layout(env),lambda obs,mask:int(np.flatnonzero(mask)[0]),
                                 1,0,False,request_timeout_seconds=1.5)
    sim.add_arrivals([Arrival(.3,1,0,0),Arrival(2.7,2,1,1),Arrival(4.2,3,2,2)])
    sim.run_until(2.8)
    snap=snapshot(sim,external_fingerprint='P3-exact-restore')
    clone_env=make_world(20261210,0,'holdout')
    recovered=restore(snap,clone_env,lambda obs,mask:int(np.flatnonzero(mask)[0]),
                      external_fingerprint='P3-exact-restore')
    assert isinstance(recovered,CancellablePeriodSimulator)
    sim.run_until(6.0);recovered.run_until(6.0)
    assert [q.lifecycle_status for q in sim.requests]==[q.lifecycle_status for q in recovered.requests]
    assert [q.finish for q in sim.requests]==[q.finish for q in recovered.requests]
    assert sim.verify()==pytest.approx(recovered.verify(),abs=1e-8)


def test_p3_runtime_factory_retains_full_7200_clock_and_refuses_proxy_reward():
    from edge_joint.physical_rebuild.p3_runtime import make_exact_reference,deny_statistical_training
    env=make_world(20261210,0,'holdout')
    runner=make_exact_reference(env,make_legal_layout(env),
        lambda obs,mask:int(np.flatnonzero(mask)[0]),
        request_timeout_seconds=1.5,scheduler_identity='frozen-P3',environment_identity='world-P3')
    assert runner.macro_seconds==7200
    assert isinstance(runner.sim,FastExactPeriodSimulator)
    with pytest.raises(RuntimeError,match='cannot emit'):
        deny_statistical_training()
