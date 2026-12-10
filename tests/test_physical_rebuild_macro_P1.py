"""P1 tests on 32-node, 52-link, 10-service, 28-stage REAL event engine."""
from copy import deepcopy
import json
import numpy as np
import pytest

from edge_d.world import make_world
from edge_d._engine.edge_rl.model import Arrival
from edge_joint.physical_rebuild.cancellable import CancellablePeriodSimulator
from edge_joint.physical_rebuild.macro_accounting import (
    MACRO_SECONDS, MacroCostLedger, MacroRewardAccountant)
from edge_joint.physical_rebuild.macro_reference import (
    FullPhysicalMacroRunner, FastMacroGate, arrival_tape_digest, digest)
from research.PHYSICAL_REBUILD_P0.smoke import make_legal_layout, pick


def create_runner(*, timeout=0.5, seed=20261210, initial_period=0):
    env=make_world(seed,0,'holdout')
    matrix=make_legal_layout(env)
    if initial_period:
        env.w.t=initial_period*MACRO_SECONDS
    sim=CancellablePeriodSimulator(env,matrix,pick,1,0,False,
                                   request_timeout_seconds=timeout)
    runner=FullPhysicalMacroRunner(sim,scheduler_identity='frozen-P1-test',
                                     environment_identity='test32-28',initial_period=initial_period)
    return runner


def test_p1_unchanged_7200s_holding_equals_legacy_tariff():
    r=create_runner()
    old=float(r.sim.holding_cost())
    out=r.step_macro([],tape_complete=True,action='KEEP',decision_identity='D0:T-keep')
    assert r.sim.now==7200.
    assert out['meta']['holding_for_this_period']==pytest.approx(old)
    x=out['released_rewards'][0]
    assert x['requests']==0 and x['timed_out']==0
    assert x['holding_cost']==pytest.approx(old)
    assert x['switch_cost']==0
    assert x['reward_raw']==pytest.approx(-old)
    r.sim.verify()


def test_p1_168_macro_empty_tapes_only_as_explicit_reference():
    r=create_runner()
    for p in range(168):
        result=r.step_macro([],tape_complete=True,decision_identity=f'empty-{p}')
        assert len(result['released_rewards'])==1
        assert result['released_rewards'][0]['period']==p
        assert not result['reward_pending_periods']
    assert r.sim.now==168*7200
    assert len(r.scores.released)==168
    assert r.sim.active_requests==0


def test_p1_no_tape_assertion_fails_closed():
    r=create_runner()
    with pytest.raises(RuntimeError,match='complete 7200s arrival tape'):
        r.step_macro([Arrival(1.,1,0,0)])
    assert r.sim.now==0 and r.period==0
    assert not r.scores.periods


def test_p1_full_tape_hash_and_invalid_time_rejected_before_mutation():
    r=create_runner()
    a=[Arrival(.03,1,0,0)]
    with pytest.raises(ValueError,match='SHA256'):
        r.step_macro(a,tape_complete=True,expected_tape_sha256='bad')
    with pytest.raises(ValueError,match='inside this exact'):
        r.step_macro([Arrival(7201.,1,0,0)],tape_complete=True)
    assert r.sim.now==0 and not r.scores.periods
    assert arrival_tape_digest(a)==digest([[.03,1,0,0]])


def test_p1_timeout_in_own_period_and_true_KKT_conservation():
    r=create_runner(timeout=.01)
    a=[Arrival(1.,j,0,j%10) for j in range(3)]
    out=r.step_macro(a,tape_complete=True,decision_identity='t0')
    x=out['released_rewards'][0]
    assert x['period']==0 and x['requests']==3
    assert x['timed_out']==3 and x['completed']==0
    assert x['penalized_e2e_seconds']==pytest.approx(10.01)
    assert x['reward_raw']==pytest.approx(-10.*10.01-x['holding_cost'])
    err,cap=r.sim.verify()
    assert err<1e-6 and cap<1e-8


def test_p1_cross_boundary_delayed_reward_remains_arrival_owned():
    r=create_runner(timeout=.2)
    a=[Arrival(7199.999,1,0,0)]
    first=r.step_macro(a,tape_complete=True,decision_identity='D-old-T-keep')
    assert first['released_rewards']==[]
    assert first['reward_pending_periods']==[0]
    assert r.scores.pending=={0:0}
    assert r.sim.requests[0].lifecycle_status=='ACTIVE'
    second=r.step_macro([],tape_complete=True,decision_identity='D-new-T-keep')
    assert [x['period'] for x in second['released_rewards']]==[0,1]
    a0=second['released_rewards'][0]
    assert a0['decision_identity']=='D-old-T-keep'
    assert a0['delayed_release']
    assert a0['requests']==1 and a0['timed_out']==1
    assert a0['penalized_e2e_seconds']==pytest.approx(10.2)
    assert second['released_rewards'][1]['requests']==0
    third=r.step_macro([],tape_complete=True)
    assert [x['period'] for x in third['released_rewards']]==[2]
    assert r.scores.released==[0,1,2]


def test_p1_redeploy_and_holding_are_charged_once_at_real_boundary():
    r=create_runner(timeout=.1)
    old_holding=float(r.sim.holding_cost())
    r.step_macro([],tape_complete=True)
    other=make_legal_layout(r.sim.env,first_host=1)
    assert not np.array_equal(other,r.sim.deployment)
    from edge_joint.adaptive_physics import switch_cost
    expected_switch=switch_cost(r.sim.env,r.sim.deployment,other)
    out=r.step_macro([],action='REDEPLOY',candidate=other,tape_complete=True,
                     decision_identity='T-t1-accept')
    score=out['released_rewards'][0]
    assert score['period']==1 and score['switch_cost']==pytest.approx(expected_switch)
    assert score['holding_cost']==pytest.approx(r.sim.holding_cost())
    r2=r.step_macro([],action='KEEP',tape_complete=True)
    assert r2['released_rewards'][0]['switch_cost']==0.
    assert r2['released_rewards'][0]['holding_cost']==pytest.approx(r.sim.holding_cost())
    assert r.scores.periods[0].holding_cost==pytest.approx(old_holding)


def test_p1_candidate_failure_does_not_mutate_previous_physics():
    r=create_runner()
    a=np.zeros_like(r.sim.deployment)
    with pytest.raises(ValueError,match='illegal'):
        r.step_macro([],action='REDEPLOY',candidate=a,tape_complete=True)
    assert r.sim.now==0 and not r.scores.periods
    with pytest.raises(ValueError,match='Only an executed'):
        r.step_macro([],action='KEEP',candidate=r.sim.deployment,tape_complete=True)


def test_p1_full_continuous_vs_two_real_macros_request_results():
    r=create_runner(timeout=1.5)
    direct=create_runner(timeout=1.5).sim
    arr0=[Arrival(2.+i*.2,i,0,i%10) for i in range(15)]+[Arrival(7199.95,99,0,2)]
    arr1=[Arrival(7200.1+i*.21,i+100,0,i%10) for i in range(16)]
    r.step_macro(arr0,tape_complete=True)
    direct.add_arrivals(arr0);direct.run_until(7200.)
    target=make_legal_layout(r.sim.env,first_host=1)
    r.step_macro(arr1,action='REDEPLOY',candidate=target,tape_complete=True)
    direct.redeploy(target);direct.add_arrivals(arr1);direct.run_until(14400.)
    x=[(q.arrival.time,q.lifecycle_status,q.finish,q.timed_out_at,q.index)
       for q in r.sim.requests]
    y=[(q.arrival.time,q.lifecycle_status,q.finish,q.timed_out_at,q.index)
       for q in direct.requests]
    assert x==y
    assert len(r.scores.released)==2
    assert r.sim.verify()[0]<1e-6


def test_p1_accountant_cost_split_across_real_7200s_boundary():
    c=MacroCostLedger(start_time=7199.)
    c.accrue_until(7201.,tariff_per_macro=0.72)
    assert c.fees(0)[0]==pytest.approx(.72/7200)
    assert c.fees(1)[0]==pytest.approx(.72/7200)
    c.record_switch(7201.,.5)
    assert c.fees(1)[1]==pytest.approx(.5)
    with pytest.raises(ValueError,match='already-accrued'):
        c.record_switch(7210.,.1)


def test_p1_checkpoint_resume_includes_pending_scores_and_fees():
    r=create_runner(timeout=.4)
    r.sim.add_background('persisting-cpu','cpu',0,1e5)
    r.step_macro([Arrival(7199.99,8,0,1)],tape_complete=True,decision_identity='t0')
    assert r.scores.open_periods()==[0]
    cp=r.checkpoint(external_fingerprint='schedule-identity-v1')
    clone=FullPhysicalMacroRunner.from_checkpoint(cp,make_world(20261210,0,'holdout'),pick,
             external_fingerprint='schedule-identity-v1',
             scheduler_identity='frozen-P1-test',environment_identity='test32-28')
    assert clone.sim.now==r.sim.now
    assert clone.scores.pending==r.scores.pending
    assert clone.sim.background['persisting-cpu']['status']=='ACTIVE'
    before=r.step_macro([Arrival(7200.2,9,0,2)],tape_complete=True)
    after=clone.step_macro([Arrival(7200.2,9,0,2)],tape_complete=True)
    assert before['released_rewards']==after['released_rewards']
    assert [q.lifecycle_status for q in r.sim.requests]==[q.lifecycle_status for q in clone.sim.requests]
    assert [q.finish for q in r.sim.requests]==[q.finish for q in clone.sim.requests]
    assert r.sim.verify()==pytest.approx(clone.sim.verify())


def test_p1_checkpoint_rejects_corruption_policy_and_external_mismatch():
    r=create_runner();r.step_macro([],tape_complete=True)
    cp=r.checkpoint(external_fingerprint='traffic-X')
    bad=deepcopy(cp);bad['payload']['accounting']['request_cursor']=19
    with pytest.raises(ValueError,match='checksum'):
        FullPhysicalMacroRunner.from_checkpoint(bad,make_world(20261210,0,'holdout'),pick,
            external_fingerprint='traffic-X',scheduler_identity='frozen-P1-test',
            environment_identity='test32-28')
    with pytest.raises(ValueError,match='identity'):
        FullPhysicalMacroRunner.from_checkpoint(cp,make_world(20261210,0,'holdout'),pick,
            external_fingerprint='traffic-X',scheduler_identity='changed-scheduler',
            environment_identity='test32-28')


def test_p1_fast_mode_rejected_without_independent_calibration():
    g=FastMacroGate()
    with pytest.raises(RuntimeError,match='FAST denied'):
        g.require_approval(environment_identity='e',scheduler_identity='s',
                           macro_period=0,full_reference_identity='f')


def test_p1_macro_demand_clock_explicit_advance():
    r=create_runner()
    assert r.sim.env.w.t==0
    r.step_macro([],tape_complete=True,advance_demand=True)
    assert r.sim.env.w.t==7200
    r.step_macro([],tape_complete=True,advance_demand=True)
    assert r.sim.env.w.t==14400


def test_p1_background_task_uses_original_resource_and_survives_macro():
    r=create_runner(timeout=.01)
    r.sim.add_background('maintenance','cpu',0,1e6)
    before=r.sim.background['maintenance']['handle']
    r.step_macro([Arrival(.001,0,0,0)],tape_complete=True)
    assert r.sim.background['maintenance']['status']=='ACTIVE'
    assert r.sim.background['maintenance']['handle']==before
    assert r.sim.timed_out_requests==1
    assert r.sim.verify()[0]<1e-6


def test_p1_empty_window_has_none_e2e_and_nonzero_holding_cost():
    r=create_runner()
    out=r.step_macro([],tape_complete=True)['released_rewards'][0]
    assert out['penalized_e2e_seconds'] is None
    assert out['p99_penalized_seconds'] is None
    assert out['reward_raw']==pytest.approx(-out['holding_cost'])


def test_p1_no_legacy_collection_semantics_mixed_with_new_reward():
    env=make_world(20261210,0,'holdout')
    s=CancellablePeriodSimulator(env,make_legal_layout(env),pick,1,0,True,
                                  request_timeout_seconds=.5)
    with pytest.raises(RuntimeError,match='frozen evaluation'):
        FullPhysicalMacroRunner(s,scheduler_identity='S',environment_identity='E')


def test_p1_restoring_advanced_demand_requires_correct_rng_and_phase():
    r=create_runner()
    r.step_macro([],tape_complete=True,advance_demand=True)
    cp=r.checkpoint(external_fingerprint='demand-alignment')
    with pytest.raises(ValueError,match='demand lifecycle/RNG'):
        FullPhysicalMacroRunner.from_checkpoint(cp,make_world(20261210,0,'holdout'),pick,
            external_fingerprint='demand-alignment',
            scheduler_identity='frozen-P1-test',environment_identity='test32-28')
    env=make_world(20261210,0,'holdout')
    env.w.advance()
    restored=FullPhysicalMacroRunner.from_checkpoint(cp,env,pick,
        external_fingerprint='demand-alignment',
        scheduler_identity='frozen-P1-test',environment_identity='test32-28')
    assert restored.period==1 and restored.sim.env.w.t==7200
    assert restored.step_macro([],tape_complete=True,advance_demand=True)['released_rewards'][0]['period']==1


def test_p1_cross_period_old_score_and_new_switch_fee_separate():
    r=create_runner(timeout=.4)
    r.step_macro([Arrival(7199.99,18,0,0)],tape_complete=True,
                 decision_identity='old-D-and-T')
    target=make_legal_layout(r.sim.env,first_host=1)
    new=r.step_macro([],action='REDEPLOY',candidate=target,tape_complete=True,
                     decision_identity='new-D-and-T')
    old,new_score=new['released_rewards']
    assert old['period']==0 and new_score['period']==1
    assert old['decision_identity']=='old-D-and-T'
    assert old['switch_cost']==0
    assert new_score['decision_identity']=='new-D-and-T'
    assert new_score['switch_cost']>0
    assert old['delayed_release'] and not new_score['delayed_release']
    assert r.sim.verify()[0]<1e-6


def test_p1_explicit_initial_installation_fee_is_one_time():
    env=make_world(20261210,0,'holdout')
    sim=CancellablePeriodSimulator(env,make_legal_layout(env),pick,1,0,False,
                                   request_timeout_seconds=.4)
    r=FullPhysicalMacroRunner(sim,scheduler_identity='S',environment_identity='E',
                                initial_install_cost=.07)
    a=r.step_macro([],tape_complete=True)['released_rewards'][0]
    b=r.step_macro([],tape_complete=True)['released_rewards'][0]
    assert a['switch_cost']==pytest.approx(.07)
    assert b['switch_cost']==0
    assert a['reward_raw']==pytest.approx(-a['holding_cost']-.07)


def test_p1_request_arriving_at_macro_boundary_belongs_to_new_period():
    r=create_runner(timeout=.01)
    result0=r.step_macro([],tape_complete=True)
    assert result0['released_rewards'][0]['requests']==0
    result1=r.step_macro([Arrival(7200.,1,0,0)],tape_complete=True)
    assert result1['released_rewards'][0]['requests']==1
    assert result1['released_rewards'][0]['period']==1
    assert r.sim.requests[0].arrival.time==7200


def test_p1_replay_same_external_tape_has_stable_digest():
    a=[Arrival(.1,1,3,7),Arrival(.09,2,0,8)]
    b=list(reversed(a))
    assert arrival_tape_digest(sorted(a,key=lambda q:(q.time,q.user,q.access,q.service))) == \
           arrival_tape_digest(sorted(b,key=lambda q:(q.time,q.user,q.access,q.service)))
    r=create_runner()
    result=r.step_macro(a,tape_complete=True,
         expected_tape_sha256=arrival_tape_digest(sorted(a,key=lambda q:(q.time,q.user,q.access,q.service))))
    assert result['meta']['arrivals_declared']==2


def test_p1_mid_period_runtime_error_requires_restoring_previous_checkpoint():
    env=make_world(20261210,0,'holdout')
    def broken_scheduler(observation,mask):
        raise RuntimeError('synthetic physical scheduler fault')
    s=CancellablePeriodSimulator(env,make_legal_layout(env),broken_scheduler,
                                   1,0,False,request_timeout_seconds=2.0)
    r=FullPhysicalMacroRunner(s,scheduler_identity='broken-fixture',
                                environment_identity='test32-28')
    with pytest.raises(RuntimeError,match='synthetic physical scheduler'):
        r.step_macro([Arrival(0.,1,0,0)],tape_complete=True)
    with pytest.raises(RuntimeError,match='failed mid-period'):
        r.step_macro([],tape_complete=True)
    with pytest.raises(RuntimeError,match='Cannot checkpoint'):
        r.checkpoint(external_fingerprint='broken')
