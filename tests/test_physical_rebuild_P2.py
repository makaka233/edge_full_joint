"""P2 stat sampling + exact replay cache + bounded-TTL regeneration certificates."""
from __future__ import annotations
from types import SimpleNamespace
import json
import numpy as np
import pytest

from edge_d.world import make_world
from edge_d._engine.edge_rl.model import Arrival
from edge_joint.physical_rebuild.cancellable import CancellablePeriodSimulator
from edge_joint.physical_rebuild.macro_reference import FullPhysicalMacroRunner
from edge_joint.physical_rebuild.p2_sampling import (
    BlockOutcome,sample_blocks,estimate,truth_metrics,truth_from_requests,
    audit_holdout,weighted_quantile)
from edge_joint.physical_rebuild.p2_idle import certify_idle_boundary
from edge_joint.physical_rebuild.p2_exact_cache import ExactMacroCache
from edge_joint.physical_rebuild.p2_runtime import P2MacroExecutor
from edge_joint.physical_rebuild.p2_regeneration import choose_regeneration,rebuild_live_queue,live_work_signature
from research.PHYSICAL_REBUILD_P0.smoke import pick,make_legal_layout


def blocks(*,rate=2,constant=.32,at_risk=False):
    result=[]
    for i in range(300):
        vals=([.1]*rate if not at_risk or i<150 else [10.5]*rate)
        result.append(BlockOutcome(i,tuple(vals),rate if at_risk and i>=150 else 0))
    return tuple(result)


def runner(seed=20261210):
    env=make_world(seed,0,'holdout')
    sim=CancellablePeriodSimulator(env,make_legal_layout(env),pick,1,0,False,
                                   request_timeout_seconds=1.)
    return FullPhysicalMacroRunner(sim,scheduler_identity='P2-frozen-S',
                                  environment_identity=f'P2-world-{seed}')


def test_p2_old_p1_still_untouched():
    assert len(make_world(20261210,0,'holdout').c.services)==10
    assert sum(len(x) for x in make_world(20261210,0,'holdout').c.services)==28


def test_p2_sample_design_predeclared_independent_of_policy():
    a=sample_blocks(0,2026,(2,4,5,3));b=sample_blocks(0,2026,(2,4,5,3))
    assert a==b and len(a)==14 and len(set(a))==14
    assert [sum(lo<=i<hi for i in a) for lo,hi in ((0,12),(12,100),(100,200),(200,300))]==[2,4,5,3]
    assert sample_blocks(1,2026,(2,4,5,3))!=a


@pytest.mark.parametrize('counts',[(1,1,1,1),(2,2,2,2),(3,5,6,9),(12,88,100,100)])
def test_p2_complete_stratified_unbiased_on_constant_population(counts):
    population=blocks(rate=2)
    s=sample_blocks(3,2025,counts)
    result=estimate(population,s)
    assert result['requests_estimate']==pytest.approx(600.)
    assert result['penalized_mean_seconds']==pytest.approx(.1)
    assert result['timeout_fraction']==pytest.approx(0.)
    assert result['p99_penalized_seconds']==pytest.approx(.1)
    if min(counts)>=2:assert result['mean_se']==pytest.approx(0.)
    assert not result['reliable']


def test_p2_empty_stratum_is_legitimate_not_fake_zero_mean():
    population=tuple(BlockOutcome(i,() if i<100 else (.5,),0) for i in range(300))
    out=estimate(population,sample_blocks(0,123,(2,4,5,5)))
    assert out['requests_estimate']==pytest.approx(200.)
    assert out['penalized_mean_seconds']==pytest.approx(.5)


def test_p2_all_empty_population_rejected_as_estimation_source():
    population=tuple(BlockOutcome(i,(),0) for i in range(300))
    e=estimate(population,sample_blocks(0,3,(2,2,2,2)))
    assert e['requests_estimate']==0 and not e['reliable']
    assert e['penalized_mean_seconds'] is None


def test_p2_p99_from_weighted_requests_not_per_window_p99_mean():
    weighted=[(.1,100),(.1,100),(.1,100),(8.,1)]
    assert weighted_quantile(weighted,.99)==pytest.approx(.1)
    b=blocks(rate=2,at_risk=True)
    out=estimate(b,tuple(range(300)))
    assert out['p99_penalized_seconds']==pytest.approx(10.5)
    assert out['timeout_fraction']==pytest.approx(.5)


def test_p2_full_block_selection_matches_numpy_linear_p99():
    population=tuple(BlockOutcome(i,(float(i)/100.,),int(i>=270)) for i in range(300))
    expected=truth_metrics(population)
    result=estimate(population,tuple(range(300)))
    assert result['p99_penalized_seconds']==pytest.approx(expected['p99_penalized_seconds'])
    assert result['penalized_mean_seconds']==pytest.approx(expected['penalized_mean_seconds'])
    assert result['timeout_fraction']==pytest.approx(expected['timeout_fraction'])


def test_p2_variance_and_rare_tail_uncertainty_not_marked_reliable():
    pop=tuple(BlockOutcome(i,((.1 if i%2 else 2.),),1 if i%2==0 else 0) for i in range(300))
    e=estimate(pop,sample_blocks(0,44,(2,2,2,2)))
    assert e['mean_se'] is not None and e['mean_se']>=0
    assert e['timeout_fraction_se'] is not None
    assert e['reliable'] is False


def test_p2_sample_validation_rejects_missing_stratum_and_duplicate_ids():
    pop=blocks()
    with pytest.raises(ValueError,match='Every declared stratum'):
        estimate(pop,(0,13,104))
    with pytest.raises(ValueError,match='Invalid sample'):
        estimate(pop,(0,0,13,104,211))
    with pytest.raises(ValueError):
        sample_blocks(0,1,(13,1,1,1))


def test_p2_audit_is_offline_even_after_perfect_results():
    pop=blocks(rate=2)
    truth=truth_metrics(pop);e=estimate(pop,sample_blocks(0,13,(3,3,3,3)))
    a=audit_holdout([('independent-fixture',truth,e)])
    assert a['all_holdout_errors_within_thresholds']
    assert not a['online_training_authorized']
    assert not a['exact_successor_state_available']


def test_p2_bad_calibration_retains_failure():
    p=blocks(at_risk=True)
    true=truth_metrics(p)
    e=estimate(p,(0,1,12,13,100,101,200,201))
    a=audit_holdout([('nonstationary',true,e)],max_failure_abs_error=.01)
    assert not a['all_holdout_errors_within_thresholds']
    assert a['cases'][0]['failure_abs_error']>0


def test_p2_idle_boundary_requires_complete_recent_tape():
    with pytest.raises(RuntimeError,match='missing arrivals'):
        certify_idle_boundary(boundary_seconds=7200,max_request_ttl=3,arrivals=[],complete_recent_tape=False)
    with pytest.raises(RuntimeError,match='inside'):
        certify_idle_boundary(boundary_seconds=7200,max_request_ttl=3,
                              arrivals=[Arrival(7199.,1,0,0)],complete_recent_tape=True)
    with pytest.raises(RuntimeError,match='long-lived'):
        certify_idle_boundary(boundary_seconds=7200,max_request_ttl=3,arrivals=[],
                              complete_recent_tape=True,active_background=True)
    v=certify_idle_boundary(boundary_seconds=7200,max_request_ttl=3,
               arrivals=[Arrival(7190.,1,0,0)],complete_recent_tape=True)
    assert v.active_foreground_exactly_zero and not v.exact_reward_available


def test_p2_completed_arrival_truth_requires_terminal_and_owner():
    req=SimpleNamespace(id=5,arrival=Arrival(2.,1,0,0),lifecycle_status='COMPLETED',
                        finish=2.2,deadline=3.,timed_out_at=None)
    blocks=truth_from_requests([req],0,failure_penalty=10.)
    assert truth_metrics(blocks)['penalized_mean_seconds']==pytest.approx(.2)
    assert blocks[0].n==1
    req.lifecycle_status='ACTIVE'
    with pytest.raises(ValueError,match='unsettled'):
        truth_from_requests([req],0,failure_penalty=10.)


def test_p2_exact_cache_miss_and_hit_same_state(tmp_path):
    arrivals=[Arrival(1.+i*.04,i,0,i%10) for i in range(50)]
    cache=ExactMacroCache(tmp_path)
    x=runner()
    x1,res1,m1=cache.step(x,arrivals,external_fingerprint='exact-traffic-1',
                          tape_complete=True,decision_identity='keep-1')
    assert m1['mode']=='EXACT_EXECUTED' and m1['cached']
    y=runner()
    y1,res2,m2=cache.step(y,list(reversed(arrivals)),external_fingerprint='exact-traffic-1',
                          tape_complete=True,decision_identity='keep-1')
    assert m2['mode']=='EXACT_REPLAY' and m1['key']==m2['key']
    assert res2==res1
    assert x1.checkpoint(external_fingerprint='exact-traffic-1')['sha256']==\
           y1.checkpoint(external_fingerprint='exact-traffic-1')['sha256']
    assert x1.sim.verify()==pytest.approx(y1.sim.verify())


def test_p2_cache_rejects_mutable_scheduler_even_with_claimed_same_name(tmp_path):
    env=make_world(20261210,0,'holdout')
    class Mutable:
        def __init__(self):self.bias=0
        def __call__(self,observation,mask):
            return int(np.flatnonzero(mask)[self.bias])
    sim=CancellablePeriodSimulator(env,make_legal_layout(env),Mutable(),1,0,False,
                                   request_timeout_seconds=1.)
    unsafe=FullPhysicalMacroRunner(sim,scheduler_identity='identical-name',
                                   environment_identity='P2-world')
    with pytest.raises(RuntimeError,match='stateless frozen'):
        ExactMacroCache(tmp_path).step(unsafe,[],tape_complete=True,external_fingerprint='traffic')


def test_p2_cache_changed_traffic_executes_new_reference(tmp_path):
    cache=ExactMacroCache(tmp_path)
    a=[Arrival(2.,1,0,1)]
    cache.step(runner(),a,external_fingerprint='fp',tape_complete=True)
    _,_,status=cache.step(runner(),[Arrival(2.1,1,0,1)],
                          external_fingerprint='fp',tape_complete=True)
    assert status['mode']=='EXACT_EXECUTED'
    assert len(list(tmp_path.glob('*.json')))==2


def test_p2_cache_rejects_corrupted_receipt_and_unfinished_input(tmp_path):
    cache=ExactMacroCache(tmp_path)
    a=[Arrival(2.,1,0,1)]
    cache.step(runner(),a,external_fingerprint='fp',tape_complete=True)
    file=next(tmp_path.glob('*.json'))
    z=json.loads(file.read_text());z['payload']['result']['meta']['start']=999
    file.write_text(json.dumps(z))
    with pytest.raises(ValueError,match='Corrupted'):
        cache.step(runner(),a,external_fingerprint='fp',tape_complete=True)
    with pytest.raises(ValueError,match='complete'):
        cache.step(runner(),a,external_fingerprint='fp',tape_complete=False)


def test_p2_cache_demand_advance_blocked_until_full_state_protocol(tmp_path):
    cache=ExactMacroCache(tmp_path)
    with pytest.raises(RuntimeError,match='demand advance'):
        cache.step(runner(),[],external_fingerprint='fp',tape_complete=True,advance_demand=True)


def test_p2_cache_redeploy_and_keep_do_not_collide(tmp_path):
    cache=ExactMacroCache(tmp_path)
    reference=runner()
    target=make_legal_layout(reference.sim.env,first_host=1)
    _,_,keep=cache.step(reference,[],external_fingerprint='same',tape_complete=True)
    new=runner()
    _,_,changed=cache.step(new,[],action='REDEPLOY',candidate=target,
                           external_fingerprint='same',tape_complete=True)
    assert keep['key']!=changed['key']
    assert changed['mode']=='EXACT_EXECUTED'


def test_p2_runtime_denies_unverified_statistical_next_state(tmp_path):
    executor=P2MacroExecutor(ExactMacroCache(tmp_path))
    with pytest.raises(RuntimeError,match='successor state'):
        executor.step(runner(),[],mode='SAMPLE_FAST',external_fingerprint='fp',tape_complete=True)
    with pytest.raises(RuntimeError,match='training denied'):
        executor.step(runner(),[],mode='FULL_REFERENCE',external_fingerprint='fp',
                      tape_complete=True,training=True)


def test_p2_runtime_full_and_cached_return_same_reward(tmp_path):
    ex=P2MacroExecutor(ExactMacroCache(tmp_path))
    arrivals=[Arrival(10.2,1,0,0)]
    a,ref,meta=ex.step(runner(),arrivals,mode='FULL_REFERENCE',
                       tape_complete=True,external_fingerprint='fp')
    b,first,_=ex.step(runner(),arrivals,mode='EXACT_CACHE',
                      tape_complete=True,external_fingerprint='fp')
    c,replay,info=ex.step(runner(),arrivals,mode='EXACT_CACHE',
                         tape_complete=True,external_fingerprint='fp')
    assert ref==first==replay
    assert meta['mode']=='FULL_REFERENCE' and info['mode']=='EXACT_REPLAY'
    assert b.sim.verify()==pytest.approx(c.sim.verify())


def test_p2_regeneration_failure_without_regenerative_gap():
    dense=[Arrival(7000.+i*.1,i,0,0) for i in range(2000)]
    with pytest.raises(RuntimeError,match='No certified idle gap'):
        choose_regeneration(dense,start=7000.,end=7200.,max_ttl=1.5,
                            complete_arrival_tape=True)


def test_p2_regeneration_rejects_background_and_missing_tape():
    xs=[Arrival(0.,0,0,0),Arrival(7.,1,1,1)]
    with pytest.raises(RuntimeError,match='complete'):
        choose_regeneration(xs,start=0.,end=7200.,max_ttl=1.5,
                            complete_arrival_tape=False)
    with pytest.raises(RuntimeError,match='long-lived'):
        choose_regeneration(xs,start=0.,end=7200.,max_ttl=1.5,
                            complete_arrival_tape=True,background_present=True)


def test_p2_regeneration_agrees_with_real_28_stage_live_workload():
    from research.PHYSICAL_REBUILD_P2.smoke import make_tape
    seed=20261210
    traffic=make_tape(seed,'steady')
    full=runner(seed)
    full.step_macro(traffic,tape_complete=True)
    cert=choose_regeneration(traffic,start=0.,end=7200.,max_ttl=1.,
                             complete_arrival_tape=True)
    env=make_world(seed,0,'holdout')
    regen=rebuild_live_queue(env,make_legal_layout(env),pick,traffic,cert,
                             service_timeouts=1.,deterministic_request_id_independent_scheduler=True)
    expected=live_work_signature(full.sim)
    actual=live_work_signature(regen)
    assert cert.skipped_arrival_count>=len(traffic)-20
    assert len(expected)==len(actual)
    for x,y in zip(expected,actual):
        assert x[:7]==y[:7]
        assert x[7:]==pytest.approx(y[7:],abs=1e-8)
    assert not cert.complete_reward_available and not cert.drop_in_p1_snapshot_compatible


def test_p2_regeneration_does_not_pretend_to_restore_p1_reward():
    xs=[Arrival(0.5,0,0,0),Arrival(1.,1,0,0)]
    cert=choose_regeneration(xs,start=0.,end=7200.,max_ttl=1.,complete_arrival_tape=True)
    assert cert.from_seconds==7200.
    assert cert.skipped_arrival_count==2
    assert not cert.complete_reward_available


def test_p2_regeneration_rejects_wrong_ttl_and_changed_traffic():
    seed=20261210
    tape=[Arrival(0.2,0,0,1),Arrival(500.,1,0,1),Arrival(7199.9,2,0,1)]
    cert=choose_regeneration(tape,start=0.,end=7200.,max_ttl=1.5,complete_arrival_tape=True)
    env=make_world(seed,0,'holdout');layout=make_legal_layout(env)
    with pytest.raises(RuntimeError,match='TTL'):
        rebuild_live_queue(env,layout,pick,tape,cert,
                           service_timeouts=3.,deterministic_request_id_independent_scheduler=True)
    modified=tape.copy();modified[0]=Arrival(0.3,0,0,1)
    with pytest.raises(RuntimeError,match='tape identity'):
        rebuild_live_queue(env,layout,pick,modified,cert,
                           service_timeouts=1.5,deterministic_request_id_independent_scheduler=True)
