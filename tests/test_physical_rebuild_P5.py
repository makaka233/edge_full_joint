"""P5 tests: physical probes are real short event simulations but never ground truth."""
import pytest
from edge_d._engine.edge_rl.model import Arrival
from edge_d.world import make_world
from research.PHYSICAL_REBUILD_P0.smoke import make_legal_layout,pick
from edge_joint.physical_rebuild.p5_surrogate import (
    STRATA, time_blocks, weighted_p99, run_fast_probe,
    calibrate_errors,assess_prediction,EmpiricalErrorLimits,UncalibratedApproximation)


def environment():
    env=make_world(20261210,0,'holdout')
    return env,make_legal_layout(env)


def test_stratification_design_and_common_seed():
    for n in (1,2,4,8,12):
        a=time_blocks(0.,n,7);b=time_blocks(0.,n,7)
        assert a==b
        assert len(a)==4*n
        assert all(int(x['start'])%24==0 for x in a)
        for lo,hi in STRATA:
            assert sum(x['weight'] for x in a if lo<=x['block']<hi)==pytest.approx(hi-lo)


def test_correct_risk_no_training_shortcuts():
    env,layout=environment()
    z=run_fast_probe(env,layout,pick,[],samples_per_stratum=1)
    assert z['training_authorized'] is False
    assert z['successor_proven_exact'] is False
    assert z['penalized_e2e_seconds'] is None
    assert z['proposed_boundary']['active']==0
    assert z['tail_warmup_match']


def test_nonempty_actual_stage_execution():
    env,layout=environment()
    arrivals=[Arrival(24*i+1.,i,0,i%10) for i in range(300)]
    z=run_fast_probe(env,layout,pick,arrivals,samples_per_stratum=1,
                     warmup_seconds=4,short_boundary_warmup=5,long_boundary_warmup=12)
    assert z['total_observed_requests']==4
    assert z['sample_count']==4
    assert z['penalized_e2e_seconds']>0
    assert z['timeout_fraction']>=0


def test_cross_boundary_request_is_active_not_erased():
    env,layout=environment()
    arrivals=[Arrival(7199.99,0,0,0)]
    z=run_fast_probe(env,layout,pick,arrivals,samples_per_stratum=2,
                    warmup_seconds=5,short_boundary_warmup=5,long_boundary_warmup=12)
    assert z['proposed_boundary']['active']==1
    assert z['proposed_boundary']['wireless_work']>0
    assert z['tail_warmup_match']


def test_unsupported_policy_background_rejected():
    e,m=environment()
    with pytest.raises(UncalibratedApproximation,match='stateful'):
        run_fast_probe(e,m,pick,[],stateless_scheduler=False)
    with pytest.raises(UncalibratedApproximation,match='background'):
        run_fast_probe(e,m,pick,[],background_absent=False)


def test_invalid_input_rejected():
    e,m=environment()
    with pytest.raises(ValueError,match='sorted'):
        run_fast_probe(e,m,pick,[Arrival(2.,0,0,0),Arrival(1.,1,0,0)])
    with pytest.raises(ValueError,match='outside'):
        run_fast_probe(e,m,pick,[Arrival(7200.,0,0,0)])
    with pytest.raises(ValueError,match='macro boundary'):
        run_fast_probe(e,m,pick,[],macro_start=24.)
    with pytest.raises(ValueError,match='Choose'):
        run_fast_probe(e,m,pick,[],samples_per_stratum=0)


def test_weighted_percentile():
    assert weighted_p99([(0.1,1.),(0.2,100.)])==0.2
    assert weighted_p99([]) is None


def test_calibration_requires_independent_full_pairs():
    with pytest.raises(UncalibratedApproximation,match='Too few'):
        calibrate_errors([],min_cases=8)
    rows=[dict(truth=dict(mean_seconds=1.,failure_fraction=.01,p99_seconds=2.,cpu_work=0.,link_work=0.,active_count=0),
               estimate=dict(mean_seconds=1.01,failure_fraction=.01,p99_seconds=2.01,cpu_work=0.,link_work=0.,active_count=0)) for _ in range(8)]
    z=calibrate_errors(rows)
    assert z['calibration_cases']==8
    assert not z['distribution_free_universal_bound']
    assert z['worst_observed_errors']['mean_seconds']==pytest.approx(.01)


def test_gate_never_claims_exact_queue():
    e,m=environment()
    z=run_fast_probe(e,m,pick,[],samples_per_stratum=1)
    c=dict(calibration_cases=8,worst_observed_errors={name:0. for name in
          ('mean_seconds','failure_fraction','p99_seconds','cpu_work','link_work','active_count')})
    limits=EmpiricalErrorLimits(.1,.1,.1,.1,.1,1)
    checked=assess_prediction(z,c,limits=limits,policy_in_calibration_support=True,
                              independent_holdout_passed=True)
    assert not checked['all_gates_passed']
    assert not checked['training_authorized']
    assert not checked['exact_successor_available']
    checked2=assess_prediction(z,c,limits=limits,policy_in_calibration_support=False,
                               independent_holdout_passed=True)
    assert not checked2['all_gates_passed']
    assert checked2['fallback']=='FULL_P4_PHYSICAL'


def test_risk_priority_is_offered_work_only_and_unbiased_weights():
    from edge_joint.physical_rebuild.p5_surrogate import time_blocks_risk
    env,_=environment()
    tape=[Arrival(24.*i+1.,i,0,0) for i in range(300)]
    # Force time block 190 and 205 to be heaviest; policy does not enter chooser.
    tape.extend(Arrival(24.*190+1.+j/100,j+300,0,0) for j in range(8))
    tape.extend(Arrival(24.*205+1.+j/100,j+400,0,0) for j in range(5))
    tape.sort(key=lambda a:a.time)
    choices=time_blocks_risk(0.,tape,env,2,71)
    assert len(choices)==8
    assert sum(x['weight'] for x in choices)==pytest.approx(300.)
    assert sum(x['selection']=='high-offered-work-certainty' for x in choices)==2
    assert {190,205}.issubset({x['block'] for x in choices})
    assert choices==time_blocks_risk(0.,tape,env,2,71)


def test_p99_gate_rejects_failure_rate_near_one_percent():
    from edge_joint.physical_rebuild.p5_surrogate import p99_failure_guard
    samples=[dict(weight=10.,n=100,failed=1) for _ in range(8)]
    checked=p99_failure_guard(dict(samples=samples),timeout_s=1.5)
    assert checked['rejected']
    assert checked['reason']=='P99_FAILURE_THRESHOLD_NOT_IDENTIFIED'
    clean=p99_failure_guard(dict(samples=[dict(weight=10.,n=1000,failed=0) for _ in range(8)]),timeout_s=1.5)
    assert clean['rejected'] is False


def test_risk_mode_directly_uses_real_original_physics():
    env,m=environment()
    tape=[Arrival(24.*i+1.,i,0,i%10) for i in range(300)]
    x=run_fast_probe(env,m,pick,tape,sampling_mode='risk',samples_per_stratum=2)
    assert x['sample_count']==8
    assert x['training_authorized'] is False
    assert x['tail_warmup_match']
    assert len(x['proposed_boundary']['cpu_by_node'])==32
    assert len(x['proposed_boundary']['wireless_by_access'])==32
