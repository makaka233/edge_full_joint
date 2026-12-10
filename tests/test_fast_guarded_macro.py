"""Independent guarded fast macro unit checks; no training claims."""
import numpy as np
from edge_d._engine.edge_rl.model import Arrival
from edge_d.world import LoadAwareHeuristic
from edge_joint.physical_rebuild.fast_guarded_macro import (
    failure_screen,assess_risk,summarize_samples,macro_state,guarded_sample)
from research.SIM_V1_VALIDATION.run import world,deployment
from research.FAST_6X40_VALIDATE.compare import windows


def fixture_row(stratum,n=200,failed=0,latency=.35,kind='base'):
    delays=[latency]*(n-failed)+[11.5]*failed
    return dict(stratum=stratum,n=n,failed=failed,delay_sum=sum(delays),
        mean_delay=sum(delays)/n,max_delay=max(delays),delays=delays,
        kind=kind,start=100+stratum*1200,end=140+stratum*1200)


def test_normal_no_timeout_not_flagged():
    r=assess_risk([fixture_row(k,n=500) for k in range(6)])
    assert not r['high_risk']
    assert r['screening_interval'][1]<.01


def test_near_threshold_and_bad_failures_detected():
    a=[fixture_row(k,n=200,failed=2) for k in range(6)]
    r=assess_risk(a)
    assert r['high_risk'] and 'OBSERVED_FAILURES' in r['reason']
    # Exactly 1% timeouts need not yet place the *empirical* P99 into the
    # failure mass, so the threshold-uncertainty alert is the correct gate.
    assert 'P99_FAILURE_THRESHOLD_CROSSED' in r['reason']
    b=[fixture_row(k,n=60,failed=(3 if k==5 else 0)) for k in range(6)]
    assert assess_risk(b)['high_risk']


def test_stratification_reweights_second_draw_and_request_count():
    a=[fixture_row(k,n=100,latency=.30) for k in range(6)]
    b=[fixture_row(k,n=100,latency=.30,kind='additional') for k in range(6)]
    one=summarize_samples(a);two=summarize_samples(a+b)
    assert np.isclose(one['mean_e2e_ms'],300.)
    assert np.isclose(two['mean_e2e_ms'],300.)
    assert np.isclose(one['estimated_request_count'],18000.)
    assert np.isclose(one['estimated_request_count'],two['estimated_request_count'])
    assert one['sampling_wall_duration_seconds']==240
    assert two['sampling_wall_duration_seconds']==480


def test_compact_state_has_clock_resource_vectors_and_fail_closed_labels():
    env=world(scaled=False)
    mat=deployment(env,'A')
    pick=LoadAwareHeuristic().scheduler()
    tape=[Arrival(7199.9,1,0,0)]
    state=macro_state(env,mat,pick,tape,period=0)
    assert state['period']==0 and state['end_seconds']==7200
    assert state['demand']['request_count']==1
    assert len(state['queue']['cpu_remaining'])==32
    assert len(state['queue']['wired_remaining'])==104
    assert state['queue']['status'] in ('EMPIRICAL_MATCH','EXACT_CERTIFIED','FULL_REQUIRED')
    assert state['formal_D_T_training_authorized'] is False
    assert state['can_restore_original_p4_checkpoint'] is False


def test_seconds_and_selection_are_kept_finite():
    from edge_joint.physical_rebuild.fast_guarded_macro import MACRO_SECONDS,SCORE_SECONDS,WARM_SECONDS,STRATA
    assert MACRO_SECONDS==7200 and SCORE_SECONDS==40 and WARM_SECONDS==24 and STRATA==6
    assert windows(0,20261210)==windows(0,20261210)
