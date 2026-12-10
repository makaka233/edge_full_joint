from dataclasses import replace
import math
import pytest
from edge_joint.multiscale.representative import NativeProbe,RegenerativeGate,UncertainMacro,combine_validation


def mk(i,**kwargs):
    d=dict(start=10+i*900.,duration=24.,requests=400,complete=400,
       censored=0,active_at_deadline=0,mean_penalized_seconds=.35+.005*i,
       p99_penalized_seconds=.51,cpu_max_utilization=.35,
       wired_max_utilization=.28,wireless_max_utilization=.31,
       trace_id=f'original-{i}',genuine_native=True,policy_version=7)
    d.update(kwargs)
    return NativeProbe(**d)


def test_accept_is_native_sample_only_not_exact_macro():
    g=RegenerativeGate()
    p=[mk(i) for i in range(4)]
    x=g.evaluate(p,start=0.,holding_cost=.1,switching_cost=.2)
    assert x.status=='sampled_eligible'
    assert x.sampled_reward==pytest.approx(-(10*x.mean_e2e_seconds+.3))
    assert not x.macro_reward_certified
    assert x.source.endswith('approximation')
    assert x.ci95_halfwidth_seconds<.060


def test_refuse_censored_backlog_and_saturation():
    g=RegenerativeGate()
    p=[mk(i) for i in range(4)]
    p[0]=mk(0,complete=399,censored=1,active_at_deadline=1)
    x=g.evaluate(p,start=0.,holding_cost=0.,switching_cost=0.)
    assert x.status=='abstain' and x.sampled_reward is None
    assert 'nonregenerative' in x.reason
    x=g.evaluate([mk(i,cpu_max_utilization=.99) for i in range(4)],
                 start=0.,holding_cost=0.,switching_cost=0.)
    assert x.sampled_reward is None and 'near_capacity' in x.reason


def test_refuse_unrepresentative_variability_and_missing_strata():
    g=RegenerativeGate()
    x=g.evaluate([mk(i) for i in range(3)],start=0.,holding_cost=0.,switching_cost=0.)
    assert x.status=='abstain' and 'too_few' in x.reason
    x=g.evaluate([mk(i,mean_penalized_seconds=[.1,.2,1.,1.9][i]) for i in range(4)],
                 start=0.,holding_cost=0.,switching_cost=0.)
    assert 'sampling_interval_too_wide' in x.reason


def test_reject_mixed_policy_duplicate_physics_outside_macro():
    g=RegenerativeGate()
    p=[mk(i) for i in range(4)]
    with pytest.raises(UncertainMacro,match='Duplicate'):
        g.evaluate(p+[mk(5,trace_id=p[0].trace_id)],start=0.,holding_cost=0.,switching_cost=0.)
    with pytest.raises(UncertainMacro,match='different S'):
        g.evaluate(p+[mk(5,policy_version=8)],start=0.,holding_cost=0.,switching_cost=0.)
    with pytest.raises(UncertainMacro,match='outside'):
        g.evaluate(p+[mk(5,start=7190.)],start=0.,holding_cost=0.,switching_cost=0.)


def test_sampling_strata_are_registered_deterministic_and_nonoverlapping():
    g=RegenerativeGate(minimum=4,maximum=8)
    a=g.plan(168*7200.,17)
    b=g.plan(168*7200.,17)
    assert a==b and len(a)==8
    assert len(set(a))==8
    assert set(int((p-168*7200.)//900.) for p in a)==set(range(8))
    assert max(a[:4])-min(a[:4])>3600
    assert all((v-168*7200.)%24==0 for v in a)


def test_unsupported_macro_claim_and_repeated_rejection():
    g=RegenerativeGate(max_rejected_periods=2)
    p=[mk(i,active_at_deadline=10) for i in range(4)]
    for _ in range(3):g.evaluate(p,start=0.,holding_cost=0.,switching_cost=0.)
    assert g.should_stop()
    good=g.evaluate([mk(i) for i in range(4)],start=0.,holding_cost=0.,switching_cost=0.)
    assert not g.should_stop()
    assert not combine_validation(-3.5,good,empirical_bias_tolerance=.1,identity_matched=True)['macro_certified']
    with pytest.raises(UncertainMacro):
        combine_validation(-3.5,good,empirical_bias_tolerance=.1,identity_matched=False)
