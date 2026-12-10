"""Regression tests: exogenous hidden bursts, stage capacity, and D provenance."""
import numpy as np
import pytest
from edge_d._engine.edge_rl.model import Arrival
from edge_joint.physical_rebuild.macro_preflight import inspect_full_tape
from edge_joint.physical_rebuild.macro_d_bridge import (
    FastStateNotAdmitted,d_observation_from_closed_macro,verify_t_native_not_fabricated)
from research.FAST_6X40_VALIDATE.compare import windows,make_case_env,make_layout,tape_source,PERIOD


def test_normal_stable20_is_not_forced_to_exact_by_exogenous_preflight():
    e=make_case_env('stable20',20261210)
    tape,_,_=tape_source(e,20.,2*PERIOD,'stable',20261251)
    r=inspect_full_tape(e,make_layout('stable20',e,'A',0),tape[0],
        period=0,score_windows=windows(0,20261210))
    assert r['complete_input_request_count']>140000
    assert r['requires_full_physics'] is False
    assert r['bins_not_covered_by_scores']>0


def test_unsampled_concentrated_global_burst_is_rejected():
    e=make_case_env('stable20',20261210)
    m=make_layout('stable20',e,'A',0)
    sample=windows(0,20261210)
    idx=next(i for i in range(180) if not any(
        (i+1)*40 > x['start'] and i*40 < x['end'] for x in sample))
    rng=np.random.default_rng(19)
    initial=[Arrival(float(t),int(k),k%32,k%10) for k,t in enumerate(np.arange(0.,7200.,.05))]
    # Outlier placed fully between all registered score windows.
    cluster=[Arrival(idx*40+1+(j+.5)*.001,100000+j,7,6) for j in range(2300)]
    tape=sorted(initial+cluster,key=lambda a:a.time)
    before=inspect_full_tape(e,m,initial,period=0,score_windows=sample)
    after=inspect_full_tape(e,m,tape,period=0,score_windows=sample)
    assert not before['requires_full_physics']
    assert after['requires_full_physics']
    assert after['flags_in_unscored_bins']>0
    assert ('GLOBAL_UNEXPECTED_ARRIVAL_BURST' in after['reasons'] or
            'REGION_SERVICE_DEMAND_BURST' in after['reasons'])


def test_service_location_hotspot_not_necessarily_global_rate():
    e=make_case_env('stable20',20261210)
    m=make_layout('stable20',e,'A',0)
    sample=windows(0,20261210)
    rng=np.random.default_rng(3)
    base=[Arrival(float(t),i, i%32,i%10) for i,t in enumerate(np.arange(0.,7200.,.05))]
    selected=next(i for i in range(180) if not any(
        (i+1)*40>x['start'] and i*40<x['end'] for x in sample))
    tape=[Arrival(a.time,a.user,24 if selected*40<=a.time<(selected+1)*40
             else a.access,6 if selected*40<=a.time<(selected+1)*40
             else a.service) for a in base]
    out=inspect_full_tape(e,m,tape,period=0,score_windows=sample)
    assert 'REGION_SERVICE_DEMAND_BURST' in out['reasons']
    assert out['flags_in_unscored_bins']>0


def test_policy_unverified_fails_closed():
    e=make_case_env('stable20',20261210)
    out=inspect_full_tape(e,make_layout('stable20',e,'A',0),[],
       period=0,score_windows=windows(0,20261210),
       scheduler_mode='learned_dynamic_policy')
    assert out['requires_full_physics']
    assert 'UNVERIFIED_STATEFUL_OR_LEARNED_S_POLICY' in out['reasons']


def test_d_bridge_requires_registered_real_plan_and_no_fake_t():
    e=make_case_env('stable20',20261210)
    macro=dict(schema='FAST_MACRO_STATE_V1',period=0,end_seconds=7200.,
       queue={'status':'EMPIRICAL_MATCH'},
       demand={'node_service_rate':(np.ones((32,10))*.003).tolist()})
    m=make_layout('stable20',e,'A',0)
    with pytest.raises(FastStateNotAdmitted, match='lifecycle'):
        d_observation_from_closed_macro(e,macro,current_layout=m)
    with pytest.raises(FastStateNotAdmitted,match='native T74'):
        verify_t_native_not_fabricated()


def test_registered_lifecycle_generates_real_native_D_observation():
    """Positive shape/provenance test, not end-to-end approximate training."""
    import json
    from pathlib import Path
    import torch
    from edge_d.user_lifecycle import UserPlan
    from research.D_LEARNED.policy import DirectMatrixPolicy

    e=make_case_env('stable20',20261210)
    cfg=json.loads(Path('configs/exp112_lifecycle.json').read_text(encoding='utf-8'))
    plan=UserPlan.generate(cfg,20261210,'stable',e.w.regions)
    assert len(plan.summary(1))==20
    assert len(plan.active[0])==3500
    e.w.user_plan=plan
    # First physical macro has already closed; D reads observed prior demand
    # and real UserPlan's next (period 2) known population forecast.
    e.w.plan_period=2
    macro=dict(schema='FAST_MACRO_STATE_V1',period=0,end_seconds=7200.,
        queue={'status':'EMPIRICAL_MATCH'},
        demand={'node_service_rate':(np.ones((32,10))*.003).tolist()})
    layout=make_layout('stable20',e,'A',0)
    receipt=d_observation_from_closed_macro(e,macro,current_layout=layout)
    x=receipt['feature_tensor']
    assert x.shape==(28,32,39)
    assert torch.isfinite(x).all()
    assert receipt['lifecycle_source']=='REAL_USER_PLAN'
    model=DirectMatrixPolicy()
    with torch.no_grad():
        scores=model.mean_from_features(x)
    assert scores.shape==(896,) and torch.isfinite(scores).all()
    assert receipt['d_t_training_authorized'] is False
