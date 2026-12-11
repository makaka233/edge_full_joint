"""Exact-law acceleration tests; no claim of identical RNG trajectories."""
from edge_joint.native7200.paths import PROJECT, PACKAGE, NATIVE, FIXTURES, CONFIG as CONFIG_DIR, TESTS, RESULTS
import sys
from pathlib import Path
import numpy as np
import pytest
ROOT=PROJECT
from edge_joint.native7200.formal_userplan import make_plan
from edge_joint.native7200.formal_demand import FormalDemand, H
from edge_joint.native7200.run_formal import create_rows


def test_batched_full_gs_is_reproducible_and_has_correct_conditional_law():
    plan=make_plan(13)
    demand=FormalDemand(plan,13)
    seed=98201
    a=create_rows(demand,np.random.default_rng(seed),0,2**25,'poisson-batched')
    b=create_rows(demand,np.random.default_rng(seed),0,2**25,'poisson-batched')
    assert a==b
    rates=np.asarray(demand.rates(0),float)
    total_expected=rates.sum()*H
    assert abs(len(a)-total_expected)<6*np.sqrt(total_expected)
    assert [r['id'] for r in a]==list(range(2**25,2**25+len(a)))
    assert all(0<=x['arrival']<H for x in a)
    assert all(a[i]['arrival']<=a[i+1]['arrival'] for i in range(len(a)-1))
    # The identity and conditional mark support is exact, not a proxy.
    uid_to_index={int(uid):j for j,uid in enumerate(plan.uid)}
    known=plan.active[0]
    active=set(int(u) for u in known)
    for item in a[::max(1,len(a)//3000)]:
        uid_index=uid_to_index[item['user']]
        assert uid_index in active
        assert plan.access[uid_index]==item['access']
        assert 0<=item['service']<10
    ap=np.bincount([q['access'] for q in a],minlength=32)
    for i in range(32):
        expected=H*rates[i]
        assert abs(ap[i]-expected)<7*np.sqrt(max(1,expected))
    # For a fixed access point, service marks are a mixture over active users.
    for i in (0,7,14,24):
        selected=np.asarray([q['service'] for q in a if q['access']==i],dtype=int)
        if len(selected)<500:continue
        expected=demand.mark[i]*len(selected)
        got=np.bincount(selected,minlength=10)
        assert np.all(np.abs(got-expected)<7*np.sqrt(np.maximum(1,expected)))


def test_modes_must_be_explicit_and_are_not_same_rng_path():
    demand=FormalDemand(make_plan(14),14)
    r1=create_rows(demand,np.random.default_rng(912),0,100,'source-thinning')
    r2=create_rows(demand,np.random.default_rng(912),0,100,'source-thinning')
    assert r1==r2
    with pytest.raises(ValueError,match='Unknown registered arrival mode'):
        create_rows(demand,np.random.default_rng(912),0,0,'future-proxy')
    a=create_rows(demand,np.random.default_rng(9),0,0,'poisson-batched')
    b=create_rows(demand,np.random.default_rng(9),0,0,'poisson-batched')
    assert a==b
    # Do not conflate identical stochastic laws with exact sample-path coupling.
    assert a!=r1


def test_batched_rejects_time_varying_or_nonphysical_intensity(monkeypatch):
    demand=FormalDemand(make_plan(13),13)
    original=demand.rates
    monkeypatch.setattr(demand,'rates',lambda t:original(t)+(1 if t>1 else 0))
    with pytest.raises(ValueError,match='constant finite'):
        demand.arrivals_batched_exact_law(0,10,np.random.default_rng(2))
    with pytest.raises(ValueError,match='Invalid external interval'):
        demand.arrivals_batched_exact_law(2,1,np.random.default_rng(2))


def test_checkpoint_arrival_law_is_refused_on_resume(tmp_path):
    import json
    from edge_joint.native7200.run_formal import load_cp
    p=tmp_path/'fake';p.mkdir()
    (p/'manifest.json').write_text(json.dumps(dict(schema='EXP112-P7-P8-native-formal-flow-v4-registered-arrival-law',
        seed=13,total_periods=8,lifecycle_mode='variable',arrival_mode='poisson-batched')))
    with pytest.raises(RuntimeError,match='arrival-law identity mismatch'):
        load_cp(p,13,8,'variable','source-thinning',300)
