"""Independent system generation and joint rejection logic."""
import copy
import numpy as np
import pytest

from simulation.world207 import generate
from simulation.support207 import support
from training.physical207 import DIRECT, SEARCH, combine, inventory


def test_generator_and_independence():
    w = generate(207999)
    extended = generate(207999, 2)
    other = generate(207998)
    for key in ('demand','scale','cpu','bw'):
        np.testing.assert_array_equal(w[key], extended[key][:len(w[key])])
        assert not np.shares_memory(w[key], other[key])
    assert not np.array_equal(w['work'],other['work'])
    assert w['work'].size>=704 and len(set(w['names']))>=8
    assert (w['s']>0).all() and (w['r']>0).all()
    for a,b in zip(w['offset'],w['offset'][1:]):
        np.testing.assert_array_equal(w['before'][a+1:b],w['data'][a:b-1])
        np.testing.assert_array_equal(w['rows'][a+1:b],w['out_rows'][a:b-1])
        assert w['data'][b-1]==0
    assert (w['touched'][w['entries']==0]==0).all()
    assert inventory(w,900)['expected_hz']>0
    assert np.array_equal(w['hot'], w['entries']*w['views']*(w['width']//8+8))
    assert np.array_equal(w['table']-w['hot'], 2*w['entries']*w['views']*w['width'])
    np.testing.assert_allclose(w['work']*w['speed'], np.broadcast_to(
        w['reference_seconds'][:,None], w['work'].shape))


def test_subset_supply_detects_shared_capacity_even_when_total_fits():
    w = dict(speed=np.ones(3), base=np.array([[.5,.5]]), biz=np.arange(2),
             ram=np.array([3.,1.,1.]), ssd=np.ones(3)*10, r=np.ones(2)*2,
             s=np.ones(2), reference_seconds=np.ones(2), names=np.array(['a','b']),
             offset=np.arange(3))
    r = support(w)
    assert r['total_pressure']<1 and max(r['whole_pressure'])<1
    assert r['blocked'] and r['critical_ratio']>1
    np.testing.assert_array_equal(r['critical_services'], w['names'])


def panel():
    def report(arm, seed, q, ms):
        search = dict(cpu_cap=10,trial_seconds=30,trials=[{'stamp':[1,2,3]}]) if arm in SEARCH else {}
        return dict(seed=seed, method=arm, horizon=900, agents='', sha='sha', dll='lib',
                    all_requests=q, tape=str(seed), request_audit=dict(floor_sha256='a'),
                    stable=True, meta=dict(max_gap=0.,numeric_pass=True), delay_ms=ms,
                    longest_s=1, ms=dict(upload=25., cpu=ms*.8-25, ingress=0.,middle=ms*.2,wire=ms*.2),
                    decisions=[dict(requested=True,search=search)], seconds=1., floor_ms=100.)
    return {a:[report(a,1,10,100), report(a,2,90,240 if a=='speed' else 300)]
            for a in DIRECT+SEARCH}


def test_formal_weighting_and_contradiction():
    result=combine(panel())
    assert result['metrics']['speed']['J']==226.
    assert result['incompatible'] and not result['formal_acceptance']
    assert result['allowable_max_ms']==pytest.approx(.85*226)
    ok=panel()
    for r in ok['speed']:
        r['delay_ms']=400.
    assert not combine(ok)['incompatible']
    for r in ok['joint']:
        r['floor_ms']=200.
    assert combine(ok)['incompatible']


def test_tapes_budgets_and_failures():
    groups=panel()
    for key,value in [('tape','x'),('all_requests',9),('horizon',899),('sha','different')]:
        bad=copy.deepcopy(groups)
        bad['balance'][0][key]=value
        with pytest.raises(ValueError):
            combine(bad)
    groups['whole'][0]['decisions'][0]['search']['cpu_cap']=20
    with pytest.raises(ValueError):
        combine(groups)
