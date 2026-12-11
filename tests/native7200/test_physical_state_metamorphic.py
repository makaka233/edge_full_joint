"""Real native V1 physical tests: adverse but legal workloads, checkpoint & KKT conservation.

These are physical metamorphic/invariant checks, not direct Python P9 simulator
source pairing. They deliberately keep all timeouts in their accounting.
"""
from edge_joint.native7200.paths import PROJECT, PACKAGE, NATIVE, FIXTURES, CONFIG as CONFIG_DIR, TESTS, RESULTS
import sys
from pathlib import Path
import numpy as np
import pytest

ROOT=PROJECT
from edge_joint.native7200.native_bridge import Runner
from edge_d.native7200 import decode_scores_original
from edge_joint.native7200.deployment_resources import legal


def _arrivals(seed,stress):
    rng=np.random.default_rng(seed)
    count=1200 if stress else 140
    first=[]
    for i in range(count):
        arrival=7199.72+0.00014*i if stress else .01+i*.08
        first.append(dict(arrival=arrival,id=i,user=seed*100000+i,
           access=int(rng.integers(32)),service=int(rng.integers(10))))
    second=[dict(arrival=7200.03+.001*j,id=count+j,
             user=seed*100000+count+j,access=j%32,service=j%10) for j in range(90)]
    return first,second


def _state(r):
    cpu,inflight,links=r.physical_snapshot()
    return dict(clock=r.time,active=r.active(),scores=(r.macro(0),r.macro(1)),
      cpu=cpu,inflight=inflight,links=links,stats=r.statistics(),verify=r.verify())


def _assert_same(a,b):
    assert a['clock']==b['clock']
    assert a['active']==b['active']
    assert a['scores']==b['scores']
    assert a['stats']==b['stats']
    assert a['verify']==b['verify']
    for name in ('cpu','inflight','links'):
        np.testing.assert_allclose(a[name],b[name],rtol=0,atol=0)


@pytest.mark.parametrize('seed',[13,14])
@pytest.mark.parametrize('stress',[False,True])
def test_real_physical_stress_keep_redeploy_cross_boundary_and_restore(tmp_path,seed,stress):
    rng=np.random.default_rng(seed)
    minimal=decode_scores_original(np.full((28,32),-10.))
    alternative=decode_scores_original(rng.normal(0,.5,(28,32)))
    assert minimal.sum()==28 and legal(minimal) and legal(alternative)
    first,second=_arrivals(seed,stress)
    primary=Runner('A')
    sibling=Runner('A')
    try:
        primary.set_layout(minimal)
        sibling.set_layout(minimal)
        primary.arrivals(first)
        sibling.arrivals(first)
        # Same physical time with different advancement partitioning.
        primary.advance(7200.)
        sibling.advance(3599.0)
        sibling.advance(7199.7)
        sibling.advance(7200.)
        _assert_same(_state(primary),_state(sibling))
        path=tmp_path/f'stress_{seed}_{stress}.bin'
        primary.save_physical(path)
        restored=Runner('A')
        try:
            restored.restore_physical(path)
            _assert_same(_state(primary),_state(restored))
            # New requests may use a new placement but in-flight requests must
            # preserve their old destination; no queue is cleared at GS7200.
            for r in (primary,sibling,restored):
                r.set_layout(alternative)
                r.arrivals(second)
            primary.advance(7202.)
            sibling.advance(7200.95)
            sibling.advance(7202.)
            restored.advance(7202.)
            a,b,c=map(_state,(primary,sibling,restored))
            _assert_same(a,b)
            _assert_same(a,c)
            assert a['verify']['code']==0
            assert a['active']==0
            assert a['scores'][0]['arrived']==len(first)
            assert a['scores'][1]['arrived']==len(second)
            for q in a['scores']:
                assert q['pending']==0
                assert q['arrived']==q['completed']+q['timed_out']
                assert 0<=q['mean_penalized_s']<=11.5+1e-8
        finally:
            restored.close()
    finally:
        primary.close();sibling.close()
