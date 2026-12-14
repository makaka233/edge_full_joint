"""Real native V1 physical tests: adverse but legal workloads, checkpoint & KKT conservation.

These are physical metamorphic/invariant checks, not direct Python P9 simulator
source pairing. Every arrival stays live until physical completion.
"""
import numpy as np
import pytest

from simulation.environment import Runner
from agents.deployment.policy import decode_scores_original
from simulation.reward import legal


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


def test_cpu_finish_pf_wired_sqrt_and_wireless_equal_on_real_events(tmp_path):
    import json
    from simulation.native.inputs import SERVICES
    trace = tmp_path/'events.jsonl'
    header = tmp_path/'manifest.json'
    header.write_text('{"kind":"manifest"}')
    r = Runner()
    try:
        r.enable_event_trace(trace,header)
        r.set_layout(decode_scores_original(np.full((28,32),-10.)))
        r.arrivals([dict(arrival=.0003*i,id=i,user=i,access=i%4,service=i%10) for i in range(48)])
        r.advance(120.)
        assert r.macro(0)['completed']==48
    finally:
        r.close()
    checked = set()
    for event in map(json.loads,trace.read_text().splitlines()):
        if event['kind']!='kkt' or len(event['jobs'])<2:
            continue
        _,work,rate = np.array(event['jobs']).T
        idx = event['resource']
        if idx<32:
            weights = 1/(1+work/min(SERVICES['work']))
            if np.ptp(work)>1e-4:
                checked.add('cpu')
        elif idx<136:
            weights = np.sqrt(np.maximum(work,1e-14))
            if np.ptp(work)>1e-4:
                checked.add('wired')
        else:
            weights = np.ones_like(work)
            checked.add('wireless')
        np.testing.assert_allclose(rate,event['capacity']*weights/weights.sum(),rtol=1.e-12)
    assert checked=={'cpu','wired','wireless'}


def test_long_lived_requests_survive_slot_collision_and_real_tail():
    from simulation.demand import EvolvingDemand,H
    r=Runner()
    try:
        r.set_layout(decode_scores_original(np.full((28,32),-10.)))
        # First cohort competes on the same uplink. Its ID 0 is still active
        # when ID 8192 arrives more than 1.5 seconds later.
        r.arrivals([dict(arrival=H-2.,id=i,user=i,access=0,service=5) for i in range(200)])
        r.arrivals([dict(arrival=H-.1,id=8192,user=1,access=1,service=0)])
        r.advance(H)
        assert r.memory_receipt()['ring_capacity']>8192
        assert r.macro(0)['pending']>0 and r.macro(0)['mean_completed_s'] is None
        demand=EvolvingDemand(6401,rate_scale=.02)
        demand.read(0,H)
        n=r.complete_cohorts(demand,np.random.default_rng(4),[0],8193)
        assert r.time>H+1.5 and n==r.macro(1)['arrived']>0
        assert r.macro(0)['completed']==201 and r.macro(0)['mean_completed_s']>1.5
        assert r.verify()['code']==0
    finally:
        r.close()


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
            if stress:
                assert a['active']>0
            for r in (primary,sibling,restored):
                r.advance(7600.)
            a,b,c=map(_state,(primary,sibling,restored))
            _assert_same(a,b)
            _assert_same(a,c)
            assert a['active']==0
            assert a['scores'][0]['arrived']==len(first)
            assert a['scores'][1]['arrived']==len(second)
            for q in a['scores']:
                assert q['pending']==0
                assert q['arrived']==q['completed'] and not q['timed_out']
                assert 0<q['mean_completed_s']<float('inf')
        finally:
            restored.close()
    finally:
        primary.close();sibling.close()
