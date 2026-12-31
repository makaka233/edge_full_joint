"""Physical invariants. No trained policy, calls only the 203 event API."""
from pathlib import Path
import numpy as np
import pytest
from training.physical203 import Engine, summary, observation, choose, make, ROOT

pytestmark=pytest.mark.skipif(not (ROOT/'physical203bound.dll').exists(),reason='compile edge203.cpp first')


def test_whole_service_is_one_choice_using_both_stages():
    w=pair()
    w['work'][:]=[[.005,.09],[.60,.005]]
    w['demand'][0,0,0]=2.
    x=np.ones((2,2),int)
    staged=run(w,x)
    h=Engine(w,17,whole=True)
    try:
        result=h.run(x,20.,True)
        assert summary(result,20.,w)['meta']['numeric_pass']
        # First stage alone would pick node zero, full service picks one.
        assert result['visits'][0,1]>0 and staged['stats'][0,13]>0
        np.testing.assert_array_equal(result['visits'][0],result['visits'][1])
        assert not result['stats'][0,[12,13,20]].any()
        assert result['stats'][0,19]>0 and not result['refs'].any()
        np.testing.assert_array_equal(result['meta'][6:8],staged['meta'][6:8])
    finally:
        h.close()


def test_whole_request_keeps_old_replica_through_switch():
    w=pair()
    h=Engine(w,17,whole=True)
    try:
        with pytest.raises(RuntimeError,match='incomplete whole service'):
            h.run(np.eye(2,dtype=int),.01)
        old=np.array([[1,0],[1,0]])
        new=1-old
        first=h.run(old,2.)
        assert first['refs'][0,0]>0 and first['refs'][0,0]==first['refs'][1,0]
        second=h.run(new,20.,True)
        assert not second['refs'].any() and second['visits'][0].min()>0
        np.testing.assert_array_equal(second['visits'][0],second['visits'][1])
        assert not second['stats'][0,13]
    finally:
        h.close()


def pair():
    # A small test fixture with one business, two stages and two nodes.
    # Its only directed path crosses a TX port, a fibre and an RX port.
    w=make(555,1,'hybrid')
    routes=np.zeros((2,2,6),np.int32)
    routes[0,1,[0,3,4]]=1
    routes[1,0,[1,2,5]]=1
    w.update(ram=np.full(2,16.),ssd=np.full(2,48.),cpu=np.full((288,2),4.),
             bw=np.full((288,6),100.),prop=np.array([[0.,.002],[.002,0.]]),
             demand=np.zeros((96,2,1)),r=np.ones(2),s=np.full(2,4.),p=np.ones(2),
             work=np.full((2,2),.18),data=np.array([2.,0.]),inputs=np.array([.1]),
             offset=np.array([0,2],np.int32),routes=routes)
    w['demand'][0,0,0]=8.
    return w


def run(w,x,steps=(20.,)):
    h=Engine(w,17)
    try:
        for t in steps:
            rec=h.run(x,t,t==steps[-1])
        assert summary(rec,steps[-1],w)['meta']['numeric_pass']
        return rec
    finally:
        h.close()


def test_no_final_transfer_or_deployment_cost():
    w=pair()
    x=np.eye(2,dtype=int)
    a=run(w,x)
    w['data'][-1]=1.e10
    b=run(w,x)
    for k in a:
        assert np.array_equal(a[k],b[k])
    st=a['stats'][0]
    assert st[0]>0 and st[0]==st[13]==st[21]
    assert st[19]==0 and st[20]>0
    assert st[12]==pytest.approx(st[10])
    assert a['sent'][4]==pytest.approx(st[10]) and a['sent'][5]==0
    local=run(w,np.array([[1,0],[1,0]]))
    assert not local['sent'].any() and not local['stats'][0,5]
    np.testing.assert_array_equal(a['meta'][6:8],local['meta'][6:8])
    np.testing.assert_array_equal(a['stats'][:,[0,3,10,22]],local['stats'][:,[0,3,10,22]])
    assert local['stats'][0,10]>0 and local['stats'][0,12]==0


def test_switch_and_inflight():
    w=pair()
    h=Engine(w,17)
    try:
        x=np.eye(2,dtype=int)
        a=h.run(x,5)
        assert a['meta'][1]>0 and a['refs'].sum()>0
        old={k:v.copy() for k,v in a.items()}
        y=1-x
        b=h.run(y,5)
        for k in ['stats','refs','offered','traffic','seen','served','sent','visits']:
            np.testing.assert_array_equal(old[k],b[k])
        assert b['meta'][13]==2
        summary(h.run(None,20,True),20,w)
    finally:
        h.close()


def test_no_state_leak_or_clock_reset():
    w=pair()
    x=np.eye(2,dtype=int)
    a=run(w,x,(901.,))
    b=run(w,x,(.02,5.,27.,299.,600.,900.,901.))
    for k in a:
        np.testing.assert_allclose(a[k],b[k],rtol=1e-11,atol=1e-10)


def test_policy_ignores_last_output():
    w=make(2034101,1,'hybrid')
    assert not w['data'][w['offset'][1:]-1].any()
    a=choose(observation(w),common=True)
    w['data'][w['offset'][1:]-1]=1.e10
    np.testing.assert_array_equal(a,choose(observation(w),common=True))


def test_empty_switch_and_rejection():
    w=pair()
    w['demand'][:]=0
    h=Engine(w,81)
    try:
        with pytest.raises(ValueError):
            h.run(np.zeros((2,2),int),0)
        h.run(np.eye(2,dtype=int),0)
        rec=h.run(np.ones((2,2),int),900,True)
        assert rec['meta'][0]==0 and rec['meta'][13]==2
        assert not rec['stats'].any() and not rec['traffic'].any()
    finally:
        h.close()


def test_portfolio_rates_and_fixed_input():
    w=make(2034402,1,'portfolio')
    other=make(2034402,2,'portfolio')
    for k in ('cpu','bw','demand'):
        np.testing.assert_allclose(w[k],other[k][:len(w[k])],rtol=1e-12,atol=1e-12)
    np.testing.assert_allclose(w['baseline'],w['subscriptions']*w['call_hz'])
    assert w['routes'].shape[0]==w['routes'].shape[1]==len(w['ram'])
    assert not w['data'][w['offset'][1:]-1].any()
    assert np.all(w['work']>0)
    assert np.all(w['ssd']>0)
    assert np.all(w['s']+1.e-9>=w['r'])
    # A new system is independent.
    peer=make(2034403,1,'portfolio')
    assert not np.array_equal(w['xy'],peer['xy'])
    assert not np.shares_memory(w['demand'],peer['demand'])


def test_old_binding_is_protected_until_release():
    w=pair()
    w['ram'][:]=1.
    h=Engine(w,17)
    try:
        x=np.eye(2,dtype=int)
        a=h.run(x,5)
        assert a['refs'].sum()>0
        with pytest.raises(RuntimeError,match='illegal target'):
            h.run(1-x,5)
        assert np.array_equal(h.rec['target'],x)
        summary(h.run(None,20,True),20,w)
    finally:
        h.close()


def test_probe_certificate():
    from training.physical203 import at_open
    w=make(2034402,1,'portfolio')
    full,scores=at_open(w,True,2034402)
    certified,evidence=at_open(w,True,2034402,certify=True)
    assert np.array_equal(full,certified)
    assert evidence['selected']==int(np.argmin(scores))
    best=evidence['candidates'][evidence['selected']]['area_s']
    for k,c in enumerate(evidence['candidates']):
        if 'prefix_s' in c:
            assert c['area_lower_s']>best and scores[k]>min(scores)
        else:
            assert c['delay_ms']==pytest.approx(scores[k],rel=1e-12)


def test_matched_physics():
    from training.physical203 import compare_open
    w=make(2034506,1,'matched')
    old=make(2034506,1,'portfolio')
    for k in ('r','s','p','data','inputs','cpu','bw','routes','demand','subscriptions','ram','ssd'):
        np.testing.assert_array_equal(w[k],old[k])
    assert w['mat_rate'].min()==192. and 990<w['mat_rate'].max()<1010
    np.testing.assert_allclose(w['work'],w['mat_gflop'][:,None]/w['mat_rate']
        +w['scan_mib'][:,None]*2**20/(w['gbps_core']*1e9)
        +w['scalar_ms'][:,None]*.001/w['v_cpu'])
    first,info=compare_open(w,2034506,'whole_service')
    assert np.all(first==first[w['offset'][:-1]][w['biz']])
    assert np.asarray(info['by_supply']).shape==(2,6)
    for k in ('bw','cpu','demand'):
        w[k][1:]*=1.5
    again,log=compare_open(w,2034506,'whole_service')
    np.testing.assert_array_equal(first,again)
    assert info==log


def test_product_dimensions_and_scope():
    for start in (2034401,2034501):
        for seed in range(start,start+8):
            w=make(seed,1,'products')
            matched=make(seed,1,'matched')
            for key in ('cpu','bw','routes','demand','ram','ssd','mat_rate','p','gbps_core'):
                np.testing.assert_array_equal(w[key],matched[key])
            assert np.all(w['scan_mib']/1024<=w['r'])
            assert np.all(w['r']<=w['s'])
            assert np.all(w['work']>0)
            fits=np.logical_and.reduce([np.add.reduceat(w[k],w['offset'][:-1])[:,None]<=w[c]
                         for k,c in [('r','ram'),('s','ssd')]])
            assert fits.any(axis=1).all()


def test_abstract_system_feasibility_in_both_directions():
    for seed in [*range(2034401,2034409),*range(2034501,2034509)]:
        base=make(seed,1,'matched')
        for profile in ('abstract','separated'):
            w=make(seed,1,profile)
            for name in ('demand','cpu','bw','routes','prop','ram','ssd','terminals'):
                np.testing.assert_allclose(w[name],base[name],rtol=1e-14,atol=0)
            lo=w['offset'][:-1]
            ram,disk=[np.add.reduceat(w[k],lo) for k in ('r','s')]
            fit=(ram[:,None]<=w['ram'])&(disk[:,None]<=w['ssd'])
            assert fit.sum(0).min()>=2
            assert fit.any(1).all()
            assert np.all(w['s']>=w['r'])
            assert np.all(w['work']>0)
            assert np.all(w['data'][w['offset'][1:]-1]==0)
            assert np.all(w['data'][np.setdiff1d(np.arange(len(w['r'])),w['offset'][1:]-1)]>0)


def test_joint_factors_and_estimates_match_direct_path_sum():
    from simulation.joint203 import RoutedLoad, Shared
    from simulation.control203 import balanced, verify
    w=observation(make(2034401,1,'sized'))
    x=balanced(w,True)
    model=RoutedLoad(w)
    # Independent single-layout sum, including access and later stages.
    old=Shared(w)
    z=np.zeros_like(w['cpu'])
    h=np.zeros_like(w['bw'])
    for y in (x,model.improve(x,sweeps=1)):
        verify(w,y)
        cpu,bw,visits,volumes,prop=old.flows(y,z,h)
        solo,net=old.rates(z,h)
        area=(solo*visits).sum()+(volumes*net).sum()+prop.sum()
        np.testing.assert_allclose(model.state(y).sum(0),np.r_[area,cpu,bw],
                                   rtol=1.e-11,atol=1.e-11)
        assert model.score(y)<=model.score(x)+1.e-8


def test_path_price_matches_full_enumeration():
    from simulation.paths203 import best_path
    from itertools import product
    g=np.random.default_rng(42)
    for k in [2,3]:
        for _ in range(250):
            n=5
            price=g.random((k,n))
            tx=g.random((k-1,n,n))
            size=g.uniform(.1,1,(k,2,n))
            room=g.uniform(.2,2,(2,n))
            fits=lambda *ids:(sum(size[i] for i in ids)<=room).all(0)
            for i in range(k):price[i,~fits(i)]=np.inf
            f=lambda path:sum(price[i,a] for i,a in enumerate(path))+sum(tx[i,a,b] for i,(a,b) in enumerate(zip(path,path[1:])))
            feasible=lambda path:all(fits(*(i for i,a in enumerate(path) if a==j))[j] for j in set(path))
            opt=min((f(p) for p in product(range(n),repeat=k) if feasible(p)),default=np.inf)
            p=best_path(price.copy(),tx,fits)
            assert p is None and opt==np.inf or p is not None and feasible(p) and abs(f(p)-opt)<1e-9,(p,opt)
