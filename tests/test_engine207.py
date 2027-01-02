"""Small deterministic regression fixtures. Build with python -m simulation.build207."""
from contextlib import closing

import numpy as np
import pytest

from simulation.build207 import LIB
from simulation.physical205 import Engine, META, summary


def fixture():
    # Line topology 0--1--2 with independent ports and directional links.
    routes=np.zeros((3,3,10),np.int32)
    for a in range(3):
        for b in range(3):
            if a==b:
                continue
            routes[a,b,[a,b+3]]=1
            start=6 if b>a else 8
            routes[a,b,start+min(a,b):start+max(a,b)]=1
    return dict(ram=np.full(3,2.),ssd=np.full(3,2.),r=np.ones(2),s=np.ones(2),
                cpu=np.array([[1.,.8,.9],[.7,.9,.8],[.9,.8,.85]]),
                bw=np.full((3,10),12.),routes=routes,prop=.0001*(routes[:,:,6:].sum(2)),
                demand=np.array([[[9.],[0.],[0.]]]),scale=np.ones((1,3,1)),
                inputs=np.array([.05]),data=np.array([.24,0.]),work=np.full((2,3),.04),
                offset=np.array([0,2],np.int32))


ALL=np.ones((2,3),np.int32)
SPLIT=np.array([[0,0,1],[0,1,0]],np.int32)


def test_requests_and_segmented_clock():
    w=fixture()
    with closing(Engine(w,19,LIB,record=True)) as engine:
        assert engine.requests().shape==(0,16)
        engine.run(SPLIT,1.72)
        prefix=engine.requests()
        engine.run(None,300.)
        result=engine.run(None,301.,True)
        rows=engine.requests()
        score=summary(result,301.,w)
        with pytest.raises(RuntimeError):
            engine.run(None,301.)
    with pytest.raises(RuntimeError):
        engine.requests()
    with closing(Engine(w,19,LIB,record=True)) as engine:
        engine.run(SPLIT,301.,True)
        np.testing.assert_array_equal(rows,engine.requests())
    np.testing.assert_array_equal(rows[:len(prefix)],prefix)
    np.testing.assert_array_equal(np.sort(rows[:,0]),np.arange(score['all_requests']))
    np.testing.assert_allclose(rows[:,7]-rows[:,2],rows[:,3:7].sum(1),atol=1.e-12)
    assert np.all(rows[:,7]-rows[:,2]>=rows[:,8]-1.e-12)
    assert (rows[:,9:14]==[2,1,-1,-1,-1]).all()
    assert (rows[:,14]==0).all() and (rows[:,15]>0).all()
    assert (rows[:,3:7]>0).all()
    assert score['meta']['numeric_pass']
    # Each remote stage emits a transport finish and a propagation finish.
    # Per arrival there is also upload, two CPU completions and arrival itself.
    assert score['meta']['physical_events']==8*len(rows)+2
    assert score['meta']['cpu_solves']>=score['meta']['stages_choices']==2*len(rows)
    assert score['meta']['dispatch_s']==score['meta']['cpu_solve_s']==score['meta']['wire_solve_s']==0
    assert score['delay_ms']==pytest.approx(1000*(rows[:,7]-rows[:,2]).mean())
    # Two physical hops for ingress, one for the stage boundary.
    assert result['sent'][6:].sum()==pytest.approx(2*result['stats'][0,6]+result['stats'][0,12])


def test_dispatch_observes_every_legal_node_and_reproduces_fixed_policy():
    w=fixture()
    history=[]

    def choose(stage,nodes,state):
        history.append(stage)
        np.testing.assert_array_equal(nodes,[0,1,2])
        assert state.shape==(3,10) and np.isfinite(state).all()
        np.testing.assert_allclose(state[:,0],state[:,1:4].sum(1))
        return nodes[state[:,0].argmin()]

    with closing(Engine(w,9,LIB,dispatch=choose,record=True)) as engine:
        callback=engine.run(ALL,3.,True)
        rows=engine.requests()
    with closing(Engine(w,9,LIB)) as engine:
        fixed=engine.run(ALL,3.,True)
        with pytest.raises(RuntimeError):
            engine.requests()
    for key in callback:
        np.testing.assert_array_equal(callback[key],fixed[key])
    assert history.count(0)==history.count(1)==len(rows)>0


def test_whole_binding_and_identical_upload():
    w=fixture()
    calls=[]

    def remote(stage,nodes,state):
        calls.append(stage)
        return nodes[-1]

    with closing(Engine(w,83,LIB,whole=True,dispatch=remote,record=True,profile=True)) as engine:
        with pytest.raises(RuntimeError,match='incomplete whole'):
            engine.run(SPLIT,1.)
        engine.run(ALL,1.5)
        result=engine.run(np.array([[0,1,0],[0,1,0]]),3.,True)
        whole=engine.requests()
    np.testing.assert_array_equal(result['visits'][0],result['visits'][1])
    assert (whole[:,9]==whole[:,10]).all()
    assert result['meta'][META.index('stages_choices')]==len(whole)
    assert (result['meta'][25:28]>0).all()
    assert calls==[0]*len(whole)
    assert not whole[:,6].any()
    with closing(Engine(w,83,LIB,record=True)) as engine:
        engine.run(SPLIT,3.,True)
        split=engine.requests()
    np.testing.assert_array_equal(whole[whole[:,0].argsort(),:4],split[split[:,0].argsort(),:4])
    np.testing.assert_array_equal(whole[whole[:,0].argsort(),8],split[split[:,0].argsort(),8])
    assert (split[:,6]>0).all()


def test_pinned_capacity_and_redeployment():
    w=fixture()
    w['ram'][:]=1.
    w['work'][:]=.4
    with closing(Engine(w,31,LIB,record=True)) as engine:
        with pytest.raises(ValueError,match='initial deployment'):
            engine.run(None,1.)
        boundary=engine.run(SPLIT,1.)
        assert boundary['refs'][0,2]>0
        with pytest.raises(RuntimeError,match='illegal target'):
            engine.run(SPLIT[::-1],1.1)
        result=engine.run(np.eye(2,3,dtype=np.int32),2.,True)
        assert result['visits'][0,2] and result['visits'][0,0]
        assert summary(result,2.,w)['meta']['deployments']==2
        assert (engine.requests()[:,7]>2.).any()


def test_fail_closed_on_dispatch_error():
    w=fixture()
    with closing(Engine(w,16,LIB,dispatch=lambda *_:0)) as engine:
        with pytest.raises(RuntimeError,match='unavailable replica'):
            engine.run(SPLIT,3.)
        with pytest.raises(RuntimeError,match='closed'):
            engine.run(SPLIT,3.)

    def fail(*_):
        raise LookupError('policy failed')

    with closing(Engine(w,16,LIB,dispatch=fail)) as engine:
        with pytest.raises(LookupError,match='policy failed'):
            engine.run(ALL,3.)


def test_certificate_rejection():
    w=fixture()
    with closing(Engine(w,9,LIB)) as engine:
        result=engine.run(SPLIT,2.,True)
    result['meta'][META.index('max_gap')]=1.01e-7
    with pytest.raises(ValueError,match='duality gap'):
        summary(result,2.,w)


def test_offline_floor_excludes_infeasible_empty_hosts_and_uses_future_peak():
    w=fixture()
    w['work'][:,1:]=.0001
    w['ram'][1]=.1
    w['ssd'][2]=.1
    w['cpu'][:,0]=[.5,1.,.75]
    w['demand'][0,0,0]=.03
    x=np.array([[1,0,0],[1,0,0]])
    with closing(Engine(w,8,LIB,record=True)) as engine:
        engine.run(x,200.,True)
        rows=engine.requests()
    assert len(rows)>0
    # No competing requests in this fixture. Node 0 has only half its peak.
    np.testing.assert_allclose(rows[:,8],rows[:,3]+rows[:,5]/2,atol=1.e-12)
