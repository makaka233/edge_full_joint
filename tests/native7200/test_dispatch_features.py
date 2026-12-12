"""Paired observation fingerprints and direct layout/pressure checks."""
import hashlib
import json
import numpy as np
import pytest

from edge_joint.native7200.native_bridge import LIB, Runner
from edge_joint.native7200.formal_observation import CPU, INPUT, PATHS, SERVICES, WORK
from edge_joint.native7200.deployment_resources import legal, project_legal


def observe(dims):
    rng = np.random.default_rng(511)
    # All ten services, including switches with unfinished work.
    rows = [dict(arrival=i/48.,id=i,user=i,access=int(rng.integers(32)),service=i%10)
            for i in range(288)]
    seen = []
    def choose(rid, now, stage, obs, mask):
        x = np.ctypeslib.as_array(obs,shape=(32*dims,)).reshape(32,dims).copy()
        hosts = np.ctypeslib.as_array(mask,shape=(32,)).copy()
        seen.append((stage,x,hosts))
        return int(np.flatnonzero(hosts)[rid%int(hosts.sum())])
    following = {a:b for chain in SERVICES for a,b in zip(chain,chain[1:])}
    r = Runner(choose=choose,done=lambda *_:None)
    sha = hashlib.sha256()
    segments = []
    try:
        LIB.fast_use_callback24(r.handle,int(dims==24))
        r.arrivals(rows)
        for index,until in enumerate([2.,4.,8.]):
            if index!=1:
                scores = rng.random((28,32))
                layout = project_legal(scores>.65,scores)
                assert legal(layout)
                r.set_layout(layout)
            rates = rng.random(28)*(index+1)
            r.set_stage_work_rates(rates)
            pressure = rates/(layout@CPU)
            by_node = layout.T@pressure
            r.advance(until)
            if index<2:
                assert r.active()>0
            assert seen
            segments.append(len(seen))
            for stage,x,hosts in seen:
                sha.update(x.tobytes())
                sha.update(hosts.tobytes())
                np.testing.assert_array_equal(hosts,layout[stage])
                if stage in following:
                    nxt = following[stage]
                    dist = PATHS[:,layout[nxt]]*INPUT[nxt]
                    np.testing.assert_array_equal(x[:,12],layout[nxt])
                    np.testing.assert_array_equal(x[:,13],dist.min(1).astype('f'))
                    best = (dist+WORK[nxt]/CPU[layout[nxt]]).min(1)
                    np.testing.assert_array_equal(x[:,14],best.astype('f'))
                    if dims==24:
                        assert (x[:,22]>=np.log1p(best).astype('f')-1e-7).all()
                else:
                    assert not x[:,12:16].any()
                    if dims==24:
                        assert not x[:,22].any()
                if dims==24:
                    np.testing.assert_array_equal(x[:,20],np.log1p(by_node).astype('f'))
                    np.testing.assert_array_equal(x[:,21],np.full(32,np.log1p(pressure[stage]),'f'))
            seen.clear()
        assert r.verify()['code']==0 and r.active()==0
        return dict(dims=dims,segments=segments,sha256=sha.hexdigest(),account=r.macro(0))
    finally:
        r.close()


@pytest.mark.parametrize('dims',[16,24])
def test_dispatch_features(dims):
    print(json.dumps(observe(dims)))
