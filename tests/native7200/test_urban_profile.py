from itertools import product

import numpy as np
import pytest

from edge_joint.native7200.validation.environment_b_design import legal, resources
from edge_joint.native7200.validation.urban_profile import city_profile, audit_profile, options, minimize
from edge_joint.native7200.validation.urban_study import LOCKS, schedule_digest


def test_work_hierarchy_and_coverage():
    city = city_profile()
    hw = city["hardware"]
    result = audit_profile(city)
    assert len(hw["edges"]) == 52 and len(result) == 10
    assert min(r["full_hosts"] for r in result) >= 26
    assert sum(r["model"] is not None for r in result) == 8
    assert all(r["cpu_only_ms"] > r["accelerated_ms"] for r in result if r["model"] is not None)
    assert max(r["max_isolated_ms"] for r in result) < 1500
    for c in hw["services"]:
        for a,b in zip(c,c[1:]):
            assert hw["output_Mbit"][a] == hw["input_Mbit"][b]
    assert np.all(np.asarray(hw["work_by_host_CU"])>0)
    assert set(LOCKS) == {9,12}
    assert schedule_digest({"D":["x"]}) != schedule_digest({"D":["y"]})


@pytest.mark.parametrize("node",[8,24])
def test_options_include_legal_whole_and_split(node):
    city=city_profile()
    hw=city["hardware"]
    items,cap=resources(hw)
    subsets=options(city,node)
    assert () in subsets and (27,) in subsets and (26,27) in subsets
    assert all((items[list(s)].sum(0)<=cap[node]).all() for s in subsets)
    # More than one model stage can coexist when their actual storage fits.
    if node==8:
        assert (1,10) in subsets


def test_transfer_probe_neutral_packing():
    hw=city_profile()["hardware"]
    for c in hw["services"]:
        for j in range(1,len(c)):
            for u,v in ((8,0),(0,25)):
                x=np.zeros((28,32),bool)
                other=[k for k in range(28) if k not in c]
                x[other,[i for i in range(32) if i not in (u,v)][:len(other)]]=True
                x[c,[u]*j+[v]*(len(c)-j)]=True
                assert legal(x,hw)


@pytest.mark.parametrize("scale",[0.,1.,100.])
def test_adjustment_vs_exhaustive(scale):
    rng=np.random.default_rng(3)
    cost=rng.random((3,5))
    bill=scale*rng.random((5,5))
    np.fill_diagonal(bill,0)
    i, path, fixed, value=minimize(cost,bill)
    def exact(a,b,c):
        return cost[0,a]+cost[1,b]+cost[2,c]+bill[a,b]+bill[b,c]
    assert fixed==pytest.approx(exact(i,i,i))
    assert value==pytest.approx(exact(*path))
    assert value==pytest.approx(min(exact(*s) for s in product(range(5),repeat=3)))
    assert value<=fixed+1e-9
