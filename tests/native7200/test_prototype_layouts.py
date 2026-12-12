"""No physics. Use an artificial work table, never a prior scheduling trace."""
import json
from hashlib import sha256

import numpy as np
import pytest

from edge_joint.native7200.validation.city_profile import profile
from edge_joint.native7200.validation.environment_b_design import fees, legal, resources
from edge_joint.native7200.validation.prototype_layouts import WHOLE_SHA, static_layouts, exchange


@pytest.fixture(scope="module")
def case():
    h = profile()["hardware"]
    nominal = np.asarray(h.pop("work_CU"))
    rho = (np.arange(28)[:, None]+np.arange(32)) % 4
    h["work_by_host_CU"] = (nominal[:,None]*(1+rho/10)).tolist()
    return h, static_layouts(h)


def test_controlled_nonuniform(case):
    hw, arms = case
    size, _ = resources(hw)
    base, changed = arms["whole5"], arms["uneven"]
    assert sha256(base).hexdigest() == WHOLE_SHA
    assert legal(changed,hw) and (changed.sum(1) != 5).any()
    assert base.sum() == changed.sum() == 140
    assert np.array_equal(base.T @ size, changed.T @ size)
    assert fees(base,base,hw)[0] == fees(changed,changed,hw)[0]
    assert 0 < (base != changed).sum() <= 16
    assert np.array_equal(static_layouts(hw)["uneven"],changed)


def _observed(hw, base):
    prev = np.zeros(50, dtype=[("service","i4"), ("ap","i4")])
    hosts = np.zeros((50,3), dtype="u1")
    for i,s in enumerate(hw["services"]):
        sl = slice(5*i,5*i+5)
        prev["service"][sl] = i
        prev["ap"][sl] = (3*i+np.arange(5)) % 32
        hosts[sl,:len(s)] = (np.flatnonzero(base[s[0]])+1)[:,None]
    return prev, hosts


def test_simultaneous_exchange(case):
    hw, arms = case
    base = arms["whole5"]
    prev, hosts = _observed(hw,base)
    busy = np.linspace(.01,.8,32)
    x, info = exchange(hw,base,prev,hosts,busy)
    assert legal(x,hw) and (x != base).sum() == 4
    assert (x.sum(1) == 5).all() and np.array_equal(x.sum(0),base.sum(0))
    assert sha256(base).hexdigest() == WHOLE_SHA
    json.dumps(info, allow_nan=False)
    m1, m2 = info["moves"]
    assert m1["src"] == m2["dst"] and m1["dst"] == m2["src"]
    assert m1["service"] != m2["service"]
    for m in (m1,m2):
        k,u,v = m["stage"],m["src"],m["dst"]
        assert base[k,u] and x[k,v] and m["count"] == 1
        assert m["new_idle_s"] == hw["work_by_host_CU"][k][v]/hw["cpu_CU_s"][v]
    assert info["proxy_delta_ms"] == pytest.approx(
        1000*(info["proxy_cpu_delta_s"]+info["proxy_wire_delta_s"])/len(prev))
    assert exchange(hw,base,prev[::-1],hosts[::-1],busy)[1] == info


def test_bad_inputs(case):
    hw, arms = case
    base = arms["whole5"]
    prev, hosts = _observed(hw,base)
    hosts[0,1] = 0
    with pytest.raises(ValueError,match="complete"):
        exchange(hw,base,prev,hosts,np.zeros(32))
    with pytest.raises(ValueError,match="work table"):
        static_layouts(dict(hw,work_by_host_CU=np.zeros((28,32))))
