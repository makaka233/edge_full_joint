"""Pure bookkeeping regressions. No new scenario or learning."""
import numpy as np
from simulation.wired199 import pool
from simulation.products199 import make, interfaces
from simulation.world199 import make as base

def record(n,cost,wire):
    by=np.tile(np.array([n,cost,wire,0.,wire,0.,n,n,n])/8,(8,1))
    return dict(n=n,cost=cost,wire=wire,stage_wire=wire,ingress=0.,result=0.,
                solo_wire=wire,compute=cost-wire,upload=0.,before_ready=0.,
                stable=True,numeric_pass=True,traffic=n,internal=n,sent=n,
                visited_edges=n,remote=n,forced=0.,broken=n,whole_site=0.,by_b=by)


def test_wire_gate():
    # Units are request-seconds. The two strata have different volumes and durations.
    low=record(10,2.,.3)
    high=record(20,8.,3.2)
    rows=[low,high]
    assert pool([low])['all_checks'] and pool([high])['all_checks']
    a=pool(rows)
    assert np.isclose(a['share'],.35) and np.isclose(a['wired'],3500/30)
    assert np.isclose(a['ms'],10000/30) and np.isclose(a['stage'],a['wired'])
    for wire in (.299999,.800001):
        assert not pool([record(10,2.,wire)])['wire_pass']
    for cost in (1.9999,4.0001):
        assert not pool([record(10,cost,.7)])['mean_pass']
    assert not pool([dict(low,stable=False),high])['all_checks']
    assert not pool([low,dict(high,numeric_pass=False)])['all_checks']


def test_assets_only():
    w=make(1993001,1)
    v=interfaces(1993001,1)
    u=base(1993001,1)
    for key in w:
        if key in ('r','s','ref_r','ref_s'):
            assert np.array_equal(v[key],u[key]) and not np.array_equal(w[key],u[key])
        else:
            assert np.array_equal(v[key],w[key])
