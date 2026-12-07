from types import SimpleNamespace

import numpy as np
import pytest

from research.DST_ZERO_FRONTIER.physical_bound import pair_penalties, paths


def test_collision_is_capped_by_cheapest_alternative_and_requests_are_disjoint():
    jobs = {0: [(0., .4, .02, 0), (.1, .5, .2, 1)],
            1: [(0., .4, .4, 1), (.15, .45, .3, 2)]}
    edges = pair_penalties(jobs, 3)
    assert len(edges) == 1
    assert edges[0][:2] == (1, 2)
    assert edges[0][2] == pytest.approx(.25, abs=2e-8)
    assert pair_penalties({0:jobs[0]}, 2)[0][2] == pytest.approx(.02,abs=2e-8)
    assert not pair_penalties({0:[(0., .5, .2, 0), (0., .1, .2, 0), (.5, .9, .1, 1)]},2)


def test_chain_cpu_interval_and_bypass_match_enumerated_routes():
    world=SimpleNamespace(c=SimpleNamespace(n=2,services=[[0,1]]),
                          nodes=np.array([[3.],[1.]]),stages=np.array([[.12,1.],[.09,1.]]),
                          path_seconds_per_mbit=np.array([[0.,.2],[.2,0.]]))
    table=paths(world,np.ones((2,2),dtype=bool))
    for a in (0,1):
        chains=sorted((world.path_seconds_per_mbit[a,i] + .12/world.nodes[i,0]
                       + world.path_seconds_per_mbit[i,j] + .09/world.nodes[j,0], (i,j))
                      for i in (0,1) for j in (0,1))
        cheapest, (i,j)=chains[0]
        assert len(table[0,a])==2
        for k,(host,offset,duration,bypass) in enumerate(table[0,a]):
            assert host == (i,j)[k]
            alternative=min(cost for cost,route in chains if route[k]!=host)
            assert bypass==pytest.approx(alternative-cheapest)
            assert offset==pytest.approx(world.path_seconds_per_mbit[a,i]+(0 if k==0 else .12/world.nodes[i,0]+world.path_seconds_per_mbit[i,j]))
            assert duration==pytest.approx(world.stages[k,0]/world.nodes[host,0])


def test_shared_cpu_srpt_and_bypass_certificates():
    from research.DST_ZERO_FRONTIER.group_bound import minimum_total_wait, group_penalty, tighten
    trio = [(2.,3.,9.,i) for i in range(3)]
    assert minimum_total_wait(trio) == pytest.approx(3.)
    assert group_penalty(trio) == pytest.approx(3.,abs=2e-8)
    trio[-1] = (2.,3.,.3,2)
    assert group_penalty(trio) == pytest.approx(1.3,abs=2e-8)
    # Preempt the long first job at 0.2 to finish the short job immediately.
    assert minimum_total_wait([(0.,1.,9.,0),(.2,.3,9.,1)]) == pytest.approx(.1)
    assert tighten({0:trio},[(0,1,1.-1e-8)]) == {(0,1,2):pytest.approx(1.3,abs=2e-8)}
