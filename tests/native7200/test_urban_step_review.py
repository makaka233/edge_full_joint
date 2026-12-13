from itertools import product

import numpy as np
import pytest

from edge_d.density_head import DensityHead
from edge_d.graph_action import DELTA
from edge_joint.native7200.validation.urban_step_review import components, relaxed_pressure
from edge_joint.native7200.validation.urban_value_holdout import OfflineHead
from edge_joint.native7200.validation.urban_value import city_profile, resources


def test_anova_magnitude():
    delta = np.array([[2,3],[5,1]],float)
    shares = components(delta)['shares']
    assert sum(shares.values()) == pytest.approx(1)
    assert shares['common'] == pytest.approx(delta.mean()**2/np.mean(delta**2))
    assert components(np.ones((28,32)))['shares']['common']==1
    assert components(np.zeros((28,32)))['shares']['host'] is None


def test_relaxation_against_all_unconstrained_choices():
    sizes = np.array([[1.,1.],[2.,2.]])
    limits = np.array([[1.,1.],[1.,2.],[2.,2.]])
    head = DensityHead(sizes,limits)
    z = np.array([[-2.,-4.,-3.],[.5,.8,.23]])
    solution = relaxed_pressure(z,head)
    for row,count in zip(z,solution['stage_counts']):
        candidates = [tuple(mask) for mask in product([0,1],repeat=3) if any(mask)]
        best = max(candidates,key=lambda m:np.rint(row/DELTA)@m + head.prefix[sum(m)])
        assert count==sum(best)
    assert solution['ram_gib']>limits[:,0].sum()


def test_offline_head_only_extends_wall_clock(tmp_path):
    hw = city_profile()['hardware']
    live = DensityHead(*resources(hw))
    offline = OfflineHead(hw,tmp_path)
    assert live.time_limit_s==30 and offline.time_limit_s==240
    for attr in ('sizes','capacities','prefix','margins'):
        np.testing.assert_array_equal(getattr(live,attr),getattr(offline,attr))
    for a,b in zip(live.extended,offline.extended,strict=True):
        assert (a.A!=b.A).nnz==0
        np.testing.assert_array_equal(a.lb,b.lb)
        np.testing.assert_array_equal(a.ub,b.ub)
