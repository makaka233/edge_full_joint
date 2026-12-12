"""No physical GS. Verify optimization and scoring against exhaustive small cases."""
import itertools
import numpy as np
import pytest
from .design import Estimate,dp,switch_cost,legal
from .experiment import mask
from .audit import decode

@pytest.fixture(scope='module')
def pool():
    dem=np.random.default_rng(117).uniform(.001,.1,(32,10))
    obj=Estimate(dem)
    grid=obj.grow('grid')
    return [*grid.values(),obj.grow('cpu'),obj.grow('current')]


def test_size_and_location(pool):
    assert all(legal(x) and np.array_equal(x,decode(mask(x))) for x in pool)
    assert all(np.all(x.sum(1)==k) for x,k in zip(pool,[8,12,16,12]))
    assert not np.array_equal(pool[1],pool[3])
    assert np.all(pool[0]<=pool[1]) and np.all(pool[1]<=pool[2])


@pytest.mark.parametrize("old",[None,0,1,2])
def test_dp_matches_enumeration(pool,old):
    layouts=pool[:3]
    values=np.random.default_rng(581).normal(-3,.01,(4,3))
    def value(path):
        score=sum(values[i,j] for i,j in enumerate(path))
        edges=([old] if old is not None else [])+list(path)
        return score-sum(switch_cost(layouts[i],layouts[j]) for i,j in zip(edges,edges[1:]))
    path,total=dp(values,layouts,old)
    expected=max(map(value,itertools.product(range(3),repeat=4)))
    assert abs(total-expected)<1.e-11
    assert abs(value(path)-expected)<1.e-11


def test_fee_can_cancel_small_improvement(pool):
    small,big=pool[:2]
    price=switch_cost(small,big)
    assert price>0 and abs(price/4-switch_cost(big,small))<1e-12
    path,_=dp([[0,price/2]],[small,big],0)
    assert path==[0]
    path,_=dp([[0,price*2]],[small,big],0)
    assert path==[1]
