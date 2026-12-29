import pytest
from research.REBUILD192.dispatch_bounds import area_floor


def test_latest_possible_arrival_and_tail():
    # 1000 units all arriving at the very end. Even with full use
    # of the first 900 the remainder is 100 job-equivalents.
    area,tail=area_floor([1000],[2.],2.)
    assert area==0 and tail==5000
    assert area_floor([800],[2.],2.)==(0.,0.)


def test_shared_clock_and_recovery():
    area,tail=area_floor([2000,0],[1.,1.],1.)
    assert area==180000 and tail==20000
    assert area_floor([2000,0],[1.,2.],1.)==(0.,0.)


@pytest.mark.parametrize("arrivals,rate,w", [([1,2],[1],1),([1],[0],1),([-1],[1],1),([1],[1],0)])
def test_physical_input(arrivals,rate,w):
    with pytest.raises(ArithmeticError):
        area_floor(arrivals,rate,w)
