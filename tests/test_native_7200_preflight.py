from time import perf_counter
import pytest
from research.MULTISCALE.native_7200_preflight import periodic_budget_check
from edge_joint.multiscale.exact_stream import PhysicalBudgetExceeded

def test_budget_accepts_boundary():
    t=perf_counter()
    assert periodic_budget_check(started=t,now=3600.,events=0,active=0,
      max_wall_seconds=3600.,max_active=10,max_events_total=100)<3600

def test_budget_rejects_walltime():
    with pytest.raises(PhysicalBudgetExceeded,match='wall-clock'):
        periodic_budget_check(started=perf_counter()-3,now=123.,events=1,active=1,
          max_wall_seconds=1.,max_active=10,max_events_total=100)

def test_budget_rejects_events_and_backlog():
    x=dict(started=perf_counter(),now=123.,max_wall_seconds=60.,max_active=2,max_events_total=3)
    with pytest.raises(PhysicalBudgetExceeded): periodic_budget_check(**x,events=4,active=0)
    with pytest.raises(PhysicalBudgetExceeded): periodic_budget_check(**x,events=0,active=3)
