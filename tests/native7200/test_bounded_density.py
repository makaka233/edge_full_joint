"""V3 inference certificates, checked without a simulator or training."""
from itertools import product
import json
import math
from unittest.mock import Mock

import numpy as np
import pytest
from scipy.optimize import OptimizeResult
import torch

from edge_d.bounded_density import BoundedDensityHead
from edge_d.density_head import DensityHead
from edge_d.graph_action import DELTA


SIZES = np.array([[1., .25], [.25, 1.], [.5, .5]])
CAPS = np.array([[1., 1.75], [1.75, 1.], [1.25, 1.25]])


@pytest.mark.parametrize("gap", [.0001, .0005, .001])
def test_enumerated_maximum_inside_both_bounds(gap):
    head = BoundedDensityHead(SIZES, CAPS, gap)
    rows = [r for r in product([0,1], repeat=3) if any(r)]
    layouts = np.array(list(product(rows, repeat=3)))
    domain = layouts[(layouts.transpose(0,2,1) @ SIZES <= CAPS).all(axis=(1,2))]
    assert len(domain)==40 and domain.sum((1,2)).max() <= head.max_replicas
    rho = min(CAPS.sum(0)/(3*SIZES.sum(0)))
    margin = [.5*math.log((4-u)*rho/(u*(1-rho))) for u in range(1,4)]
    inc = np.cumsum([0, *margin])
    quantized = np.cumsum([0, *(round(a/DELTA) for a in margin)])
    rng = np.random.default_rng(20261213)
    for scores in [np.zeros((3,3)), np.full((3,3),-4.), (np.arange(9).reshape(3,3)-4.5)*DELTA,
                   *rng.standard_normal((4,3,3))]:
        sol = head.solve(scores)
        cert = head.certificate
        json.dumps(cert, allow_nan=False)
        assert cert['status']=='CERTIFIED' and cert['nodes'] is not None
        assert not sol.matrix.flags.writeable and sol.matrix.dtype==bool
        assert cert['replicas']==sol.matrix.sum()
        selected, = np.flatnonzero((domain==sol.matrix).all(axis=(1,2)))
        exact = (scores*domain).sum((1,2))+inc[domain.sum(2)].sum(1)
        integer = (np.rint(scores/DELTA)*domain).sum((1,2))+quantized[domain.sum(2)].sum(1)
        assert sol.objective==integer[selected]==cert['objective']
        assert integer.max() <= sol.upper_bound+1e-4
        assert exact.max()-exact[selected] <= cert['absolute_bound']
        assert cert['gap']==max(0.,sol.upper_bound-sol.objective)/max(1,abs(sol.objective))
        assert cert['gap']<=gap+1e-4/max(1,abs(sol.objective))
        repeat = head(torch.from_numpy(scores)).solution
        np.testing.assert_array_equal(repeat.matrix,sol.matrix)
        assert repeat.objective==sol.objective


def test_no_change_to_sampling_or_registered_tiers():
    for gap in (0., .01, -.001, float('nan')):
        with pytest.raises(ValueError):
            BoundedDensityHead(SIZES,CAPS,gap)
    head = BoundedDensityHead(SIZES,CAPS,.001)
    assert head.time_limit_s==15 and DensityHead.time_limit_s==30
    with pytest.raises(ValueError,match='Sampling'):
        head(torch.zeros((3,3)),generator=torch.Generator())


def _result(head):
    value = 3*int(head.margins[0])
    auxiliary = np.zeros((3,3))
    auxiliary[:,0]=1
    return OptimizeResult(success=True,status=0,message='mock',mip_node_count=7,
                          x=np.r_[np.eye(3).ravel(),auxiliary.ravel()],
                          fun=-value,mip_dual_bound=-value,mip_gap=0.)


@pytest.mark.parametrize('issue', ['timeout','dual','reversed','nonfinite','wrong_value',
                                 'fractional','coverage','capacity','counts','nan_aux'])
def test_reject_solver_failures_even_with_an_incumbent(monkeypatch,issue):
    head = BoundedDensityHead(SIZES,CAPS,.0001)
    result = _result(head)
    solver = Mock(return_value=result)
    monkeypatch.setattr('edge_d.bounded_density.optimize.milp',solver)
    head.solve(np.zeros((3,3)))
    assert head.certificate['status']=='CERTIFIED'
    if issue=='timeout':
        result.update(success=False,status=1,message="time limit")
    elif issue=='dual':
        result.mip_dual_bound -= abs(result.fun)*.0001+1
    elif issue=='reversed':
        result.mip_dual_bound += 1
    elif issue=='nonfinite':
        result.mip_dual_bound=np.inf
    elif issue=='wrong_value':
        result.fun += .1
    elif issue=='fractional':
        result.x[0]=.9
    elif issue=='coverage':
        result.x[0]=0
        result.x[9]=0
    elif issue=='capacity':
        result.x[8]=0
        result.x[6]=1
    elif issue=='counts':
        result.x[9]=0
    else:
        result.x[9]=np.nan
    with pytest.raises(RuntimeError):
        head.solve(np.zeros((3,3)))
    assert solver.call_count==2 and solver.call_args.kwargs['options']=={
        'time_limit':15., 'mip_rel_gap':.0001}
    assert head.certificate['status']=='FAILED' and head.certificate['absolute_bound'] is None
    json.dumps(head.certificate,allow_nan=False)
