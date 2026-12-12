"""Independent small-domain checks of the urban D head. No physical GS."""
from itertools import product
from unittest.mock import Mock

import numpy as np
import pytest
from scipy.optimize import OptimizeResult
import torch

from edge_d.graph_action import DELTA, FeasibleHead, gaussian_log_density


SIZES = ((1, .25), (.25, 1), (.5, .5))
CAPS = ((1, 1.75), (1.75, 1), (1.25, 1.25))


def feasible(resources=(0, 1)):
    """Enumerate directly in GiB, independently of sparse solver conventions."""
    rows = [bits for bits in product((0, 1), repeat=3) if any(bits)]
    return np.array([
        x for x in product(rows, repeat=3)
        if all(sum(x[i][j] * SIZES[i][r] for i in range(3)) <= CAPS[j][r]
               for j in range(3) for r in resources)
    ])


def test_each_feasible_matrix_has_its_own_unique_maximizer():
    head = FeasibleHead(SIZES, CAPS)
    legal = feasible()
    assert len(legal) == 40 < min(len(feasible((0,))), len(feasible((1,))))
    for x in legal:
        sol = head.solve(DELTA * (2 * x - 1))
        np.testing.assert_array_equal(sol.matrix, x)
        assert sol.matrix.dtype == np.bool_ and not sol.matrix.flags.writeable
        assert sol.objective == x.sum()


def test_optimum_including_negative_scores_ties_and_rounding():
    head = FeasibleHead(SIZES, CAPS)
    legal = feasible()
    rng = np.random.default_rng(13)
    for z in (np.zeros(head.shape), -np.ones(head.shape), np.ones(head.shape),
              np.arange(-4.5, 4).reshape(head.shape) * DELTA, *rng.normal(size=(8, 3, 3))):
        sol = head.solve(z)
        assert np.any(np.all(legal == sol.matrix, axis=(1, 2)))
        scores = (legal * np.rint(z / DELTA)).sum(axis=(1, 2))
        assert sol.objective == scores.max()
        assert sol.objective - 1e-4 <= sol.upper_bound < sol.objective + 1
        loss = (legal * z).sum(axis=(1, 2)).max() - z[sol.matrix].sum()
        assert loss <= z.size * DELTA / 2 + 1e-12
        np.testing.assert_array_equal(sol.matrix, head.solve(z).matrix)


def test_infeasible_coverage_cannot_return_partial_matrix():
    with pytest.raises(RuntimeError, match="No certified"):
        FeasibleHead([(1, 1)] * 2, [(1, 1)]).solve([[1], [1]])


@pytest.mark.parametrize("bad", [
    dict(status=1, success=False, message="time limit"),
    dict(x=None), dict(x=np.eye(3) * .999), dict(x=np.zeros(9)),
    dict(x=np.full(9, np.nan)), dict(fun=-4), dict(fun=np.nan),
    dict(mip_dual_bound=-4), dict(mip_dual_bound=-2), dict(mip_dual_bound=-np.inf),
    dict(x=np.array([[1, 0, 0], [0, 1, 0], [1, 0, 0]])),  # RAM only
    dict(x=np.array([[1, 0, 0], [0, 1, 0], [0, 1, 0]])),  # SSD only
])
def test_solver_errors_abort_without_retry(monkeypatch, bad):
    result = OptimizeResult(success=True, status=0, x=np.eye(3).ravel(), fun=-3,
                            mip_dual_bound=-3, message="")
    result.update(bad)
    solver = Mock(return_value=result)
    monkeypatch.setattr("edge_d.graph_action.optimize.milp", solver)
    with pytest.raises(RuntimeError):
        FeasibleHead(SIZES, CAPS).solve(np.full((3, 3), DELTA))
    solver.assert_called_once()


@pytest.mark.parametrize("bad", [[], [[1]], [[0, 1]], [[.3, 1]], [[1, np.inf]]])
def test_resource_table_contract(bad):
    with pytest.raises(ValueError):
        FeasibleHead(bad, CAPS)
    with pytest.raises(ValueError):
        FeasibleHead(SIZES, bad)


def test_invalid_scores_and_sampling_parameters():
    head = FeasibleHead(SIZES, CAPS)
    mean = torch.zeros(head.shape)
    for z in (np.zeros((1, 1)), np.full(head.shape, np.nan), np.full(head.shape, 2**49)):
        with pytest.raises(ValueError):
            head.solve(z)
    with pytest.raises(ValueError):
        head(mean.long())
    for sigma in (0., -1., np.nan, np.inf):
        with pytest.raises(ValueError):
            gaussian_log_density(mean, mean, sigma)


def test_score_loss_uses_detached_draw_and_full_log_density():
    head = FeasibleHead([(1, 1)], CAPS)
    mean = torch.tensor([[.125, -.5, .25]], dtype=torch.float64, requires_grad=True)
    sigma = .75
    p = head(mean, generator=torch.Generator().manual_seed(14), sigma=sigma)
    assert not p.latent.requires_grad
    reference = torch.distributions.Normal(mean.detach(), sigma).log_prob(p.latent).sum()
    torch.testing.assert_close(p.log_density, reference)
    p.score_loss(-3., -5.).backward()
    torch.testing.assert_close(mean.grad, -2 * (p.latent - mean.detach()) / sigma**2)
    with pytest.raises(ValueError):
        p.score_loss(np.inf, 0.)
    with pytest.raises(ValueError):
        head(mean).score_loss(-3., -5.)
