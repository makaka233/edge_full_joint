"""Small finite-domain proofs for the joint density objective. No physical GS."""
from itertools import product
from math import log

import numpy as np
import pytest
import torch

from edge_d.density_head import DensityHead
from edge_d.graph_action import DELTA, FeasibleHead


SIZES = np.array([[1., .25], [.25, 1.], [.5, .5]])
CAPS = np.array([[1., 1.75], [1.75, 1.], [1.25, 1.25]])


def _domain(sizes, caps):
    """Enumerate all binary layouts, without using the MILP variables."""
    rows = [r for r in product((0, 1), repeat=len(caps)) if any(r)]
    choices = np.array(list(product(rows, repeat=len(sizes))))
    usage = choices.transpose(0, 2, 1) @ sizes
    return choices[(usage <= caps).all(axis=(1, 2))]


def _increments(sizes, caps):
    n = len(caps)
    rho = min(sum(caps[:, r]) / (n * sum(sizes[:, r])) for r in range(2))
    # Round each marginal before summing, including the mandatory first copy.
    odds = rho / (1 - rho)
    return rho, [round(log(odds * (n-u+1) / u) / (2 * DELTA)) for u in range(1, n+1)]


@pytest.mark.parametrize("sizes,caps", [
    (SIZES, CAPS),
    (np.ones((3, 2)), np.tile([1., 1.5], (4, 1))),  # RAM is limiting
    (np.ones((3, 2)), np.tile([1.75, 1.25], (4, 1))),  # SSD is limiting
])
def test_joint_score_matches_exhaustive_integer_optimum(sizes, caps):
    head = DensityHead(sizes, caps)
    rho, inc = _increments(sizes, caps)
    assert head.rho == pytest.approx(rho)
    choices = _domain(sizes, caps)
    bonus = np.cumsum([0, *inc])[choices.sum(2)].sum(1)
    rng = np.random.default_rng(20261213)
    half_grid = (np.arange(np.prod(head.shape)).reshape(head.shape) - 4.5) * DELTA
    for z in (np.zeros(head.shape), half_grid, -np.ones(head.shape),
              np.ones(head.shape), *rng.normal(size=(5, *head.shape))):
        k = np.rint(z / DELTA).astype(np.int64)
        values = (choices * k).sum((1, 2)) + bonus
        sol = head.solve(z)
        assert sol.objective == values.max()
        assert sol.objective - 1e-4 <= sol.upper_bound < sol.objective + 1
        assert np.any(np.all(choices[values == values.max()] == sol.matrix, axis=(1, 2)))


def test_every_legal_action_remains_reachable_including_all_copy_counts():
    # One host can hold both stages, the other two can hold either one.
    sizes = np.array([[.25, .5], [1., .75]])
    caps = np.array([[1., .75], [1.25, 1.25], [1., .75]])
    head = DensityHead(sizes, caps)
    choices = _domain(sizes, caps)
    _, inc = _increments(sizes, caps)
    strength = 2 * max(map(abs, inc)) + 10
    for x in choices:
        # One different bit loses more than any one marginal can recover.
        sol = head.solve(DELTA * strength * (2*x - 1))
        np.testing.assert_array_equal(sol.matrix, x)
    for i in range(len(sizes)):
        assert set(choices[:, i].sum(1)) == set(range(1, len(caps)+1))


def test_host_score_differences_survive_at_fixed_stage_counts():
    head = DensityHead(SIZES, CAPS)
    x, y = np.eye(3, dtype=int), np.roll(np.eye(3, dtype=int), 1, axis=1)
    k = np.diag([13, 17, -7])
    # Expose each optimizer with the same large constant per selected bit.
    # Its contribution and the count term cancel in the paired difference.
    shift = 4 * round(1 / DELTA)
    first, second = (head.solve(DELTA * (k + shift*(2*a-1))) for a in (x, y))
    np.testing.assert_array_equal(first.matrix, x)
    np.testing.assert_array_equal(second.matrix, y)
    assert first.objective - second.objective == np.sum(k * (x-y))


def test_on_policy_draw_and_score_gradient_do_not_depend_on_the_output_prior():
    z = torch.linspace(-.65, .9, 9, dtype=torch.float64).reshape(3, 3).requires_grad_()
    sigma = .5
    head = DensityHead(SIZES, CAPS)
    a, b = [h(z, generator=torch.Generator().manual_seed(17), sigma=sigma)
            for h in (head, FeasibleHead(SIZES, CAPS))]
    torch.testing.assert_close(a.latent, b.latent, atol=0, rtol=0)
    torch.testing.assert_close(a.log_density, b.log_density)
    assert not a.latent.requires_grad
    # Same fixed realized return and pre-action baseline for this derivative.
    grad = torch.autograd.grad(a.score_loss(-4., -3.), z)[0]
    torch.testing.assert_close(grad, (a.latent - z.detach()) / sigma**2)


def test_fixed_hardware_and_current_scores_are_sufficient_for_replay():
    sizes, caps = SIZES.copy(), CAPS.copy()
    head = DensityHead(sizes, caps)
    z = np.random.default_rng(13).normal(size=head.shape)
    original = head.solve(z)
    # Later inputs cannot alter the recorded resource table or a replayed call.
    caps[:] *= 2
    sizes[:] *= 3
    head.solve(-z)
    replay = head.solve(z)
    np.testing.assert_array_equal(original.matrix, replay.matrix)
    assert original.objective == replay.objective
    assert head.rho == pytest.approx(_increments(SIZES, CAPS)[0])
