import numpy as np
import torch

from research.DST_PLACEMENT_LEARNING.model import FEATURE_NAMES, LocationHead
from research.DST_PLACEMENT_LEARNING.refit import MeasuredOpening, PROTOCOL, fit_structured


def competing_hosts():
    native, measured_best, initially_emitted = np.eye(3, dtype=bool)[:, None, :]
    features = np.zeros((*native.shape, len(FEATURE_NAMES)))
    features[0, :, 0] = [0., 1.5, 3.]
    features[0, :, 1] = [0., 1.5, 0.]
    return MeasuredOpening(features, native, np.ones((1, 2)), np.ones((3, 2)),
                           [(native, -2.), (measured_best, -1.), (initially_emitted, -3.)])


def test_refit_learns_from_costly_emitted_placement_and_preserves_projection():
    ctx = competing_hosts()
    head = LocationHead()
    with torch.no_grad():
        head.weight[0] = 1.
    def emit():
        return head.layout(ctx.features, ctx.native, ctx.sizes, ctx.capacities)
    np.testing.assert_array_equal(emit(), ctx.arms[-1][0])
    result = fit_structured(head, [ctx])
    assert result["updates"] == PROTOCOL["updates"] and result["informative_pairs"] == 3
    assert result["hinge_openings"] == 1
    assert result["before"]["total"] > result["after"]["total"]
    assert result["after"]["structured"] >= -1e-10
    np.testing.assert_array_equal(emit(), ctx.arms[1][0])


def test_cold_start_and_equal_rewards_preserve_native_exactly():
    ctx = competing_hosts()
    ctx.arms = [(layout, 0.) for layout, _ in ctx.arms]
    head = LocationHead()
    result = fit_structured(head, [ctx])
    assert result["updates"] == 0 and result["informative_pairs"] == 0
    torch.testing.assert_close(head.weight, torch.zeros_like(head.weight))
    np.testing.assert_array_equal(head.layout(ctx.features, ctx.native, ctx.sizes, ctx.capacities), ctx.native)


def test_tied_leading_layouts_do_not_supply_structural_target():
    ctx = competing_hosts()
    ctx.arms[-1] = (ctx.arms[-1][0], -1.)
    result = fit_structured(LocationHead(), [ctx])
    assert result["hinge_openings"] == 0 and result["informative_pairs"] == 2
    assert result["before"]["structured"] == 0. and result["after"]["structured"] == 0.
