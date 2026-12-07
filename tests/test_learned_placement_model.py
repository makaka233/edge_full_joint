from types import SimpleNamespace

import numpy as np
import pytest
import torch

from research.DST_PLACEMENT_LEARNING.model import (
    FEATURE_NAMES, LocationHead, Preference, fit_head, location_features,
)


def setup_opening():
    native = np.array([[True, False], [False, True]])
    sizes = np.array([[1., 2.], [2., 2.]])
    capacity = np.full((2, 2), 8.)
    world = SimpleNamespace(
        stages=np.array([[1., 2.], [3., 1.]]),
        nodes=np.array([[1.], [2.]]),
        path_seconds_per_mbit=np.array([[0., 0.15], [0.16, 0.]]),
        node_demand=lambda: np.array([[1.], [2.]]),
    )
    env = SimpleNamespace(w=world, c=SimpleNamespace(services=[[0, 1]]),
                          spec=sizes, capacity=capacity, old=np.zeros_like(native))
    return env, native


def test_zero_head_recovers_native_and_retention_uses_current_installation():
    env, native = setup_opening()
    head = LocationHead()
    before = location_features(env, native)
    np.testing.assert_array_equal(head.layout(before, native, env.spec, env.capacity), native)
    cost_index = FEATURE_NAMES.index("retained_footprint")
    assert np.all(before[:, :, cost_index] == 0)
    env.old = ~native
    after = location_features(env, native)
    np.testing.assert_array_equal(after[:, :, :cost_index], before[:, :, :cost_index])
    assert np.all(after[:, :, cost_index][env.old] > after[:, :, cost_index][native])
    np.testing.assert_array_equal(head.layout(after, native, env.spec, env.capacity), native)


def test_label_direction_changes_installed_layout_independent_of_arm_order():
    env, native = setup_opening()
    target = ~native
    features = np.zeros((*native.shape, len(FEATURE_NAMES)), dtype=np.float32)
    features[:, :, 0] = target.astype(float) - native.astype(float)
    results = []
    for left, right, l_reward, r_reward in ((native, target, -3., -1.), (target, native, -1., -3.)):
        head = LocationHead()
        fit = fit_head(head, [Preference(features, native, left, right, l_reward, r_reward)])
        assert fit["before"]["correct"] == 0 and fit["after"]["correct"] == 1
        assert fit["before"]["loss"] > fit["after"]["loss"]
        np.testing.assert_array_equal(head.layout(features, native, env.spec, env.capacity), target)
        results.append(head.weight.detach().clone())
    torch.testing.assert_close(results[0], results[1])
    inverted = LocationHead()
    fit_head(inverted, [Preference(features, native, native, target, -1., -3.)])
    np.testing.assert_array_equal(inverted.layout(features, native, env.spec, env.capacity), native)


def test_tied_or_identical_layouts_leave_weights_untouched():
    env, native = setup_opening()
    features = location_features(env, native)
    head = LocationHead()
    before = head.weight.detach().clone()
    fit = fit_head(head, [Preference(features, native, native, ~native, -1., -1.),
                          Preference(features, native, native, native, -1., -1.)])
    assert fit["informative_pairs"] == 0
    torch.testing.assert_close(before, head.weight)


def test_invalid_physical_reward_is_rejected():
    env, native = setup_opening()
    with pytest.raises(ValueError, match="rewards must be finite"):
        fit_head(LocationHead(), [Preference(location_features(env, native), native, native,
                                             ~native, float("nan"), -1.)])
