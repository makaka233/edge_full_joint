import numpy as np
import pytest

from research.DST_5040.layout_controls import crossed_layouts


def test_locations_have_matched_stage_counts_and_expansions_keep_the_low_hosts():
    current = np.array([[1, 1, 0, 0, 0, 0], [0, 0, 1, 0, 0, 0]], dtype=bool)
    history = np.array([[0, 1, 1, 1, 1, 1], [0, 1, 1, 1, 1, 1]], dtype=bool)
    resources = np.array([[1., 2.], [2., 1.]])
    capacities = np.full((6, 2), 3.)
    arms = crossed_layouts(current, history, resources, capacities, 3)
    assert np.array_equal(arms["current_low"], current)
    assert np.array_equal(arms["history_low"].sum(1), [2, 1])
    assert np.array_equal(arms["history_high"].sum(1), [4, 4])
    assert np.array_equal(arms["current_high"].sum(1), [4, 4])
    for family in ("current", "history"):
        assert np.all(arms[family + "_low"] <= arms[family + "_high"])
    assert np.all(arms["history_high"] <= history)
    for matrix in arms.values():
        assert np.all(matrix.T @ resources <= capacities)


def test_history_can_be_feasible_while_expansion_preserving_current_is_infeasible():
    # A current stage fills node 0. The high row counts require the other stage
    # to occupy both nodes, so moving a current replica would be unavoidable.
    current = np.array([[1, 0], [0, 1]], dtype=bool)
    history = np.array([[0, 1], [1, 1]], dtype=bool)
    with pytest.raises(ValueError, match="nested resource-feasible"):
        crossed_layouts(current, history, np.ones((2, 1)), np.array([[1.], [2.]]), 4)
