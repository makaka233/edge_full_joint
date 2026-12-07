from itertools import product

import numpy as np
import pytest

from research.DST_ARCHITECTURE_AUDIT.score_projection import placement_quotas, project_scores


def test_conflicting_ram_ssd_assignments_use_optimal_feasible_projection():
    # Host 0 is preferred by every stage; uncoordinated top-1 overloads RAM and SSD.
    scores = np.array([[10., 0.], [8., 1.], [9., 2.], [3., 1.]])
    sizes = np.array([[2., 1.], [2., 1.], [1., 2.], [1., 2.]])
    capacity = np.full((2, 2), 3.)
    quotas = np.ones((4, 1), dtype=int)
    result = project_scores(scores, quotas, sizes, capacity)
    assert (result.top_k_classes, result.milp_classes) == (0, 1)
    feasible_scores = []
    for choices in product(range(2), repeat=4):
        layout = np.eye(2, dtype=bool)[list(choices)]
        if np.all(layout.T @ sizes <= capacity):
            feasible_scores.append(scores[layout].sum())
    assert max(feasible_scores) == scores[result.layout].sum() == 21.
    np.testing.assert_array_equal(result.layout.T @ sizes, capacity)
    np.testing.assert_array_equal(placement_quotas(result.layout, capacity), quotas)


def test_feasible_binary_target_unique_and_impossible_quotas_rejected():
    capacities = np.array([[2., 2.], [2., 2.], [1., 1.]])
    sizes = np.ones((2, 2))
    target = np.array([[0, 1, 1], [1, 1, 0]], dtype=bool)
    quotas = placement_quotas(target, capacities)
    p = project_scores(target.astype(float), quotas, sizes, capacities)
    np.testing.assert_array_equal(p.layout, target)
    assert (p.top_k_classes, p.milp_classes) == (2, 0)
    with pytest.raises(ValueError, match="no feasible assignment"):
        project_scores(np.ones((2, 1)), np.ones((2, 1), int), sizes, capacities[2:])
