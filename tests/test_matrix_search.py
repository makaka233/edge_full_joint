from itertools import pairwise, product
from types import SimpleNamespace

import numpy as np

from research.DST_ARCHITECTURE_AUDIT.matrix_search import (
    best_swap,
    optimize_matrix,
    service_tables,
)


def test_all_host_swap_scores_and_complete_search_against_exhaustive_paths():
    cost = np.array(
        [
            [0.0, 0.04, 0.12, 0.06],
            [0.04, 0.0, 0.08, 0.08],
            [0.12, 0.08, 0.0, 0.03],
            [0.06, 0.08, 0.03, 0.0],
        ]
    )
    cpu = np.array([1.0, 1.4, 2.0, 2.2])
    sizes = np.ones((3, 2))
    cap = np.ones((4, 2)) * 3
    stats = np.array([[0.15, 1.0], [0.4, 0.8], [0.1, 2.0]])
    demand = np.array([[0.4], [0.1], [0.3], [0.2]])
    chain = [0, 1, 2]
    world = SimpleNamespace(
        path_seconds_per_mbit=cost, stages=stats, nodes=cpu[:, None], node_demand=lambda: demand
    )
    env = SimpleNamespace(w=world, c=SimpleNamespace(services=[chain]), spec=sizes, capacity=cap)
    initial = np.array([[1, 1, 0, 0], [1, 0, 0, 0], [1, 0, 1, 0]], bool)
    steps = stats[:, 1, None, None] * cost[None, :, :] + stats[:, 0, None, None] / cpu[None, None, :]

    def exhaustive(layout):
        paths = list(product(*[np.flatnonzero(row) for row in layout]))
        return sum(
            demand[i, 0]
            * min(
                sum(steps[k, x, y] for k, (x, y) in enumerate(zip((i, *path[:-1]), path)))
                for path in paths
            )
            for i in range(len(cpu))
        )

    def all_gains(layout):
        before = exhaustive(layout)
        gains = []
        for k, row in enumerate(layout):
            for src in np.flatnonzero(row):
                for dst in np.flatnonzero(~row):
                    changed = layout.copy()
                    changed[k, [src, dst]] = False, True
                    if (changed.T @ sizes <= cap).all():
                        gains.append(before - exhaustive(changed))
        return gains

    tables = [service_tables(chain, initial, steps)]
    _, gain, n = best_swap(initial, sizes, cap, np.ones((4, 4), bool), demand, [chain], tables)
    np.testing.assert_allclose(gain, max(all_gains(initial)))
    assert n == len(all_gains(initial))
    final, audit = optimize_matrix(env, initial)
    np.testing.assert_array_equal(initial.sum(1), final.sum(1))
    np.testing.assert_allclose(exhaustive(final), audit["proxy_final_seconds"])
    assert audit["moves"] and max(all_gains(final)) <= 1e-12


def test_decoder_bound_matches_brute_force_affine_rankings():
    from research.DST_ARCHITECTURE_AUDIT.decoder_certificate import support_lower_bound

    x = np.array([[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [1.0, 0.0, 3.0, 2.0, 6.0, 5.0, 4.0]])
    y = np.array([[0.8, 0.3, 1.2, -0.4, 0.5, -0.9, 1.3], [-0.7, 1.7, 0.3, 0.5, -0.8, 2.0, 0.1]])
    m = np.array([[1, 1, 1, 0, 0, 1, 0], [0, 1, 0, 1, 0, 1, 0]], bool)
    data = {
        "locality": x,
        "logistic_field": y,
        "sizes": np.ones((2, 2)),
        "capacities": np.ones((7, 2)) * 5.0,
    }
    expected = []
    for k in range(len(m)):
        included = np.flatnonzero(m[k])
        absent = np.flatnonzero(~m[k])
        # Exhaustive line-order regions for independent per-stage affine slopes.
        cuts = sorted({(y[k, b] - y[k, a]) / (x[k, a] - x[k, b]) for a in range(7) for b in range(a)})
        points = [cuts[0] - 20, *cuts, *[(a + b) / 2 for a, b in pairwise(cuts)], cuts[-1] + 20]
        explained = max(
            sum((y[k] + p * x[k])[included] >= max((y[k] + p * x[k])[absent]) - 1e-8) for p in points
        )
        expected.append(len(included) - explained)
    assert support_lower_bound(m, data)["mandatory_by_stage"] == expected
