"""Independent exhaustive comparison with the physical placement constraints."""
from itertools import permutations, product
import unittest

import numpy as np

from agents.legal177 import Legal


class TestLegal177(unittest.TestCase):
    def check_all_prefixes(self, stage_cost, capacities):
        stage_cost = np.array(stage_cost, dtype=float)
        capacities = np.array(capacities, dtype=float)
        n = len(stage_cost)
        stages = np.pad(stage_cost, ((0, 0), (6, 0)))
        nodes = np.pad(capacities, ((0, 0), (1, 0)))
        model = Legal(stages, nodes)
        # Enumerate binary stage columns independently of the deployed ordering.
        bits = np.array(list(product([0, 1], repeat=n)), bool)
        choices = []
        for j, cap in enumerate(capacities):
            raw = bits[(bits @ stage_cost <= cap).all(1)]
            observed = model.options(j)
            self.assertEqual(len(raw), len(observed))
            self.assertSetEqual(set(map(tuple, raw)), set(map(tuple, observed)))
            self.assertFalse(observed.flags.writeable)
            choices.append(observed.astype(bool))
        # Compare every candidate at every suffix, even for unreachable prefixes.
        for order in permutations(range(len(capacities))):
            for k, j in enumerate(order):
                done = bits[:, None, :] | choices[j][None, :, :]
                expected = np.zeros(done.shape[:2], bool)
                for future in product(*(choices[i] for i in order[k+1:])):
                    final = done.copy()
                    for row in future:
                        final |= row
                    expected |= final.all(axis=2)
                observed = model.mask(np.array(order), k, bits)
                self.assertEqual(observed.dtype, np.bool_)
                np.testing.assert_array_equal(observed, expected)

    def test_equal_costs_keep_stage_identity(self):
        self.check_all_prefixes([(1, 2), (1, 2), (3, 1), (2, 2)],
                                [(2, 4), (4, 4), (3, 3)])

    def test_both_resource_constraints_and_zero_capacity(self):
        self.check_all_prefixes([(1, 1), (1, 3), (3, 1), (1, 1)],
                                [(4, 3), (0, 0), (3, 5)])

    def test_fractional_capacity_and_repeated_nodes(self):
        self.check_all_prefixes([(0.25, 0.5), (1, 0), (0.5, 0.25), (0, 0.5)],
                                [(1.25, 1.0), (1.25, 1.0), (1, 0.25)])

    def test_no_extension(self):
        self.check_all_prefixes([(1, 2), (1, 2), (1, 2), (1, 2)],
                                [(5, 3), (2, 2)])

    def test_large_distinct_catalog(self):
        # The fallback must distinguish the only choices that leave at most one
        # remaining stage to fit into the final node.
        costs = np.array([(r, 1) for r in range(1, 19)])
        model = Legal(costs, np.array([[18, 1], [17, 1]]))
        done = np.ones((2, len(costs)), dtype=bool)
        done[0, -2:] = False
        done[1, :2] = False
        selected = model.mask([0, 1], 0, done)
        np.testing.assert_array_equal(selected[0], model.options(0)[:, -1].astype(bool))
        np.testing.assert_array_equal(selected[1], model.options(0)[:, :2].any(axis=1))

    def test_cache_independent_of_load_and_node_permutation(self):
        nodes = np.array([[2, 3, 3], [2, 5, 8]])
        stages = np.array([[1, 1, 1], [2, 2, 1], [3, 3, 1]])
        a = Legal(stages, nodes)
        stages[:, 0] *= 10
        b = Legal(stages, nodes[::-1])
        self.assertIs(a.options(0), b.options(1))
        self.assertIs(a.options(1), b.options(0))


if __name__ == "__main__":
    unittest.main()
