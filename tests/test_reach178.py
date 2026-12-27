"""Exhaustive supersets independently characterize every admissible addition."""
import unittest

import numpy as np

from agents.reach178 import Reach


class TestReach(unittest.TestCase):
    def check_table(self, costs, caps):
        costs, caps = map(np.asarray, (costs, caps))
        space = Reach(costs, caps)
        m,n = space.shape
        layouts = ((np.arange(1 << (m*n))[:,None] >> np.arange(m*n)) & 1)
        layouts = layouts.reshape(-1,m,n).astype(np.uint8)
        under = ((layouts.transpose(0,2,1) @ costs) <= caps).all((1,2))
        targets = layouts[under & layouts.any(2).all(1)]
        for part in layouts[under]:
            containing = targets[(targets >= part).all((1,2))]
            expected = (containing > part).any(0)
            actual = space.allowed(part)
            self.assertEqual(actual.dtype,np.dtype(bool))
            if not np.array_equal(actual,expected):
                self.fail(f"prefix {part}, need {costs}, budget {caps}, "
                          f"wanted {expected}, returned {actual}")

    def test_resource_shapes(self):
        self.check_table([(5,1),(2,1),(1,5)],[(7,2),(4,5),(6,3)])
        self.check_table([(2,1),(1,2),(2,1)],[(3,3),(3,3),(2,2)])
        self.check_table([(1,2),(1,2),(2,1),(1,1)],[(2,4),(4,3)])
        self.check_table([(0,0),(0,1),(3,0)],[(0,2),(3,0),(0,0)])
        self.check_table([(1,1),(2,1),(3,1)],[(2,1),(2,6)])

    def test_shared_nodes_and_empty(self):
        self.check_table([(4,1),(1,2),(2,1)],[(7,4)])
        self.check_table([(4,1),(1,2),(2,1)],[(6,4)])
        self.check_table([(1,1)],[(3,2),(0,0)])

    def test_random_small_catalogs(self):
        rng=np.random.default_rng(178012)
        for _ in range(24):
            self.check_table(rng.integers(0,5,(3,2)),rng.integers(0,8,(3,2)))

    def test_fractional_and_narrow_capacity(self):
        self.check_table([(1.5,.25),(.25,.75),(1.5,.25)],[(1.5,3.),(1.75,1.)])
        r=Reach([(1.,1.),(2.**-56,0.)],[(1.,1.)])
        self.assertFalse(r.allowed(np.zeros((2,1),bool)).any())

    def test_reachability_and_stop(self):
        costs = np.array([[1,1],[2,1],[1,2]])
        caps = np.array([[3,2],[2,3],[4,4]])
        r=Reach(costs,caps)
        # Reach the same target in all addition orders, including an extra
        # replica before the remaining stages have any coverage.
        target = np.array([[1,1,0],[1,0,0],[0,1,1]],dtype=bool)
        indexes = np.flatnonzero(target)
        from itertools import permutations
        for sequence in permutations(indexes):
            x=np.zeros_like(target)
            for idx in sequence:
                self.assertTrue(r.allowed(x).flat[idx])
                x.flat[idx]=True
            self.assertTrue(x.any(1).all())
            self.assertTrue(r.allowed(x).any())

    def test_invalid_inputs(self):
        r=Reach([[1,1]],[[0,0]])
        for x in [np.ones((1,1)),np.zeros((2,1)),np.array([[.5]])]:
            with self.assertRaises(ValueError):
                r.allowed(x)
        with self.assertRaises(ValueError):
            Reach([[0,-1]],[[1,2]])
