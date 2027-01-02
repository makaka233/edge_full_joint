"""Mechanism tests for non-learning proposals. No physical trials or training."""
import unittest

import numpy as np

from simulation.control203 import verify
from simulation.controls207 import DIRECT, choose, proposals as legacy
from simulation.layout208 import _Plan, proposals


def fixture():
    n = 7
    routes = np.zeros((n, n, n+1), dtype=np.int32)
    for i in range(n):
        routes[i, :, i] = routes[i, :, n] = 1
        routes[i, i] = 0
    work = np.array([[.015, .19, .25, .22, .23, .18, .22],
                     [.20, .01, .18, .26, .24, .17, .18],
                     [.01, .18, .22, .21, .19, .24, .22],
                     [.05, .14, .06, .12, .07, .09, .11],
                     [.06, .12, .09, .08, .12, .08, .07],
                     [.05, .07, .04, .08, .11, .08, .03]])
    return dict(work=work, cpu=np.ones(n), routes=routes, prop=np.zeros((n, n)),
                bw=np.full(n+1, 1000.), traffic=np.zeros(n+1), link_rate=np.zeros(n+1),
                inputs=np.array([.01, .1, .1]), data=np.array([1., 2., 0., 4., 0., 0.]),
                offset=np.array([0, 3, 5, 6]), biz=np.array([0, 0, 0, 1, 1, 2]),
                r=np.array([1., 1., 1., 2., 2., 1.]), ram=np.full(n, 4.),
                s=np.array([1., 1., 1., 1., 2., 1.]), ssd=np.full(n, 4.),
                forecast=np.array([[4., 2., 0.], [2., 3., 0.]] + [[0., 0., 0.]]*(n-2)),
                pinned=np.zeros_like(work, bool), prev=None, backlog=np.zeros(n))


def first_path(o):
    p = _Plan(o, False, wire=1., opening=.05)
    p.resident = p.pin.copy()
    p.free_r, p.free_s = o['ram'].copy(), o['ssd'].copy()
    return p._path(0, 1., o['forecast'][:, 0]/6., False)


class Layout(unittest.TestCase):
    def test_subchains_respond_to_shared_link_and_combined_resource_fit(self):
        o = fixture()
        path = first_path(o)
        self.assertEqual([j for _, _, j in path], [0, 1, 0])
        o['link_rate'][-1] = 5000.  # Only the common hop is congested.
        self.assertEqual(len(first_path(o)), 1)
        o['link_rate'][-1] = 0.
        o['ssd'][0] = 1.
        self.assertLessEqual(sum(k-i for i, k, j in first_path(o) if j == 0), 1)

    def test_budgets_coverage_and_common_strong_candidates(self):
        o = fixture()
        o['pinned'][0, 0] = True
        base = [x for _, x in legacy(o, 'whole', 12, 7)]
        for method in ('portfolio', 'joint', 'whole'):
            with self.subTest(method=method):
                actions = list(proposals(o, method, 12, 12))
                self.assertEqual(len(actions), 12)
                for tag, x in actions:
                    self.assertEqual(x.dtype, np.bool_)
                    verify(o, x)
                    verify(o, x | o['pinned'])
                    if method == 'whole':
                        np.testing.assert_array_equal(x, x[o['offset'][o['biz']]])
                if method == 'whole':
                    for i, prev in zip([0, 1, 3, 5, 7, 9, 11], base):
                        np.testing.assert_array_equal(actions[i][1], prev)
                else:
                    np.testing.assert_array_equal(actions[0][1], choose(o, 'colocate', 12))
                    np.testing.assert_array_equal(actions[1][1], choose(o, 'cut', 12))
                    if method == 'portfolio':
                        self.assertTrue(set(DIRECT).issubset({t.split(':')[0] for t, _ in actions}))
                        np.testing.assert_array_equal(actions[2][1], base[1])
                    else:
                        for i in range(2):
                            self.assertTrue((actions[i+2][1] | ~actions[i][1]).all())
                        self.assertTrue(any((x[0] != x[1]).any() for _, x in actions[2:]))

    def test_keyed_prefix_and_no_future_inputs(self):
        o = fixture()
        a = list(proposals(o, 'joint', 8, 9))
        o['future'] = object()
        b = list(proposals(o, 'joint', 8, 12))
        for (tag, x), (again, y) in zip(a, b):
            self.assertEqual(tag, again)
            np.testing.assert_array_equal(x, y)

    def test_residual_fill_and_visible_failures(self):
        o = fixture()
        o['ram'][:] = o['r'].sum()
        o['ssd'][:] = o['s'].sum()
        for method in ('whole', 'portfolio', 'joint'):
            for i, (tag, x) in enumerate(proposals(o, method, 4, 12)):
                self.assertTrue(x.all())
                if i:
                    self.assertIn('duplicate-0', tag)
            with self.assertRaises(ValueError):
                list(proposals(o, method, 4, 0))
        o['ssd'][:] = .1
        with self.assertRaises(ValueError):
            list(proposals(o, 'joint', 4, 1))
