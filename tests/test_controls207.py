"""Small exact mechanism checks. No training data, historical systems or scoring."""
import unittest

import numpy as np

from simulation.control203 import verify
from simulation.controls207 import DIRECT, _prices, _shadow, choose, proposals


def observation():
    # One directed egress per site and a shared middle link.
    n = 6
    routes = np.zeros((n, n, n+1), dtype=np.int32)
    for i in range(n):
        routes[i, :, i] = routes[i, :, n] = 1
        routes[i, i, :] = 0
    work = np.array([[.04, .03, .02, .03, .04, .05],
                     [.08, .03, .04, .05, .02, .04],
                     [.05, .02, .02, .03, .03, .02],
                     [.06, .04, .03, .05, .02, .01],
                     [.02, .01, .02, .03, .04, .03],
                     [.02, .01, .03, .04, .02, .06]])
    return dict(work=work, cpu=np.ones(n), routes=routes, prop=np.zeros((n, n)),
                bw=np.full(n+1, 100.), traffic=np.zeros(n+1), link_rate=np.zeros(n+1),
                inputs=np.array([1., 2., 1.]), data=np.array([3., 2., 0., 4., 0., 0.]),
                offset=np.array([0, 3, 5, 6]), biz=np.array([0, 0, 0, 1, 1, 2]),
                r=np.array([2., 1., 1., 1., 2., 1.]), ram=np.full(n, 5.),
                s=np.array([1., 3., 2., 3., 1., 2.]), ssd=np.full(n, 7.),
                forecast=np.array([[5., 1., 0.], [1., 3., 0.]] + [[0., 0., 0.]]*4),
                pinned=np.zeros_like(work, dtype=bool), prev=None, backlog=np.zeros(n))


class Controls(unittest.TestCase):
    def test_direct_and_pinned(self):
        o = observation()
        o['pinned'][[0, 3], [2, 4]] = True
        for method in DIRECT + ('whole',):
            with self.subTest(method=method):
                x = choose(o, method, 17)
                self.assertEqual(x.dtype, np.bool_)
                verify(o, x)
                verify(o, x | o['pinned'])
                np.testing.assert_array_equal(x, choose(o, method, 17))
                if method == 'whole':
                    np.testing.assert_array_equal(x, x[o['offset'][o['biz']]])
                if method in ('cut', 'cutbalance'):
                    np.testing.assert_array_equal(x[0], x[1])
        self.assertEqual(o['pinned'].sum(), 2)

    def test_equal_counts_and_complete_actions(self):
        o = observation()
        for method in ('joint', 'portfolio', 'whole'):
            actions = list(proposals(o, method, 19, 11))
            self.assertEqual(len(actions), 11)
            for (tag, x), (again, y) in zip(actions, proposals(o, method, 19, 11)):
                verify(o, x)
                self.assertEqual(tag, again)
                np.testing.assert_array_equal(x, y)
                if method == 'whole':
                    np.testing.assert_array_equal(x, x[o['offset'][o['biz']]])
            if method == 'portfolio':
                self.assertEqual({tag.split(':')[0] for tag, _ in actions}, set(DIRECT))

    def test_shared_link_pressure_and_units(self):
        o = observation()
        # Origins 0 and 1 only. All land on 2. Only the first service
        # crosses the internal boundary 0->1 (stage index), from 2 to 3.
        x = np.zeros_like(o['work'], dtype=bool)
        x[:, 2] = True
        node, whole = _shadow(o, x, True)
        self.assertEqual(whole[-1], 6. * 1. + 4. * 2.)
        self.assertAlmostEqual(node.sum(), 6.*o['work'][:3, 2].sum()
                               + 4.*o['work'][3:5, 2].sum())
        x[1:3, 2] = False
        x[1:3, 3] = True
        node, flow = _shadow(o, x, False)
        self.assertEqual(flow[-1] - whole[-1], 6. * 3.)
        self.assertEqual(flow[2], 18.)
        before, base = _prices(o, None)
        o['traffic'][-1] = 10.
        o['link_rate'][-1] = 50.
        delay, slope = _prices(o, None)
        self.assertAlmostEqual(delay[1, 4] - before[1, 4], .1)
        self.assertAlmostEqual(slope[2, 3] - base[2, 3], .005)
        np.testing.assert_array_equal(slope.diagonal(), 0.)

    def test_no_hidden_limits_and_visible_failures(self):
        o = observation()
        o['ram'][:] = o['r'].sum()
        o['ssd'][:] = o['s'].sum()
        for method in ('whole', 'portfolio', 'joint'):
            actions = list(proposals(o, method, 41, 2))
            self.assertTrue(actions[0][1].all())
            self.assertIn('duplicate-0', actions[1][0])
            with self.assertRaises(ValueError):
                list(proposals(o, method, 41, 0))
        o['ssd'][:] = .01
        with self.assertRaises(ValueError):
            choose(o, 'resource', 41)
        with self.assertRaises(ValueError):
            list(proposals(o, 'whole', 41, 1))
