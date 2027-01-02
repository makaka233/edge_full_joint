"""Exact diagnostic LPs on two nodes. No trial scores or deployment search."""
import json
import unittest

import numpy as np

from simulation.capacity207 import capacity


def world(offset=(0, 2)):
    b = len(offset)-1
    stages = offset[-1]
    demand = np.zeros((2, 2, b))
    demand[:, 0] = 1.
    routes = np.zeros((2, 2, 6), np.int32)
    routes[0, 1, [0, 3, 4]] = 1
    routes[1, 0, [1, 2, 5]] = 1
    return dict(cpu=np.ones((6, 2)), bw=np.full((6, 6), 100.),
                demand=demand, scale=np.ones_like(demand), routes=routes,
                offset=np.array(offset), inputs=np.ones(b), data=np.full(stages, 2.),
                r=np.ones(stages), s=np.ones(stages), ram=np.full(2, 6.), ssd=np.full(2, 6.),
                work=np.full((stages, 2), .1))


class Fluid(unittest.TestCase):
    def test_forced_split_and_both_path_directions(self):
        w = world()
        w['work'] = np.array([[.1, .2], [.3, .4]])
        x = np.array([[0, 1], [1, 0]], bool)
        d = capacity(w, x, 300)
        json.dumps(d, allow_nan=False)
        self.assertEqual(d['arcs'], 2)
        self.assertAlmostEqual(d['peak_ratio'], .3)
        self.assertAlmostEqual(d['peak_dual'], .3)
        self.assertAlmostEqual(d['solo_ms'], 530.)
        self.assertAlmostEqual(d['safe_solo_ms'], 451.)
        w['bw'][:, 5] = 2.5
        self.assertAlmostEqual(capacity(w, x, 300)['peak_ratio'], .8)
        with self.assertRaises(ValueError):
            capacity(w, x, 300, whole=True)

    def test_shared_nic_and_link_overload(self):
        w = world((0, 1, 2))
        w['inputs'][:] = 5.
        x = np.array([[0, 1], [0, 1]], bool)
        for edge in (0, 3, 4):
            w['bw'][:] = 100.
            w['bw'][:, edge] = 4.
            d = capacity(w, x, 100.)
            self.assertAlmostEqual(d['peak_ratio'], 2.5)
            self.assertAlmostEqual(d['network_peak'], 2.5)
            self.assertIsNone(d['solo_ms'])
            self.assertIsNone(d['solo_dual_ms'])

    def test_whole_cannot_mix_stages(self):
        w = world()
        w['work'] = np.array([[.2, .8], [.8, .2]])
        x = np.ones((2, 2), bool)
        split = capacity(w, x, 300.)
        whole = capacity(w, x, 300., whole=True)
        self.assertAlmostEqual(split['peak_ratio'], .2)
        self.assertAlmostEqual(whole['peak_ratio'], .5)
        self.assertAlmostEqual(split['solo_ms'], 420.)
        self.assertAlmostEqual(whole['solo_ms'], 1000.)

    def test_joint_demand_and_size_integration_partial_frame(self):
        w = world((0, 1))
        w['work'][:] = .5
        w['demand'][1, 0] = 3.
        w['scale'][0] = .5
        w['scale'][1] = 2.
        w['cpu'][3] = 2.
        w['cpu'][4:] = 10.  # Future frames cannot improve the bound.
        x = np.array([[1, 0]], bool)
        d = capacity(w, x, 1000.)
        self.assertAlmostEqual(d['expected_requests'], 1200.)
        self.assertAlmostEqual(d['expected_mass'], 1050.)
        self.assertAlmostEqual(d['peak_ratio'], .5*1050./1100.)
        self.assertAlmostEqual(d['solo_dual_ms'], 218.75)

    def test_capacity_constraint_binds_delay_optimum(self):
        w = world((0, 1))
        w['work'][0] = [.75, 1.5]
        w['demand'][:, 0] = 1.5
        d = capacity(w, np.ones((1, 2), bool), 300.)
        self.assertAlmostEqual(d['peak_ratio'], .75)
        # The fastest site can take only 4/3 of 1.5 requests/s.
        self.assertAlmostEqual(d['solo_ms'], (1.+1.51/6.)/1.5*1000)
        self.assertLess(d['peak_residual'], 1e-7)
        self.assertLess(d['solo_residual'], 1e-7)

    def test_input_contract(self):
        w = world()
        with self.assertRaises(ValueError):
            capacity(w, np.zeros((2, 2), bool), 300.)
        for end in (0., 1801.):
            with self.assertRaises(ValueError):
                capacity(w, np.ones((2, 2), bool), end)
        w['demand'][:] = 0.
        with self.assertRaises(ValueError):
            capacity(w, np.ones((2, 2), bool), 300.)
