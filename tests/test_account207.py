"""A hand-counted three-site trace. No scored systems or fitted settings."""
import json
import unittest
from unittest.mock import patch

import numpy as np

from simulation.account207 import audit
from simulation.physical205 import STATS, META


def case():
    # 0 -- 1 -- 2. NICs are resources but not backbone hops.
    edges = np.array([[0, 1], [1, 2], [1, 0], [2, 1]])
    routes = np.zeros((3, 3, 10), np.int32)
    for i, j in zip(*np.where(~np.eye(3, dtype=bool))):
        routes[i, j, i] = routes[i, j, 3+j] = 1
        if i < j:
            routes[i, j, 6+i:6+j] = 1
        else:
            routes[i, j, 8+j:8+i] = 1
    x = np.array([[0, 0, 1], [0, 1, 0], [0, 1, 0]], dtype=bool)
    w = dict(ram=np.full(3, 10.), ssd=np.full(3, 30.), r=np.array([4., 4., 1.]),
             s=np.array([8., 8., 1.]), edge=edges, routes=routes, prop=np.zeros((3, 3)),
             cpu=np.ones((3, 3)), bw=np.full((3, 10), 100.), inputs=np.array([.5, .1]),
             work=np.full((3, 3), .1), offset=np.array([0, 2, 3]), biz=np.array([0, 0, 1]),
             data=np.array([2., 0., 0.]), names=np.array(['heavy', 'light']))
    # Request 0 ingress: 0->2, internal: 2->1. Request 1 local and finishes first.
    raw = np.array([[1, 1, .2, .02, 0., .1, 0., .32, .12, 1, -1, -1, -1, -1, 1, 1],
                    [0, 0, .1, .1, .005, .2, .02, .425, .3, 2, 1, -1, -1, -1, 0, 1]])
    st = np.zeros((2, len(STATS)))
    for name, values in dict(arrivals=[1, 1], done=[1, 1], time=[.325, .12],
                             upload=[.1, .02], cpu=[.2, .1], ingress=[.005, 0.],
                             middle=[.02, 0.], uplink_mib=[.5, .1], ingress_mib=[.5, 0.],
                             logical_mib=[2., 0.], remote_mib=[2., 0.], remote_count=[1, 0],
                             transfers=[2, 0], work=[.2, .1]).items():
        st[:, STATS.index(name)] = values
    meta = np.zeros(32)
    meta[META.index('time')] = .425
    meta[META.index('deployments')] = 1
    rec = dict(meta=meta, stats=st, visits=x.astype(float), target=x.copy(),
               seen=np.array([[1, 0], [0, 1], [0, 0]]), refs=np.zeros_like(x),
               traffic=.5*routes[0, 2] + 2.*routes[2, 1], offered=np.array([0., .2, .1]))
    return w, x, rec, raw, .3


class Account(unittest.TestCase):
    def test_exact_counts_weights_and_tail(self):
        a = audit(*case())
        json.dumps(a, allow_nan=False)
        self.assertAlmostEqual(a['floor_ms'], 210.)
        self.assertAlmostEqual(a['flow']['remote_mib_hops'], 2.)
        self.assertAlmostEqual(a['flow']['ingress_mib_hops'], 1.)
        self.assertAlmostEqual(a['flow']['mib_hops'], 3.)
        self.assertEqual(a['light']['services'], ['light'])
        self.assertAlmostEqual(a['light']['share']['stages'], 1/3)
        self.assertAlmostEqual(a['light']['share']['delay'], .12/.445)
        self.assertAlmostEqual(a['load']['cpu']['max_pressure'], .2/.3)
        self.assertAlmostEqual(a['load']['cpu']['max_busy'], .2/.425)
        self.assertAlmostEqual(a['last_deployment']['request_weighted_complete_sites'], .5)

    def test_arrival_digest_is_independent_of_completion_and_chunk_size(self):
        w, x, rec, raw, end = case()
        a = audit(w, x, rec, raw, end)
        with patch('simulation.account207._BLOCK', 1):
            b = audit(w, x, rec, raw[::-1], end)
        self.assertEqual(a['tape'], b['tape'])
        self.assertEqual(a['request_audit']['floor_sha256'], b['request_audit']['floor_sha256'])

    def test_corrupt_request_rejected(self):
        for column, bad in [(0, 0), (1, 9), (2, .32), (3, .019), (7, .5), (8, .5),
                            (9, 1.1), (10, 1), (14, 2), (15, 5)]:
            with self.subTest(column=column):
                args = case()
                args[3][0, column] = bad
                with self.assertRaises(ValueError):
                    audit(*args)

    def test_routes_and_actual_whole_binding(self):
        w, x, rec, raw, end = case()
        rec['traffic'][7] += .1
        with self.assertRaisesRegex(ValueError, 'per-link'):
            audit(w, x, rec, raw, end)
        w, x, rec, raw, end = case()
        w['routes'][0, 2, 7] = 0
        with self.assertRaisesRegex(ValueError, 'path'):
            audit(w, x, rec, raw, end)
        w, x, rec, raw, end = case()
        x[0, 1] = x[1, 2] = True
        rec['target'] = x
        with self.assertRaisesRegex(ValueError, 'changed site'):
            audit(w, x, rec, raw, end, whole=True)

    def test_earlier_placements_are_not_the_last_target(self):
        w, x, rec, raw, end = case()
        x[0, 2], x[0, 0] = False, True
        rec['target'] = x
        with self.assertRaisesRegex(ValueError, 'static target'):
            audit(w, x, rec, raw, end)
        rec['meta'][META.index('deployments')] = 2
        audit(w, x, rec, raw, end)
