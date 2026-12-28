"""Structural tests of the REBUILD181 DLL. No requests or deployments executed."""
from collections import Counter
from heapq import heappop, heappush
import os
from pathlib import Path
import unittest

import numpy as np

from training.flow181 import ALL, CPU, NETWORK, World, engine


SEEDS = (181071, 181072, 181073, 181074, 181075, 181076, 181077, 181078)


def distances(graph, weighted):
    """Independent Dijkstra over physical endpoints, ignoring the route table."""
    d = np.full((32, 32), np.inf)
    for start in range(32):
        d[start, start] = 0.
        queue = [(0., start)]
        while queue:
            cost, u = heappop(queue)
            if cost > d[start, u]:
                continue
            for v, capacity in graph[u]:
                new = cost + (1./capacity if weighted else 1.)
                if new < d[start, v]:
                    d[start, v] = new
                    heappush(queue, (new, v))
    return d


class Structure181(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        override = os.environ.get("AGENTD181_TEST_DLL")
        cls.dll = Path(override).resolve(strict=True) if override else engine()

    def inspect(self, seed, mode):
        with World(self.dll, seed, 3, mode=mode) as world:
            s = world.observe()
            self.assertEqual(s["t"], 0)
            self.assertFalse(s["valid"].any())
            self.assertFalse(s["history"].any())
            self.assertEqual(world.fingerprint()[1:], (0, 0, 0))
            return s

    def test_original_and_mode_isolation(self):
        for seed in SEEDS[:2]:
            with self.subTest(seed=seed), World(self.dll, seed, 3, mode=0) as world:
                base = world.observe()
                np.testing.assert_array_equal(base["routes"], world._sim.routes)
                np.testing.assert_array_equal(base["links"], world._sim.catalog.links)
                full = self.inspect(seed, ALL)
                self.assertFalse(np.array_equal(base["routes"], full["routes"]))
                self.assertFalse(np.array_equal(base["links"][:, :2], full["links"][:, :2]))
                np.testing.assert_array_equal(base["links"][:, 2], full["links"][:, 2])
                ratio = full["nodes"][:, 0] / base["nodes"][:, 0]
                self.assertTrue(np.all((ratio >= .55 - 1.e-12) & (ratio <= 1.)))
                self.assertLess(ratio.min(), 1.)
                # No arrivals at t=0. The demand bit must not change the
                # resource frame or the graph. Check every combination.
                for mode in range(8):
                    actual = self.inspect(seed, mode)
                    for key in ("links", "routes"):
                        np.testing.assert_array_equal(actual[key], (full if mode & NETWORK else base)[key])
                    np.testing.assert_array_equal(actual["nodes"][:, 0],
                                                  (full if mode & CPU else base)["nodes"][:, 0])
                    np.testing.assert_array_equal(actual["nodes"][:, 1:], base["nodes"][:, 1:])
                    for key in ("stages", "alpha", "beta"):
                        np.testing.assert_array_equal(actual[key], base[key])

    def test_fork_and_concurrent_world_isolation(self):
        with World(self.dll, SEEDS[0], 3) as live:
            original = live.observe()
            with World(self.dll, SEEDS[1], 3) as other, live.fork(periods=1) as child:
                self.assertNotEqual(live.network_digest, other.network_digest)
                self.assertEqual(live.network_digest, child.network_digest)
                current = child.observe()
                for key, value in original.items():
                    np.testing.assert_array_equal(current[key], value)
                current["routes"].fill(0)
                np.testing.assert_array_equal(child.observe()["routes"], original["routes"])
                np.testing.assert_array_equal(live.observe()["routes"], original["routes"])

    def test_graph_and_minimum_transmission_cost(self):
        signatures = set()
        for seed in SEEDS:
            with self.subTest(seed=seed):
                s = self.inspect(seed, ALL)
                links, routes = s["links"], s["routes"]
                self.assertEqual(links.shape, (104, 3))
                self.assertEqual(routes.shape, (32, 32, 104))
                self.assertTrue(np.isfinite(links).all())
                self.assertTrue(np.isin(routes, [0, 1]).all())
                np.testing.assert_array_equal(links[::2], links[1::2][:, [1, 0, 2]])
                self.assertEqual(Counter(links[:, 2]), {2000.: 64, 4000.: 32, 8000.: 8})
                endpoints = links[:, :2].astype(int)
                np.testing.assert_array_equal(endpoints, links[:, :2])
                self.assertTrue(((endpoints >= 0) & (endpoints < 32)).all())
                self.assertEqual(len({tuple(sorted(pair)) for pair in endpoints}), 52)
                graph = [[] for _ in range(32)]
                for (u, v), cap in zip(endpoints, links[:, 2]):
                    self.assertNotEqual(u, v)
                    graph[u].append((v, cap))
                self.assertEqual(Counter(map(len, graph)), {3: 24, 4: 8})
                local = [u//8 for u, v in endpoints[::2] if u//8 == v//8]
                self.assertEqual(Counter(local), {i: 11 for i in range(4)})
                hops = distances(graph, False)
                self.assertLessEqual(hops.max(), 6)
                signatures.add(tuple(np.bincount(hops.astype(int).ravel())))
                # Check conservation of unit flow for each ordered pair.
                # Positive costs plus Dijkstra equality exclude extra cycles.
                incidence = np.eye(32)[endpoints[:, 0]] - np.eye(32)[endpoints[:, 1]]
                target = np.eye(32)[:, None, :] - np.eye(32)[None, :, :]
                np.testing.assert_array_equal(routes @ incidence, target)
                costs = (routes / links[:, 2]).sum(axis=2)
                np.testing.assert_allclose(costs, distances(graph, True), rtol=1.e-12, atol=1.e-15)
        # A relabeling preserves the all-pairs unweighted distance histogram.
        self.assertGreater(len(signatures), 1)

    def test_physical_feasibility_without_advancing_clock(self):
        for seed in SEEDS:
            for mode in (0, ALL):
                with self.subTest(seed=seed, mode=mode), World(self.dll, seed, 3, mode) as world:
                    s = world.observe()
                    layout = np.zeros((22, 32), dtype=np.uint8)
                    # Independent feasibility witness solely for validation.
                    # Every host can fit any one RAM requirement. Match the
                    # largest disk reservations to the largest capacities.
                    stages = np.argsort(-s["stages"][:, 7])
                    hosts = np.argsort(-s["nodes"][:, 2])[:22]
                    layout[stages, hosts] = 1
                    self.assertTrue((layout.T @ s["stages"][:, 6:8] <= s["nodes"][:, 1:3]).all())
                    native = world._sim.native
                    before = world.fingerprint()
                    native.validate_layout(layout)
                    layout[0] = 0
                    with self.assertRaises(RuntimeError):
                        native.validate_layout(layout)
                    with self.assertRaises(RuntimeError):
                        native.validate_layout(np.ones_like(layout))
                    self.assertEqual(before, world.fingerprint())
                    self.assertEqual(native.report().time, 0.)
