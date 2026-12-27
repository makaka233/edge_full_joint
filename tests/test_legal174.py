"""Independent support checks for the ordered node-set codec."""
import itertools
import unittest

import numpy as np

from agents.legal174 import Legal


def _catalog(capacity, demand):
    nodes = np.zeros((len(capacity), 3))
    stages = np.zeros((len(demand), 8))
    nodes[:, 1:] = capacity
    stages[:, 6:] = demand
    return nodes, stages


def _current_resources():
    # REBUILD110 and REBUILD111 physical inputs, independent of a training run.
    nodes = np.repeat([[24, 256], [26, 256], [32, 384], [24, 384],
                       [24, 424], [24, 640], [36, 640], [40, 640]],
                      [3, 6, 3, 4, 8, 4, 1, 3], axis=0)
    ram = [16, 8, 2, 20, 8, 2, 22, 8, 2, 16, 8, 2, 22, 8, 2, 20, 8, 2, 20, 8, 16, 8]
    ssd = [18, 232, 4, 22, 296, 4, 24, 328, 4, 18, 232, 4, 24, 328,
           4, 22, 296, 4, 22, 296, 18, 232]
    return _catalog(nodes, list(zip(ram, ssd)))


def _brute(nodes, stages):
    feasible = set()
    n = len(stages)
    for cols in itertools.product(range(1 << n), repeat=len(nodes)):
        rows = (np.asarray(cols)[:, None] >> np.arange(n)) & 1
        if np.all(rows.sum(axis=0)) and np.all(rows @ stages[:, 6:] <= nodes[:, 1:]):
            feasible.add(cols)
    return feasible


class TestLegal174(unittest.TestCase):
    def _compare(self, args):
        nodes, stages = args
        target = _brute(nodes, stages)
        for order in itertools.permutations(range(len(nodes))):
            if not target:
                with self.assertRaises(ValueError):
                    Legal(nodes, stages, order)
                continue
            legal = Legal(nodes, stages, order)
            outcomes = {}
            cols = [0] * len(nodes)

            def walk(k, covered, probability):
                if k == len(nodes):
                    self.assertNotIn(tuple(cols), outcomes)
                    outcomes[tuple(cols)] = probability
                    return
                masks, rows, valid = legal.candidates(k, covered)
                self.assertTrue(valid.any(), "reachable prefix with no continuation")
                self.assertTrue(np.array_equal(rows, (masks[:, None] >> np.arange(len(stages))) & 1))
                # Artificial finite positive weights probe normalization, not deployment quality.
                w = masks[valid] + 1
                for bits, p in zip(masks[valid], w / w.sum()):
                    cols[order[k]] = int(bits)
                    walk(k + 1, covered | int(bits), probability * p)

            walk(0, 0, 1.)
            self.assertEqual(target, set(outcomes))
            self.assertAlmostEqual(sum(outcomes.values()), 1., places=12)
            self.assertGreater(min(outcomes.values()), 0.)

    def test_all_binary_matrices_all_orders(self):
        self._compare(_catalog([(3, 2), (2, 4), (2, 4)],
                               [(1, 2), (1, 2), (3, 1), (1, 1)]))
        self._compare(_catalog([(0, 0), (1, 2), (5, 6)], [(1, 2), (1, 2), (3, 1)]))
        self._compare(_catalog([(2, 1), (2, 1)], [(2, 1), (2, 1), (2, 1)]))
        self._compare(_catalog([(2, 2)], [(1, 1), (1, 1)]))
        self._compare(_catalog([(1, 2), (2, 2)], [(0, 0), (1, 2)]))

    def test_random_catalogs(self):
        rng = np.random.default_rng(174791)
        for _ in range(12):
            self._compare(_catalog(rng.integers(1, 6, (3, 2)), rng.integers(1, 4, (3, 2))))

    def test_physical_shape_random_orders_and_replay(self):
        nodes, stages = _current_resources()
        rng = np.random.default_rng(174792)
        for _ in range(32):
            order = rng.permutation(len(nodes))
            legal = Legal(nodes, stages, order)
            self.assertEqual(legal.catalog.states, 16128)
            self.assertEqual(sum(len(t[0]) for t in legal.tables), 80242)
            covered = 0
            x = np.zeros((22, 32))
            logp = 0.
            for k, j in enumerate(order):
                masks, rows, valid = legal.candidates(k, covered)
                self.assertEqual(masks.dtype, np.int64)
                self.assertEqual(rows.dtype, np.float32)
                self.assertEqual(valid.dtype, bool)
                self.assertEqual(masks[0], 0)
                self.assertTrue(np.all(np.diff(masks) > 0))
                i = rng.choice(np.flatnonzero(valid))
                covered |= int(masks[i])
                x[:, j] = rows[i]
                logp -= np.log(valid.sum())
            self.assertTrue(np.all(x.sum(1) >= 1))
            self.assertTrue(np.all(x.T @ stages[:, 6:] <= nodes[:, 1:]))
            replay = Legal(nodes.copy(), stages.copy(), order)
            check = 0
            replay_logp = 0.
            for k, j in enumerate(order):
                bits = int(x[:, j] @ (1 << np.arange(22)))
                masks, _, valid = replay.candidates(k, check)
                i = np.searchsorted(masks, bits)
                self.assertEqual(bits, masks[i])
                self.assertTrue(valid[i])
                replay_logp -= np.log(valid.sum())
                check |= bits
            self.assertEqual(logp, replay_logp)

    def test_input_validation(self):
        args = _catalog([(2, 1), (3, 4)], [(1, 1), (2, 2)])
        with self.assertRaises(ValueError):
            Legal(*args, [0, 0])
        with self.assertRaises(ValueError):
            Legal(*args, [1])
        legal = Legal(*args, [1, 0])
        for k, mask in [(-1, 0), (0, -1), (0, 4), (2, 0)]:
            with self.assertRaises(ValueError):
                legal.candidates(k, mask)


if __name__ == "__main__":
    unittest.main()
