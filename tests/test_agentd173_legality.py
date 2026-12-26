"""Independent enumeration tests for the Agent-D conditional sampler."""
from itertools import permutations, product
from unittest import TestCase

import numpy as np

from agents.deployment.legality import Legality


def physical_catalog():
    """Current static stage needs and node quotas before node permutation."""
    needs = np.array([
        [16, 8, 2, 20, 8, 2, 22, 8, 2, 16, 8, 2, 22, 8, 2, 20, 8, 2, 20, 8, 16, 8],
        [18, 232, 4, 22, 296, 4, 24, 328, 4, 18, 232, 4, 24, 328, 4, 22, 296, 4,
         22, 296, 18, 232],
    ]).T
    quotas = [(3, 24, 256), (6, 26, 256), (3, 32, 384), (4, 24, 384),
              (8, 24, 424), (4, 24, 640), (1, 36, 640), (3, 40, 640)]
    caps = np.array([(r, s) for count, r, s in quotas for _ in range(count)])
    return needs, caps


def legal_matrices(needs, caps):
    m, n = len(needs), len(caps)
    for bits in product((0, 1), repeat=m*n):
        x = np.array(bits).reshape(m, n)
        if x.any(axis=1).all() and (x.T @ needs <= caps).all():
            yield bits


def all_block_orders(m, n):
    for nodes in permutations(range(n)):
        for stages in product(permutations(range(m)), repeat=n):
            yield [i*n+j for block, j in zip(stages, nodes) for i in block]


class LegalityTest(TestCase):
    def check_all_prefixes(self, needs, caps):
        """Every feasible matrix and every block order, no solver as oracle."""
        dp = Legality(needs, caps)
        valid = list(legal_matrices(needs, caps))
        self.assertTrue(valid)
        for order in all_block_orders(len(needs), len(caps)):
            allowed = {}
            for bits in valid:
                prefix = ()
                for e in order:
                    allowed[prefix] = allowed.get(prefix, 0) | (1 << bits[e])
                    prefix += (bits[e],)
            mass = 0.
            for bits in valid:
                path = tuple(bits[e] for e in order)
                matrix, replay, masks = dp.generate(None, lambda k, e, mask: bits[e], order)
                self.assertEqual(tuple(matrix.flat), bits)
                self.assertEqual(replay.tolist(), order)
                self.assertEqual(masks.tolist(), [allowed[path[:k]] for k in range(len(path))])
                probability = 1.
                for bit, mask in zip(path, masks):
                    if mask == 3:
                        probability *= .37 if bit else .63
                self.assertGreater(probability, 0.)
                mass += probability
            self.assertAlmostEqual(mass, 1., places=12)

    def test_exact_support(self):
        self.check_all_prefixes([(1, 1), (1, 1), (1, 2)], [(2, 3), (2, 2)])
        self.check_all_prefixes([(0, 2), (2, 0)], [(1, 1), (2, 2), (2, 3)])
        self.check_all_prefixes([(2, 1), (1, 2), (1, 1)], [(2, 2), (2, 3)])
        self.check_all_prefixes([(1, 1), (1, 1)], [(2, 2), (2, 2), (2, 2)])

    def test_optional_copy_before_coverage(self):
        dp = Legality([(2, 2), (2, 2)], [(2, 2)] * 3)
        target = [1, 1, 0, 0, 0, 1]
        x, _, masks = dp.generate(None, lambda k, e, m: target[e], [0, 3, 1, 4, 2, 5])
        self.assertEqual(masks[2], 3)
        self.assertEqual(x.ravel().tolist(), target)

    def test_rejects_unextendable_action_without_repair(self):
        rng = np.random.default_rng(173)
        dp = Legality([(1, 1)], [(1, 1)])
        with self.assertRaisesRegex(ValueError, "Illegal action"):
            dp.generate(rng, lambda *_: 0)
        dp = Legality([(2, 2), (2, 2)], [(3, 3)])
        with self.assertRaisesRegex(ValueError, "No physically feasible"):
            dp.generate(rng, lambda *_: self.fail("sampling an impossible domain"))
        with self.assertRaises(ValueError):
            Legality([(1.5, 1)], [(1, 1)])
        dp = Legality([(1, 1), (1, 1)], [(1, 1), (1, 1)])
        for order in ([0, 1, 2, 3], [0, 0, 1, 3], [0, 2]):
            with self.assertRaises(ValueError):
                dp.generate(rng, lambda *_: 0, order)

    def test_physical_catalog(self):
        rng = np.random.default_rng(173)
        needs, caps = physical_catalog()
        caps = rng.permutation(caps)
        dp = Legality(needs, caps)
        self.assertEqual(dp.state_count, 16128)
        for _ in range(32):
            order = dp.sample_order(rng)
            coins = rng.integers(2, size=len(order))
            def decide(k, e, mask):
                self.assertEqual(e, order[k])
                return coins[k] if mask == 3 else int(mask == 2)
            x, _, masks = dp.generate(rng, decide, order)
            self.assertTrue(x.any(axis=1).all())
            self.assertTrue((x.T @ needs <= caps).all())
            self.assertTrue(np.isin(masks, [1, 2, 3]).all())
            replay, _, replay_masks = dp.generate(None, lambda k, e, _: x.flat[e], order)
            np.testing.assert_array_equal(replay, x)
            np.testing.assert_array_equal(replay_masks, masks)
