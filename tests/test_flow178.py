"""Independent checks of the REBUILD178 simulator boundary."""

import unittest

import numpy as np

from training.flow178 import World, engine


def _test_matrix(s, seed):
    """Randomized physical fixture. No learned decision maker is imported."""
    rng = np.random.default_rng(seed)
    matrix = np.zeros((22, 32), np.uint8)
    stock = s["nodes"][:, 1:].copy()
    sizes = s["stages"][:, 6:8]
    available = np.ones(32, bool)
    for i in np.argsort(-sizes[:, 0]):
        j = rng.choice(np.flatnonzero(available & (stock >= sizes[i]).all(axis=1)))
        available[j] = False
        matrix[i, j] = 1
        stock[j] -= sizes[i]
    for k in rng.permutation(matrix.size):
        i, j = divmod(k, 32)
        if not matrix[i, j] and (stock[j] >= sizes[i]).all():
            matrix[i, j] = 1
            stock[j] -= sizes[i]
    return matrix


class FlowTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dll = engine()

    def test_invalid_layout_never_advances(self):
        with World(self.dll, 178099, 2) as world:
            start = world.fingerprint()
            for value in [0, 1, .5]:
                with self.assertRaises(ValueError):
                    world.step(np.full((22, 32), value))
            self.assertEqual(start, world.fingerprint())
            self.assertEqual(world.observe()["t"], 0)

    def test_copy_branches_and_natural_settlement(self):
        with World(self.dll, 178098, 2) as world:
            original = world.observe()
            matrix = _test_matrix(original, 17802)
            original["routes"][:] = 0
            self.assertTrue(world.observe()["routes"].any())
            first = world.step(matrix)
            self.assertFalse(first["done"])
            obs = world.observe()
            self.assertEqual(obs["valid"].sum(), 8)
            self.assertEqual(obs["t"], 1)
            np.testing.assert_array_equal(matrix, obs["previous"])
            inputs = world.fingerprint()
            with world.fork() as branch:
                self.assertEqual(inputs, branch.fingerprint())
                for key, value in branch.observe().items():
                    np.testing.assert_array_equal(value, obs[key])
                other = _test_matrix(obs, 17803)
                reference = branch.step(other)
                self.assertEqual(world.fingerprint(), inputs)
                second = world.step(other)
                self.assertEqual(branch.fingerprint(), world.fingerprint())
            for key in reference:
                np.testing.assert_array_equal(reference[key], second[key])
            self.assertTrue(second["done"])
            self.assertEqual(second["pending"], 0)
            self.assertEqual(second["arrived"], second["completed"])
            self.assertAlmostEqual(first["cost"] + second["cost"], second["delay"],
                                   delta=1.e-7 * second["delay"])
            self.assertAlmostEqual(second["boundary_dwell"].sum() + second["tail"],
                                   second["cost"], delta=1.e-7 * second["cost"])
            with self.assertRaises(RuntimeError):
                world.step(other)
