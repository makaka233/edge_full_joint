import unittest

import numpy as np

from training.diagnose174 import contrast, interventions


def _obs(n, cap, costs):
    nodes = np.zeros((n, 3))
    nodes[:, 1:] = cap
    stages = np.zeros((len(costs), 8))
    stages[:, 6:] = costs
    return {"nodes": nodes, "stages": stages}


class TestInterventions174(unittest.TestCase):
    def test_physical_dimensions_independent_cube(self):
        x = np.eye(22, 32, dtype=np.uint8)
        x[0, 22] = 1
        original = x.copy()
        costs = np.repeat([[1, 2], [3, 1], [2, 3]], [8, 8, 6], axis=0)
        obs = _obs(32, [8, 8], costs)
        arms = interventions(obs, x, 1741)
        repeat = interventions(obs, x, 1741)
        self.assertEqual(set(arms), set(repeat))
        self.assertEqual(len(arms), 13)
        for k, y in arms.items():
            np.testing.assert_array_equal(y, repeat[k])
            self.assertEqual(y.dtype, np.uint8)
            self.assertTrue((y.sum(1) > 0).all())
            self.assertTrue(((y.T @ costs) <= obs["nodes"][:, 1:]).all())
            self.assertFalse(np.shares_memory(y, x))
            if k not in ("add", "remove"):
                np.testing.assert_array_equal(y.sum(1), x.sum(1))
            if k.startswith("cube") or k == "swap":
                np.testing.assert_array_equal(y.T @ costs, x.T @ costs)
                for s in np.unique(costs, axis=0):
                    idx = np.all(costs == s, axis=1)
                    np.testing.assert_array_equal(y[idx].sum(0), x[idx].sum(0))
        for k, distance in [("add", 1), ("remove", 1), ("move", 2), ("swap", 4)]:
            self.assertEqual(int(np.sum(arms[k] != x)), distance)
        self.assertEqual(int(arms["add"].sum()), int(x.sum()) + 1)
        self.assertEqual(int(arms["remove"].sum()), int(x.sum()) - 1)
        np.testing.assert_array_equal(arms["swap"], arms["cube100"])
        diff = arms["cube111"] ^ x
        self.assertEqual(int(diff.sum()), 12)
        self.assertEqual(int(diff.any(0).sum()), 6)
        self.assertEqual(int(diff.any(1).sum()), 6)
        for i in range(8):
            expected = x.copy()
            for b in (4, 2, 1):
                if i & b:
                    expected ^= arms[f"cube{b:03b}"] ^ x
            np.testing.assert_array_equal(arms[f"cube{i:03b}"], expected)
        np.testing.assert_array_equal(original, x)

    def test_missing_arms_are_omitted(self):
        x = np.eye(2, dtype=np.uint8)
        obs = _obs(2, [2, 1], [[2, 1], [2, 1]])
        self.assertEqual(set(interventions(obs, x, 1)), {"base", "swap"})
        obs = _obs(2, [2, 2], [[2, 1], [1, 2]])
        self.assertEqual(set(interventions(obs, x, 1)), {"base"})
        with self.assertRaises(ValueError):
            interventions(obs, np.zeros_like(x), 1)
        with self.assertRaises(ValueError):
            interventions(obs, np.ones_like(x), 1)
        with self.assertRaises(ValueError):
            interventions(obs, 0.5 * x, 1)

    def test_contrast(self):
        raw = {}
        for i in range(8):
            a, b, c = map(int, f"{i:03b}")
            raw[f"cube{i:03b}"] = 70 - a + b * 2 + c * 3 - 5 * a * b + 5 * a * c + b * c
        self.assertEqual(contrast(raw), 0.)
        raw["cube111"] -= 12
        self.assertEqual(contrast(raw), -12.)
        raw["cube101"] = np.nan
        with self.assertRaises(ValueError):
            contrast(raw)
        del raw["cube101"]
        with self.assertRaises(KeyError):
            contrast(raw)


if __name__ == "__main__":
    unittest.main()
