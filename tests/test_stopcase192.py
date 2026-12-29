"""Offline arithmetic and synthetic prefixes only. No World is created."""
import importlib.util
import unittest

if importlib.util.find_spec("training.stopcase192") is None:
    from training import stopcase192_draft as sc
else:
    from training import stopcase192 as sc
import numpy as np
import torch


def synthetic(stop_available):
    n = 3
    first = sc.I*n
    dim = 22*n
    b = torch.zeros(dim+1, dtype=torch.float64)
    c = torch.ones(dim+1, 11, dtype=torch.float64)
    mask = np.zeros((3, dim+1), dtype=bool)
    mask[0, first] = True
    mask[1, [0, first+1, first+2]] = True
    mask[2, -1] = True
    mask[2, first+2] = stop_available
    dyn = np.zeros((3, dim+1, 11))
    dyn[1:, first+1, 3] = .5
    dyn[1:, first+2, 6] = 1.5
    tr = sc.agent.Trace(None, mask, dyn, np.array([first, 0, dim]), np.zeros(3),
                        np.zeros((22, n)), np.zeros(n))
    return tr, lambda _: (b, c)


class StopCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_latest_and_components(self):
        tr, net = synthetic(True)
        info = sc.probe(tr, net)
        self.assertEqual(info["prefix"], 2)
        self.assertTrue(info["can_stop"])
        one, two = info["sequence"]
        m = np.exp(.5)+np.exp(1.5)
        self.assertAlmostEqual(one["row_p"], m/(m+1))
        self.assertAlmostEqual(one["site_p"].sum(), 1.)
        self.assertAlmostEqual(two["stop_p"], 1./(1+np.exp(1.5)))
        self.assertAlmostEqual(two["logp_if_continue"], 0.)
        for entry in (one, two):
            for term in ("logmass", "logp"):
                d = entry[term]
                self.assertAlmostEqual(d["base"]+d["cpu"]+d["wire"], d["full"])

    def test_fallback_and_no_site(self):
        tr, net = synthetic(False)
        info = sc.probe(tr, net)
        self.assertEqual(info["prefix"], 1)
        self.assertFalse(info["can_stop"])
        self.assertEqual(info["sequence"][-1]["row_p"], 0.)
        tr.mask[1, sc.I*3:(sc.I+1)*3] = False
        self.assertIsNone(sc.probe(tr, net)["prefix"])

    def test_conditioning_keeps_entire_legal_support(self):
        tr, _ = synthetic(True)
        for j in (1, 2):
            mask = tr.mask[j]
            a, b, c = [sc.restrict(mask, 3, m) for m in "ABC"]
            np.testing.assert_array_equal(a, mask)
            np.testing.assert_array_equal(a[:-1], b[:-1])
            self.assertFalse(b[-1])
            np.testing.assert_array_equal(np.flatnonzero(c), np.flatnonzero(a & (np.arange(len(a))//3 == sc.I)))
            if j == 1:
                np.testing.assert_array_equal(a, b)
            else:
                np.testing.assert_array_equal(b, c)
        with self.assertRaises(ValueError):
            sc.restrict(tr.mask[1], 3, "X")

    def test_account_existing_backlog_and_drain(self):
        f = np.zeros((96, 24))
        f[:, 0:2] = 5
        f[15, 1] -= 3
        f[-1, 1] += 3
        f[15:-1, 23] = 3
        f[15:, 4] = 3
        f[:, 3] = 10.
        f[-1, 3] = 17.
        x = f[:, 3].reshape(12, 8).sum(1)[:, None]
        report = sc.account(f, x, 967.)
        self.assertEqual(report["prior_live"], 3)
        self.assertEqual(report["prior_area"], 160.)
        self.assertEqual(report["suffix"]["area"], 807.)
        self.assertEqual(report["later"]["area"], 727.)
        self.assertAlmostEqual(report["day_s"], 967./480)
        f[-1, 23] = 1
        with self.assertRaises(ValueError):
            sc.account(f, x, 967.)

    def test_single_stage_capacity_bound(self):
        x = np.zeros((22, 3))
        work = np.ones((22, 3))
        x[sc.I, 1] = 1
        supply = np.array([2., 1.5, 3.])
        sizes = np.array([1., .5, 1., 1.])
        self.assertEqual(sc.lower(x, work, supply, sizes)["at_least_unfinished"], 2)
        x[sc.I, 0] = 1
        self.assertEqual(sc.lower(x, work, supply, sizes)["at_least_unfinished"], 0)


if __name__ == "__main__":
    unittest.main()
