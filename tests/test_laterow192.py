"""Synthetic H8 probability and cost algebra. No environment or checkpoint."""
import importlib.util
import itertools
from types import SimpleNamespace
import unittest

if importlib.util.find_spec("training.laterow192") is None:
    from training import laterow192_draft as a
else:
    from training import laterow192 as a
import numpy as np
import torch
from scipy.special import logsumexp


def trace_and_actor():
    n = 2
    ids = np.arange(0, 45, 2)
    d = np.zeros((23, 45, 11))
    mask = np.ones((23, 45), dtype=bool)
    mask[:-1, -1] = False
    for i in range(23):
        mask[i, ids[:i]] = False
        d[i, :2*i, 0] = np.log(2.)
        d[i, :, 3] = np.tile([9., -6.], 23)[:45]
    b = torch.zeros(45, dtype=torch.double)
    c = torch.ones((45, 11), dtype=torch.double)
    c[-1] = 0.
    x = np.zeros((22, n), dtype=np.uint8)
    x[:, 0] = 1
    tr = a.h8.AdjustedTrace(None, mask, d, ids, np.zeros(len(ids)), x, np.zeros(n))
    actor = lambda _: (b, c)
    tr.logp = tr.replay(actor)[0].numpy()
    return tr, actor


class LateRowTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_exact_all_orders(self):
        values = np.random.default_rng(14).standard_normal(32)
        result = a.decompose(values)
        contributions = np.zeros(5)
        for perm in itertools.permutations(range(5)):
            k = 0
            for j in perm:
                contributions[j] += values[k+(1 << j)]-values[k]
                k += 1 << j
        np.testing.assert_allclose([result[k] for k in a.NAMES], contributions/120)
        self.assertAlmostEqual(sum(result.values()), values[-1])

    def test_support_and_forced_row(self):
        b = np.zeros((3, 2))
        for mask in (np.array([[True, True], [False, True], [False, False]]),
                     np.array([[True, True], [False, False], [False, False]])):
            l, full = a.masses(b, np.zeros((3, 2, 11)), mask, np.zeros(3, dtype=bool))
            actual = np.where(mask, -np.log(mask.sum()), -np.inf)
            row = a.row_at_prefix(0, mask, l, full, actual)
            self.assertAlmostEqual(row["probability"], 2./mask.sum())
            self.assertAlmostEqual(row["support_averaged_logp"], -np.log(mask.any(1).sum()))
            if mask.sum() == 2:
                self.assertIsNone(row["components"])
            else:
                self.assertAlmostEqual(row["components"]["support"], np.log(2.))
                self.assertTrue(all(abs(row["components"][k]) < 1.e-14 for k in a.NAMES))

    def test_logsumexp_not_max_and_underflow(self):
        b = np.zeros((3, 2))
        mask = np.ones_like(b, bool)
        terms = np.zeros((3, 2, 11))
        terms[0, :, 3] = [1380., 190.]
        terms[1, :, 4] = [2., 1.]
        terms[2, :, 7] = 1100.
        terms[2, :, 8] = 3.
        mass, full = a.masses(b, terms, mask, np.array([False, False, True]))
        self.assertAlmostEqual(mass[-1, 0], np.log(2.))
        self.assertAlmostEqual(mass[-1, 1], np.logaddexp(1., 2.))
        self.assertAlmostEqual(mass[-1, 2], 1103.+np.log(2.))
        p = mass[-1]-logsumexp(mass[-1])
        actual = full-logsumexp(full, axis=1, keepdims=True)+p[:, None]
        row = a.row_at_prefix(0, mask, mass, full, actual)
        self.assertEqual(row["probability"], 0.)
        self.assertTrue(np.isfinite(row["logp"]))
        self.assertLess(row["components"]["covered_cpu"], -1000.)
        self.assertAlmostEqual(row["conditional_logp"][1], -1190.)

    def test_all_prefixes_with_adjusted_trace(self):
        tr, actor = trace_and_actor()
        stages = a.profiles(tr, actor, [0, 7, 21])
        self.assertEqual([len(v) for v in stages.values()], [1, 8, 22])
        for i, rows in stages.items():
            self.assertAlmostEqual(rows[0]["probability"], 1/22)
            self.assertAlmostEqual(rows[-1]["logp"]+rows[-1]["conditional_logp"][0], tr.logp[i])
        self.assertEqual(stages[0][0]["components"]["covered_cpu"], 0.)
        self.assertNotEqual(stages[7][1]["components"]["covered_cpu"], 0.)
        tr.mask[6, -1] = True
        with self.assertRaises(ValueError):
            a.profiles(tr, actor, [7])

    def test_matching_work_and_wire_exception(self):
        tr, actor = trace_and_actor()
        s = SimpleNamespace(n=2, work=np.ones((22, 2)))
        s.work[12, 0] = 3.
        tr.load[0] = 24
        f = np.zeros((8, 24))
        f[3, 4] = 10100
        area = np.zeros((1, 36))
        area[0, :3] = [1., 0., 199.]
        ep = SimpleNamespace(traces=[tr], tape=dict(rates=np.ones((1, 1, 8)), exposure=area,
                                                   frames=f, measured=np.ones((1, 2))))
        state, profiles = a.diagnose(ep, s, np.ones((8, 2)), actor)
        self.assertEqual(state["dominant"], "wire")
        self.assertTrue(state["cold"])
        self.assertEqual(len(profiles), 22)
        self.assertEqual(state["dominant_stage"], 12)
        self.assertAlmostEqual(state["stages"][12]["share"], 3./24)
        self.assertEqual(state["stages"][12]["first_1based"], 13)

    def test_array_dtypes_and_pulls(self):
        saved = dict(pulls=np.array([[0., 0.]]))
        a.check_tape(dict(pulls=[[0., 0.]]), saved)
        with self.assertRaises(ValueError):
            a.check_tape(dict(pulls=[[0, 0]]), saved)


if __name__ == "__main__":
    unittest.main()
