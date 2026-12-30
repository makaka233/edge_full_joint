"""Exact H10 tail bookkeeping on synthetic gradients and settled ledgers."""
import json
import unittest

import numpy as np

from research.REBUILD192 import quartet_tail as tail


def archive():
    rng = np.random.default_rng(192)
    scores = rng.standard_normal((4, 12, 7))
    areas = rng.uniform(1., 10., (4, 12))
    severe = np.zeros_like(areas, dtype=bool)
    severe[0, 3] = True
    errors = np.arange(4)*1.e-14
    pairs, grads = [], []
    for a, b in tail.ORDER:
        delta = areas[a]-areas[b]
        parts = np.stack([.5*delta[k]*(scores[a, :k+1]-scores[b, :k+1]).sum(0) for k in range(12)])
        g = parts.sum(0)
        grads.append(g)
        pairs.append(dict(arms=[a, b], max_error=max(errors[a], errors[b]),
                          source_area_gap=delta, severe=severe[a] | severe[b],
                          contribution_norm=np.linalg.norm(parts, axis=1), norm=np.linalg.norm(g)))
    raw = np.mean(grads, axis=0)
    actual = np.mean([g/(np.linalg.norm(g)+1.e-12) for g in grads], axis=0)
    r, d = np.linalg.norm(raw), np.linalg.norm(actual)
    record = dict(pair=pairs, raw_norm=r, direction_norm=d, delta=.04*d,
                  cosine=raw@actual/((r+1.e-12)*(d+1.e-12)))
    return (scores, areas, severe, errors, record), np.stack(grads)


class QuartetTail(unittest.TestCase):
    def test_reconstruction_and_corruptions(self):
        args, expected = archive()
        np.testing.assert_allclose(tail.reconstruct(*args), expected, rtol=1.e-12, atol=1.e-12)
        for k in ("raw_norm", "direction_norm", "delta", "cosine", "norm", "source_area_gap"):
            with self.subTest(k=k):
                args, _ = archive()
                r = args[-1]
                if k in r:
                    r[k] += .03
                else:
                    r["pair"][3][k] += .03
                with self.assertRaises(AssertionError):
                    tail.reconstruct(*args)

    def test_projection_can_exceed_one(self):
        # Affected sum is 6, retained sum is -3. The projection share is 2.
        h = np.array([[2.], [-1.], [2.], [-1.], [2.], [-1.]])
        row = tail.decompose(h, [True, False, False, False])
        self.assertEqual(row["affected_pairs"], 3)
        self.assertAlmostEqual(row["raw"]["projection"], 2.)
        self.assertAlmostEqual(row["raw"]["cosine"], -1.)
        self.assertAlmostEqual(row["raw"]["norm_drop"], -.5)
        self.assertLessEqual(row["affected_step"], .02)

    def test_omit_keeps_real_denominator(self):
        h = np.tile([1., 0.], (6, 1))
        h[1] = [0., 1.]
        r = tail.decompose(h, [True, True, False, False])
        self.assertEqual(r["remaining_pairs"], 1)
        self.assertAlmostEqual(r["kept_step"], .04)
        self.assertAlmostEqual(r["step_distance"], .04*5*np.sqrt(2)/6)
        self.assertAlmostEqual(r["unit"]["cosine"], 1/np.sqrt(26))
        for k in (3, 4):
            r = tail.decompose(h, np.arange(4) < k)
            self.assertEqual(r["remaining_pairs"], 0)
            self.assertAlmostEqual(r["unit"]["projection"], 1.)
            self.assertIsNone(r["unit"]["cosine"])
            self.assertIsNone(r["kept_step"])
            self.assertIsNone(r["step_distance"])
            json.dumps(r, allow_nan=False)

    def test_zero_and_clean(self):
        for count in (0, 1, 2, 3, 4):
            row = tail.decompose(np.zeros((6, 2)), np.arange(4) < count)
            self.assertIsNone(row["raw"]["projection"])
            self.assertIsNone(row["unit"]["cosine"])
        clean = tail.decompose(np.ones((6, 2)), [False]*4)
        self.assertEqual(clean["step_distance"], 0.)
        self.assertEqual(clean["unit"]["projection"], 0.)

    def test_terminal_ledger_every_step(self):
        f = np.zeros((96, 24))
        f[:, :2] = 1
        f[:, 3] = 2.
        f[-1, 19:21] = [87301., 192.]
        z = dict(frames=f, history=np.zeros((96, 32, 8)), hist=np.array([96]), exposure=np.full((12, 1), 16.))
        z["history"][:, 0, 0] = 1
        r = dict(requests=96, total=192., backlog=0, elapsed_physical=87301.)
        severe, area = np.zeros(12, dtype=bool), np.full(12, 16.)
        tail.check_episode(z, r, area, severe)
        self.assertEqual(tail.ledger.flags(dict(r, steps=12)), (False, True, True))
        z["exposure"][2, 0] += 1.
        z["exposure"][3, 0] -= 1.
        with self.assertRaises(AssertionError):
            tail.check_episode(z, r, area, severe)

    def test_share_thresholds_and_missing_subgroups(self):
        rows = []
        for u in range(1, 27):
            k = {1: 1, 2: 4}.get(u, 0)
            episodes = []
            for j in range(4):
                hot, long, failed = tail.ledger.flags(
                    dict(steps=12, backlog=10000+int(j < k), elapsed_physical=87300+int(u == 1 and j == 0)))
                episodes.append(dict(requests=1, area=10. if u == 1 and j == 0 else 1.,
                                     severe=hot, long_drain=long, failed=failed))
            rows.append(dict(update=u, episodes=episodes, **tail.decompose(np.ones((6, 2)), np.arange(4) < k)))
        result = tail.summarize(rows)
        self.assertEqual(result["failures"], 5)
        self.assertEqual(result["long_drain"], 1)
        self.assertAlmostEqual(result["failure_area_share"], 14/113)
        self.assertEqual(result["top1pct_count"], 2)
        self.assertAlmostEqual(result["top1pct_ceil_share"], 11/113)
        self.assertAlmostEqual(result["top1pct_fractional_share"], 10.04/113)
        self.assertEqual(result["affected_comparable"]["updates"], 1)
        self.assertEqual(result["affected"]["unit"]["cosine"]["n"], 1)
        self.assertAlmostEqual(result["all_batches"]["unit"]["pooled_projection"], 1.5/26)
        self.assertIsNone(result["by_failed_arms"]["2"]["step"]["median"])
        json.dumps(result, allow_nan=False)
