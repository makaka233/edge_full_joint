"""In-memory oracles for the four-arm REBUILD192 variance diagnostic."""
import itertools
import json
import unittest

import numpy as np

from research.REBUILD192 import four_variance as fv


def reference(h):
    """Explicit disjoint products and ordered distinct system products."""
    u = h.mean((1, 2))
    p = h.mean(2)
    q = np.mean([a@b for g in h for a, b in g])
    c = np.mean([a@b for i, a in enumerate(u) for j, b in enumerate(u) if i != j])
    w = np.mean([.5*((a-b)@(a-b)) for g in h for a, b in g])
    r = np.mean([((a-b)@(a-b)) for row, b in zip(p, u) for a in row])
    return dict(B=q-c, W=w, R=r, variance_2x2=(q-c+w)/2, variance_1x4=np.var(u, 0, ddof=1).sum(),
                gain=r-(q-c)/2, same_dot=q, cross_dot=c,
                self_norm2=np.mean([v@v for g in h for pair in g for v in pair]),
                u_norm2=np.mean([v@v for v in u]))


def fixture(n=5):
    rng = np.random.default_rng(159)
    return np.stack([fv.pairing(rng.normal(size=(4, 3, 7)), rng.random((4, 3))) for _ in range(n)])


class FourVariance(unittest.TestCase):
    def test_order_and_reward_to_go(self):
        rng = np.random.default_rng(605)
        s, a = rng.normal(size=(4, 7, 9)), rng.exponential(size=(4, 7))
        z = fv.pairing(s, a)
        self.assertEqual(z.shape, (3, 2, 9))
        for v, (i, j) in zip(z.reshape(6, 9), [(0, 1), (2, 3), (0, 2), (1, 3), (0, 3), (1, 2)]):
            g = sum((a[i,t]-a[j,t])*(s[i,:t+1]-s[j,:t+1]).sum(0)/2 for t in range(7))
            np.testing.assert_allclose(v, g, atol=1.e-13)
        # Each arm's own score uses the mean of the other three arms as baseline.
        g = sum((a[i]-np.delete(a, i, axis=0).mean(0)) @ s[i].cumsum(0) for i in range(4))/4
        np.testing.assert_allclose(z.mean((0, 1)), g, atol=1.e-13)
        a[:, 1:] = 1.e25
        np.testing.assert_allclose(fv.pairing(s, a)[0, 0], (a[0,0]-a[1,0])*(s[0,0]-s[1,0])/2)

    def test_exact_two_point_population(self):
        # X uniform on {1,3}. Each policy arm score is an independent fair
        # sign S. Cost = 4 + X*S, so h_ab is 2X for opposite signs and 0 else.
        # Exhaust all 32 possible four-arm systems, then all iid ordered pairs.
        h = []
        for x in (1, 3):
            for signs in itertools.product((-1., 1.), repeat=4):
                s = np.asarray(signs)[:, None, None]
                h.append(fv.pairing(s, 4+x*s[:, :, 0]))
        h = np.stack(h)
        eye = np.eye(len(h))
        mult = np.array([a+b for a in eye for b in eye])
        moments = fv._estimates(fv._terms(h), mult)
        exact = dict(B=1., W=5., R=5./3, self_norm2=10., same_dot=5., cross_dot=4.,
                     variance_2x2=3., variance_1x4=11./6, gain=7./6)
        for name, answer in exact.items():
            self.assertAlmostEqual(moments[name].mean(), answer, msg=name)

    def test_point_intervals_and_loo_against_direct_replicates(self):
        h = fixture()
        n, draws, seed = len(h), 275, 603
        result = fv.report(h, draws=draws, seed=seed)
        rng = np.random.default_rng(seed)
        boot = [reference(h[idx]) for idx in rng.integers(n, size=(draws, n))]
        deleted = [reference(np.delete(h, i, axis=0)) for i in range(n)]
        for name, value in reference(h).items():
            self.assertAlmostEqual(value, result[name], msg=name)
            limits = np.quantile([b[name] for b in boot], [.025, .975])
            np.testing.assert_allclose(result["ci95"][name], limits, atol=1.e-12)
            x = [d[name] for d in deleted]
            np.testing.assert_allclose(result["leave_one"][name], [min(x), max(x)], atol=1.e-12)
            np.testing.assert_allclose([d["delete"][name] for d in result["per_system"]], x)
        self.assertAlmostEqual(sum(result["absolute_shares"]["self_norm2"]), 1.)
        self.assertEqual(result["per_system"][0]["position"], 0)
        json.dumps(result, allow_nan=False)

    def test_arm_and_system_permutations(self):
        rng = np.random.default_rng(73)
        s, a = rng.normal(size=(4, 4, 3, 8)), rng.random((4, 4, 3))
        ref = None
        for order in itertools.permutations(range(4)):
            h = np.stack([fv.pairing(x[list(order)], y[list(order)]) for x, y in zip(s, a)])
            r = fv.report(h, draws=52)
            if ref is None:
                ref = r
            for k in reference(h):
                self.assertAlmostEqual(ref[k], r[k])
                np.testing.assert_allclose(ref["ci95"][k], r["ci95"][k], atol=1.e-12)
        shuffled = fv.report(h[::-1], draws=52)
        for k in reference(h):
            self.assertAlmostEqual(ref[k], shuffled[k])
            np.testing.assert_allclose(ref["leave_one"][k], shuffled["leave_one"][k])

    def test_identical_and_negative_finite_estimates(self):
        h = np.zeros((2, 3, 2, 1))
        r = fv.report(h, draws=19)
        self.assertEqual(r["gain"], 0.)
        self.assertIsNone(r["leave_one"])
        self.assertIsNone(r["absolute_shares"]["self_norm2"])
        json.dumps(r, allow_nan=False)
        h[:, :, 0] = -1
        h[:, :, 1] = 1
        r = fv.report(h, draws=19)
        self.assertEqual(r["B"], -1.)
        self.assertEqual(r["variance_2x2"], .5)
        self.assertEqual(r["variance_1x4"], 0.)
        np.testing.assert_allclose(r["ci95"]["B"], [-1., -1.])

    def test_system_variance_and_large_shared_offset(self):
        h = np.broadcast_to(np.array([0., 1., 2.])[:, None, None, None]+1.e12, (3, 3, 2, 1))
        r = fv.report(h, draws=50)
        self.assertEqual(r["B"], 1.)
        self.assertEqual(r["W"], 0.)
        self.assertEqual(r["R"], 0.)
        self.assertEqual(r["gain"], -.5)
        self.assertEqual(r["leave_one"]["variance_1x4"], [.5, 2.])
        h = h.copy()
        h[:, :, 0] = h[:, :, 1] = np.array([-1., 0., 1.])[:, None, None]
        self.assertEqual(fv.report(h, draws=50)["cross_dot"], -1./3)

    def test_bad_inputs(self):
        s, a = np.ones((4, 2, 1)), np.ones((4, 2))
        for x, y in ((s[:3], a), (s, a[:,:1]), (s.astype("f"), a), (s, -a), (s, a*np.nan),
                     (s*np.inf, a), (s[:, :0], a[:, :0]), (s[:, :, :0], a)):
            with self.assertRaises(ValueError):
                fv.pairing(x, y)
        h = fixture()
        for v in (h[:1], h[:,:,0], h[:,:2], h[:,:,:1], h.astype("f"), h*np.nan, h*np.inf):
            with self.assertRaises(ValueError):
                fv.report(v, draws=3)
        with self.assertRaises((ValueError, FloatingPointError)):
            fv.report(h*1.e250, draws=3)
        for bad in ({"draws":0}, {"draws":True}, {"seed":-5}):
            with self.assertRaises(ValueError):
                fv.report(h, **bad)


if __name__ == "__main__":
    unittest.main()
