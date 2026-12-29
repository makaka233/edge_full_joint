"""Synthetic-only row mass tests. Do not start World or open any checkpoints."""
import importlib.util
import unittest

if importlib.util.find_spec("training.rowmass192") is None:
    from training import rowmass192_draft as study
else:
    from training import rowmass192 as study
from training.agent192 import ContextActor, Trace
import numpy as np
import torch


M = 22


class RowMass(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.rng = np.random.default_rng(524)

    def test_mass_and_stop(self):
        n, d = 4, M*4+1
        b = self.rng.normal(size=d)
        features, c = self.rng.normal(size=(2, d, 11))
        mask = np.ones(d, dtype=bool)
        mask[:n] = False
        mask[7] = False
        b[7] = 9000.  # A very large illegal logit must not affect row mass.
        b[n] = -1000.
        c[-1] = 0.
        covered = np.arange(M) % 2 == 0
        base = b+(features*c).sum(1)
        keep = [0, 1, 2, 4, 6, 8, 10]
        no_cpu = b+(features[:, keep]*c[:, keep]).sum(1)
        for mode in study.MODES:
            got = study.scores(b, c, features, mask, covered, mode)
            self.assertEqual(got[-1], b[-1])
            np.testing.assert_allclose(got[:n], base[:n])
            for i in range(1, M):
                ids = np.arange(i*n, (i+1)*n)
                ids = ids[mask[ids]]
                changed = mode != "base" and covered[i] == (mode == "covered")
                ref = (no_cpu if changed else base)[ids]
                self.assertAlmostEqual(np.logaddexp.reduce(got[ids]), np.logaddexp.reduce(ref), places=10)
                np.testing.assert_allclose(got[ids]-got[ids[0]], base[ids]-base[ids[0]], atol=1.e-12)
        features[:, [3, 5, 7, 9]] = 0.
        for mode in study.MODES:
            np.testing.assert_array_equal(study.scores(b, c, features, mask, covered, mode),
                                          study.scores(b, c, features, mask, covered, "base"))

    def test_torch_paths(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(73)
            net = ContextActor().eval()
        z = torch.from_numpy(self.rng.normal(size=(M, 2, 18)))
        with torch.no_grad():
            b, c = (a.numpy() for a in net(z))
        ids = np.array([*range(0, 2*M, 2), 3, 2*M], dtype=np.int64)
        d = self.rng.normal(size=(len(ids), 2*M+1, 11))
        mask = np.ones((len(ids), 2*M+1), dtype=bool)
        mask[:M, -1] = False
        mask[-1, :-1] = False
        for t, cell in enumerate(ids[:-1]):
            mask[t+1:, cell] = False
        for mode in study.MODES:
            x = np.zeros((M, 2), dtype=np.uint8)
            reference = []
            for t, chosen in enumerate(ids):
                l = study.scores(b, c, d[t], mask[t], x.any(axis=1), mode)
                l[~mask[t]] = -np.inf
                reference.append(l-np.logaddexp.reduce(l))
                if chosen < 2*M:
                    x.flat[chosen] = 1
            lp = np.array(reference)[np.arange(len(ids)), ids]
            tr = Trace(z, mask, d, ids, lp, x, np.ones(2))
            np.testing.assert_allclose(study.log_probabilities(tr, net, mode).numpy(), reference, atol=1.e-12)
            err, report = study.proof(tr, net, mode, True)
            self.assertLess(err, 1.e-12)
            self.assertEqual(report["first"], list(range(M)))
            self.assertEqual(report["conditional"][mode]["prefix_kl_sum"], 0.)
            self.assertTrue(report["stop_forced"])
            tr.logp[-1] = -.01
            with self.assertRaises(ValueError):
                study.proof(tr, net, mode, True)

    def test_only_outcomes_select_and_independent_keys(self):
        # A cold failure followed by a warm failure in the same episode must
        # be excluded. A peak of exactly 10000 must not count.
        records, episodes = [], [{}]*(4*870)
        for j in range(1040):
            u = 871+j//4
            hot = 521 <= j <= 532
            ix = j if not hot else (j-521) % 9
            steps = [dict(t=t, peak=10001 if (hot and t == 5) or (j == 520 and t < 2) else 10000,
                          first=(hot and t == 5) or (j == 520 and t == 0)) for t in range(12)]
            fields = dict(update=u, index=ix, arm=j % 2, requests=100, total=90.,
                          backlog=max(r["peak"] for r in steps))
            records.append(dict(**fields, arrival_hash=9, run=study.H5, steps=steps))
            episodes.append(dict(**fields, hash=9))
        selected = study.select(records, episodes)
        self.assertEqual(len(selected), 12)
        self.assertEqual(sum(x["t"]+6*(x["steps"]-x["t"]) for x in selected+study.fresh()), 732)
        for c in selected+study.fresh():
            for t in range(c["steps"]):
                a, b = (study.actor_key(c, t, k) for k in study.KEYS)
                self.assertEqual(a == b, t != c["t"])
        records[521]["steps"][5]["first"] = False
        with self.assertRaises(ValueError):
            study.select(records, episodes)

    def test_clustered_contrast(self):
        def result(i, gap, severe):
            return dict(row=dict(requests=10, total=10.+gap, index=i),
                        target_peak=10000+int(severe), suffix_peak=10000+int(severe), focus=0,
                        decision=dict(first=[4], options=[2], copies=[1]), suffix_parts=[10.+gap, 0, 0, 0])
        pairs = [dict(base=result(1, 0, True), empty=result(1, -3, False)),
                 dict(base=result(1, 0, True), empty=result(1, -4, False)),
                 dict(base=result(2, 0, False), empty=result(2, 1, True))]
        draws = np.array([[0, 0], [0, 1], [1, 1]])
        stats = study.contrast(pairs, "empty", "base", draws)
        self.assertEqual(stats["without_one_system_s"], {"1": .1, "2": -.35})
        self.assertAlmostEqual(stats["gap_s"], -.2)
        self.assertEqual(stats["target"]["avoided"], 2)
        self.assertEqual(stats["target"]["added"], 1)
        self.assertEqual(stats["target"]["net"], -1)
        pairs[0]["empty"]["row"]["requests"] = 1
        with self.assertRaises(AssertionError):
            study.contrast(pairs, "empty", "base", draws)

    def test_ledger_bytes(self):
        study.exact(dict(logp=np.array([0., 1.])), dict(logp=np.array([0., 1.])))
        with self.assertRaises(ValueError):
            study.exact(dict(logp=np.array([0., 1.])), dict(logp=np.array([-0., 1.])))
        with self.assertRaises(ValueError):
            study.exact(dict(logp=np.array([0., 1.])), dict(logp=np.array([0., 1.], dtype=np.float32)))
