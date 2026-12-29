"""No environment, checkpoints or source replays."""
import importlib.util
import itertools
import json
from types import SimpleNamespace
import unittest

if importlib.util.find_spec("training.crossnoise192") is None:
    from training import crossnoise192_draft as runner
else:
    from training import crossnoise192 as runner
from research.REBUILD192 import cross_noise_report as study
from training.agent192 import ContextActor, Trace
from training.learn192 import paired_gradient
import numpy as np
import torch


def records(scale=1.):
    # Two census updates and two ordinary draws from six ordinary updates.
    rows = []
    for u, signal in enumerate((1., 4., 2., -1.), 1):
        g = np.array([[signal, 0.], [0., 0.]])
        z = np.array([[scale*signal, (-1.)**u], [0., 0.]])
        rows.append(dict(update=u, severe=u <= 2, weight=1. if u <= 2 else 3.,
                         severe_pairs=[u <= 2, False], terms=dict(raw=g, zero=z, past=-z)))
    return rows


class CrossNoise(unittest.TestCase):
    def test_expectation_and_counterexample(self):
        # Both arms observe the same very large, exogenous cost. Only the
        # small residual depends on each arm's own Bernoulli draw.
        p = .27
        mean = np.zeros(3)
        moments = np.zeros(3)
        for a, b in itertools.product((0, 1), repeat=2):
            weight = (p if a else 1.-p)*(p if b else 1.-p)
            scores = np.tile(np.array([a-p, b-p])[None, :, None, None], (2, 1, 1, 1))
            area = np.tile(np.array([1000.+a, 1000.+b])[None, :, None], (2, 1, 1))
            r = study.terms(scores, area, [1000.+p])
            val = np.array([r["raw"][0, 0], r["zero"][0, 0], r["past"][0, 0]])
            mean += weight*val
            moments += weight*(val[0]+[0., val[1], val[2]])**2
        np.testing.assert_allclose(mean, [p*(1.-p), 0., 0.], atol=1.e-12)
        self.assertGreater(moments[1], 10000.*moments[0])
        self.assertLess(moments[2], moments[0])

    def test_sample_and_probe(self):
        flags = set(range(385, 392)) | set(range(514, 533))
        logs = [dict(update=i, pair=[dict(severe=[False]*12), dict(severe=[i in flags]*12)])
                for i in range(1, 641)]
        sample = runner.plan(logs)
        self.assertEqual(sample, runner.plan(logs))
        self.assertEqual(sample["probe"][0], min(flags))
        self.assertNotIn(sample["probe"][1], flags)
        self.assertIn(sample["probe"][1], [r["update"] for r in sample["fit"]])
        self.assertEqual([len(sample[k]) for k in ("fit", "holdout")], [14, 38])
        observed = set()
        for k in ("fit", "holdout"):
            w, _ = study.weights(sample[k], 128)
            self.assertAlmostEqual(float(w.sum()), 128.)
            for r in sample[k]:
                if r["severe"]:
                    observed.add(r["update"])
                self.assertAlmostEqual(r["weight"]*r["inclusion"], 1.)
        self.assertEqual(observed, flags)
        logs[-1]["pair"][0]["severe"][0] = True
        with self.assertRaises(ValueError):
            runner.plan(logs)

    def test_weighted_fit_and_holdout_failure(self):
        rows = records()
        cal = study.fit(rows, 8)
        self.assertAlmostEqual(cal["zero"]["lam"], -32./40.)
        self.assertAlmostEqual(cal["past"]["lam"], 32./40.)
        self.assertEqual(len(cal["zero"]["leave_one_fit_out"]), 4)
        # Roundtrip the exact JSON used in full stage before scoring holdout.
        frozen = json.loads(json.dumps(cal))
        report = study.summary(records(-1.), frozen, 8)
        self.assertEqual(report["methods"]["raw"]["single_system_trace"], 2.)
        self.assertEqual(report["methods"]["raw"]["mean_of_two_trace"], 1.)
        self.assertEqual(study.verdict(frozen, report), "variance_reduction_rejected")
        self.assertEqual(len(report["methods"]["primary"]["refit_without_one"]), 4)
        expected = np.array([.5*((1.8**2-1)*s*s+.8**2) for s in (2., -1.)])
        se = 6./8.*np.sqrt((1.-2./6.)*np.var(expected, ddof=1)/2.)
        self.assertAlmostEqual(report["methods"]["primary"]["ordinary_sampling_se"], se)
        rows[2]["weight"] = 1.
        with self.assertRaises(AssertionError):
            study.fit(rows, 8)

    def test_loo_and_identification(self):
        rows = records()
        for row in rows:
            row["terms"]["zero"] = -row["terms"]["raw"]
        cal = study.fit(rows, 8)
        summary = study.summary(rows, cal, 8)
        self.assertEqual(study.verdict(cal, summary), "raw_variance_signal_only")
        summary["methods"]["primary"]["leave_one_out"][1] = 1.
        self.assertEqual(study.verdict(cal, summary), "unresolved")
        for row in rows:
            row["terms"]["zero"] = np.zeros_like(row["terms"]["raw"])
        cal = study.fit(rows, 8)
        self.assertEqual(study.verdict(cal, study.summary(rows, cal, 8)), "unidentified")

    def test_original_actor_paired_gradient_identity(self):
        torch.set_num_threads(1)
        rng = np.random.default_rng(1289)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(32)
            actor = ContextActor().eval()
        self.assertEqual(sum(p.numel() for p in actor.parameters()), 3387)

        def fake():
            traces = []
            for _ in range(12):
                z = torch.from_numpy(rng.normal(size=(22, 2, 18)))
                mask = np.ones((3, 45), dtype=bool)
                mask[0, -1] = False
                mask[-1, :-1] = False
                tr = Trace(z, mask, rng.normal(size=(3, 45, 11)), np.array([4, 21, 44]),
                           None, None, None)
                with torch.no_grad():
                    tr.logp = tr.replay(actor)[0].numpy()
                traces.append(tr)
            return SimpleNamespace(row=dict(hash=2), traces=traces,
                tape=dict(history=np.zeros(1), exposure=rng.uniform(1., 1.e6, (12, 12)),
                          frames=rng.integers(0, 12000, (96, 5))))

        episodes = [fake() for _ in range(4)]
        outputs = [runner.arm_scores(actor, e.traces) for e in episodes]
        self.assertTrue(all(p.grad is None for p in actor.parameters()))
        arrays = dict(scores=np.stack([s for s, _ in outputs]).reshape(2, 2, 12, -1),
                      errors=np.array([v for _, v in outputs]).reshape(2, 2),
                      area=np.stack([e.tape["exposure"].sum(1) for e in episodes]).reshape(2, 2, 12),
                      peaks=np.stack([e.tape["frames"][:, 4].reshape(12, 8).max(1)
                                      for e in episodes]).reshape(2, 2, 12))
        grads, reports = zip(*(paired_gradient(actor, a, b)
                               for a, b in zip(episodes[::2], episodes[1::2])))
        raw = torch.stack(grads).numpy()
        step, total = study.unit(raw).mean(0), raw.sum(0)
        record = dict(pair=reports, raw_norm=np.linalg.norm(total), direction_norm=np.linalg.norm(step),
                      cosine=study.unit(total)@study.unit(step), delta=.04*np.linalg.norm(step))
        terms, error = runner.verify_batch(record, arrays, np.ones(12), .04*step)
        self.assertLess(error, 1.e-13)
        np.testing.assert_allclose(terms["raw"], raw, rtol=1.e-8, atol=1.e-5)
        with self.assertRaises(AssertionError):
            runner.verify_batch(record, arrays, np.ones(12), -.04*step)
        episodes[0].traces[0].logp[0] += 1.e-4
        with self.assertRaises(ValueError):
            runner.arm_scores(actor, episodes[0].traces)
