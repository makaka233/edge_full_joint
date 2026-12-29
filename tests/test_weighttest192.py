"""Synthetic arithmetic and failure tests only. No world, training or archive access."""
import copy
import importlib.util
import itertools
import unittest
from types import SimpleNamespace
from unittest.mock import patch

if importlib.util.find_spec("training.weighttest192") is None:
    from training import weighttest192_draft as w
else:
    from training import weighttest192 as w
import numpy as np
import torch


def tiny():
    # The final batch is never a source. Batches 2 and 3 are both successors and sources.
    logs = {"episodes": []}
    for u in range(1, 5):
        for slot in range(4):
            logs["episodes"].append(dict(update=u, index=10*u+slot//2, hash=100*u+slot//2,
                                        requests=10*u, total=20.*u, delay=2., arm=slot%2,
                                        backlog=1, elapsed_physical=86401.))
    plan = dict(bins={"clear": [1, 2, 3]}, selected=[])
    rows = []
    for u in (1, 2, 3):
        spec = dict(update=u, weight=1., stratum="clear")
        plan["selected"].append(spec)
        trials = []
        for row in w.batch_rows(logs, u+1):
            tr = {k: dict(**row, check={"max_error": 0.}, changed=[0], kl=[0.]) for k in w.ARMS}
            tr["joint"]["total"] -= 1. if u != 3 else 9.
            tr["joint"]["delay"] = tr["joint"]["total"]/row["requests"]
            if u == 3:
                tr["joint"]["backlog"] = 10001
            trials.append(tr)
        rows.append(dict(update=u, spec=spec, source=[dict(max_error=1.e-12)], trials=trials,
                         kl={k: [0.] for k in w.ARMS}, match=dict(ok=True), step_error=0.))
    return plan, rows, logs


class WeightTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_first_overload_and_final_new_cell(self):
        z = dict(frames=np.zeros((16, 24)), x=np.array([[[1, 1], [0, 1]], [[1, 1], [0, 1]]]),
                 paths=np.array([0, 3, 1, 4, 0, 1, 3, 4]), count=np.array([4, 4]),
                 measured=np.array([[1., 5., 13.], [1., 5., 13.]]))
        z["frames"][0, 4] = 10000
        self.assertIsNone(w.event(z))
        z["frames"][13, 4] = 10001
        self.assertTrue(w.event(z)["last"])
        z["frames"][0, 4] = 10001
        self.assertEqual(w.event(z)["step"], 0)
        self.assertFalse(w.event(z)["last"])
        z["frames"][0, 4] = 1
        z["measured"][1, 0] = 5.
        self.assertFalse(w.event(z)["last"])
        z["paths"][5] = 0
        with self.assertRaises(AssertionError):
            w.event(z)

    def test_strata_no_reselection(self):
        strata = {"last": list(range(8)), "other": list(range(8, 20)), "clear": list(range(20, 122))}
        sample = w.sample(strata)
        self.assertEqual(sample, w.sample({k: v[::-1] for k, v in strata.items()}))
        self.assertIn([4, 5], sample["adjacent"])
        for k, pop in strata.items():
            rows = [d for d in sample["selected"] if d["stratum"] == k]
            self.assertEqual(len({d["update"] for d in rows}), 8)
            self.assertAlmostEqual(sum(d["weight"] for d in rows), len(pop))
            self.assertTrue(all(abs(d["weight"]*d["inclusion"]-1) < 1.e-12 for d in rows))
        with self.assertRaises(ValueError):
            w.sample({**strata, "extra": list(range(8))})
        with self.assertRaises(ValueError):
            w.sample(dict(last=list(range(7))))

    def test_ht_expectation_and_finite_population_variance(self):
        y = {"a": {1: 1., 2: -100., 3: 7.}, "b": {4: -2., 5: 2., 6: 8., 7: 3.}}
        sizes = {k: len(v) for k, v in y.items()}
        grid = [itertools.combinations(v.items(), 2) for v in y.values()]
        effects = [w.estimate({"a": dict(a), "b": dict(b)}, sizes, 91.)
                   for a, b in itertools.product(*grid)]
        points = [r["estimate"] for r in effects]
        self.assertAlmostEqual(np.mean(points), sum(sum(v.values()) for v in y.values())/91.)
        self.assertAlmostEqual(np.var(points), np.mean([r["sampling_se"]**2 for r in effects]))
        self.assertEqual(effects[0]["largest_update"], 2)
        self.assertAlmostEqual(effects[0]["without_largest"], 3./91.)
        self.assertGreater(effects[0]["delete_one"][1], 0.)
        self.assertLess(effects[0]["estimate"], 0.)

    def test_exact_denominator_contrasts_and_unmatched(self):
        plan, rows, logs = tiny()
        report = w.summary(plan, rows, logs)
        g = report["groups"]["pooled"]
        self.assertEqual(report["status"], "paired")
        self.assertEqual(g["actual"]["requests"], 360)
        d = g["contrasts"]["joint_minus_actual"]
        self.assertAlmostEqual(d["delay_s"]["estimate"], -44/360)
        self.assertAlmostEqual(d["severe_rate"]["estimate"], 1/3)
        self.assertAlmostEqual(d["severe_rate"]["sampling_se"], 0.)
        with self.assertRaises(ValueError):
            w.summary(plan, rows[:-1], logs)
        bad = copy.deepcopy(rows)
        bad[1]["trials"][2]["before"]["hash"] = 0
        with self.assertRaises(ValueError):
            w.summary(plan, bad, logs)
        rows[0]["match"]["ok"] = False
        for trial in rows[0]["trials"]:
            del trial["joint"]
        report = w.summary(plan, rows, logs)
        self.assertEqual(report["unmatched"], [1])
        self.assertEqual(report["status"], "incomplete_joint")
        self.assertEqual(list(report["groups"]["pooled"]["contrasts"]), ["actual_minus_before"])

    def test_kl_match_or_explicit_failure(self):
        a = torch.nn.Linear(2, 1, bias=False).double()
        step = torch.tensor([.1, .02], dtype=torch.double)
        other = w.transfer.moved(a, step)
        measure = SimpleNamespace(mean=lambda net: float((w.vector(a)-w.vector(net)).square().sum()))
        raw = torch.tensor([-.7, 1.], dtype=torch.double)
        joint, info = w.matched(a, other, raw, measure)
        self.assertTrue(info["ok"])
        self.assertLessEqual(abs(measure.mean(joint)-measure.mean(other)), 1.e-5*measure.mean(other))
        self.assertGreater(float((w.vector(a)-w.vector(joint)) @ raw), 0.)
        self.assertFalse(w.matched(a, other, raw*0, measure)[1]["ok"])
        with patch.object(w.transfer, "match", return_value=(a, {})):
            self.assertFalse(w.matched(a, other, raw, measure)[1]["ok"])

    def test_full_probability_support(self):
        probs = np.array([[.7, 0., .3], [0., 0., 1.]])
        log = torch.from_numpy(probs).log()
        tr = SimpleNamespace(mask=probs > 0, logp=np.log([.7, 1.]),
                             replay=lambda _: (log[[0, 1], [0, 2]], log))
        self.assertAlmostEqual(w.probabilities(None, [tr]), 0.)
        tr.logp[1] -= 2.e-7
        with self.assertRaises(AssertionError):
            w.probabilities(None, [tr])
        tr.logp[1] = 0.
        log[0, 1] = -1000.
        with self.assertRaises(ValueError):
            w.probabilities(None, [tr])


if __name__ == "__main__":
    unittest.main()
