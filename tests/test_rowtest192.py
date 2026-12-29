"""Policy arithmetic and ledgers in memory only. Never start a World."""
import importlib.util
import unittest
import copy

if importlib.util.find_spec("training.rowtest192") is None:
    from training import rowtest192_draft as r
else:
    from training import rowtest192 as r
import numpy as np
import torch


def panels():
    out = []
    for i in [*range(12), *range(24, 44)]:
        n = 100+i
        def row(failed):
            delay = 51. if failed else 1.
            f = dict(over_steps=int(failed), onset_steps=int(failed), singleton_onsets=int(failed),
                     last_onsets=int(failed), original_window=dict(step_severe=failed))
            return dict(index=i, requests=n, delay=delay, total=n*delay, stable=not failed,
                        backlog=10100 if failed else 10, drain_s=2., maximum=55., severe=int(failed), events=f)
        out.append(dict(index=i, base=row(i in (39, 40)), separated=row(False),
                        replay_errors=[1.e-11]*(336 if i >= 36 else 12)))
    return out


class RowTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_same_action_key_as_h6(self):
        for i, t in [(3, 0), (29, 11), (39, 26), (40, 219), (43, 335)]:
            seed = r.key("dev", i, "eval")
            self.assertEqual(r.action_key(i, t), r.key("dev", i, ("actor", seed, 0, t)))
            self.assertNotEqual(r.action_key(i, t), r.action_key(i, t+1))

    def test_late_coverage_and_physical_continuation(self):
        steps = 4
        x = np.tile(np.array([[[1, 1], [0, 1]]], dtype=np.uint8), (steps, 1, 1))
        frames = np.zeros((8*steps, 24))
        frames[1:12, 4] = 10001
        frames[16, 4] = 10000
        frames[25, 4] = 10002
        p = np.tile(np.array([0, 1, 3, 4]), (steps, 1))
        p[-1] = [0, 3, 1, 4]
        stats = r.events(dict(x=x, frames=frames, paths=p.ravel(), count=np.full(steps, 4),
                              measured=np.tile([.1, 3., 20.], (steps, 1))), 7)
        self.assertEqual(stats["over_steps"], 3)
        self.assertEqual([v["step"] for v in stats["starts"]], [0, 3])
        self.assertEqual(stats["singleton_onsets"], 2)
        self.assertEqual(stats["last_onsets"], 1)
        self.assertEqual(stats["first"]["singleton_stages"], [1])

    def test_matched_retains_new_risk_and_incomplete_panels(self):
        pairs = panels()
        good = r.summarize(pairs)
        self.assertEqual(good["deployments"], 2976)
        self.assertTrue(good["frozen_pattern_only"])
        self.assertEqual(good["groups"]["known"]["both_stable"]["systems"], 0)
        self.assertEqual(good["groups"]["long"]["both_stable"]["systems"], 6)
        self.assertEqual(good["groups"]["other_long"]["all"]["systems"], 6)
        self.assertEqual(good["groups"]["days"]["all"]["systems"], 24)
        pairs[0]["separated"].update(stable=False, drain_s=901.)
        changed = r.summarize(pairs)
        self.assertFalse(changed["frozen_pattern_only"])
        self.assertEqual(changed["groups"]["days"]["all"]["new_unstable"], [0])
        with self.assertRaises(ValueError):
            r.summarize(pairs[:-1])
        pairs[-1]["replay_errors"][-1] = 1.1e-7
        with self.assertRaises(ValueError):
            r.summarize(pairs)

    def test_request_weighted_and_omission(self):
        pairs = panels()[:2]
        pairs[0]["separated"].update(delay=.5, total=50.)
        pairs[1]["separated"].update(delay=2., total=202.)
        x = r.compare(pairs)
        self.assertAlmostEqual(x["delay_change_s"], 51./201)
        self.assertEqual(x["omitting_system_s"], {0: 1., 1: -.5})
        pairs[1]["separated"]["requests"] = 204
        with self.assertRaises(ValueError):
            r.compare(pairs)

    def test_external_drift_is_rejected(self):
        row = dict(index=1, requests=100, hash=274)
        a = dict(rates=np.zeros(8), indices=np.arange(8), market=np.ones(8), history=np.ones(8),
                 offered=np.ones((1, 3, 8)))
        b = copy.deepcopy(a)
        b["offered"][:, 1] += 1
        r.same_external(row, a, row, b)
        for k in ("history", "rates", "indices", "market", "offered"):
            b = copy.deepcopy(a)
            b[k] += 1
            with self.assertRaises((AssertionError, ValueError)):
                r.same_external(row, a, row, b)

    def test_adjusted_full_likelihood(self):
        cells = 44
        logits = np.zeros(cells+1)
        coeff = np.ones((cells+1, 11))
        d = np.zeros((2, cells+1, 11))
        d[:, :2, 3] = [12., -1.]
        mask = np.ones((2, cells+1), dtype=bool)
        mask[0, -1] = mask[1, 0] = False
        x = np.zeros((22, 2), dtype=np.uint8)
        ids = np.array([0, cells])
        lp = []
        for t in range(2):
            s = r.balance.balance(logits, coeff, d[t], mask[t], x)
            lp.append(s[ids[t]]-np.logaddexp.reduce(s[mask[t]]))
            x.flat[0] = 1
        trace = r.balance.AdjustedTrace(None, mask, d, ids, np.array(lp), x, np.zeros(2))
        net = lambda _: (torch.from_numpy(logits), torch.from_numpy(coeff))
        self.assertLess(r.probabilities(net, [trace]), 1.e-12)
        trace.logp[1] -= 1.e-5
        with self.assertRaises(AssertionError):
            r.probabilities(net, [trace])


if __name__ == "__main__":
    unittest.main()
