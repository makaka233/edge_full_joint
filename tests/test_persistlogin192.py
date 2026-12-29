"""Synthetic controls for the H7 five-arm check. No physical simulation or fitting."""
import importlib.util
import json
import unittest

import numpy as np

if importlib.util.find_spec("training.persistlogin192"):
    from training import persistlogin192 as p
else:
    from training import persistlogin192_draft as p


def cases(means=(1., .8, .6, .7, .9)):
    rows = []
    for i, idx in enumerate(p.SYSTEMS):
        n = 5+i % 5
        rows.append([dict(index=idx, actor=a, sensors=b, requests=n, hash=i, delay=d, total=d*n,
                          costs=[[d*n*.5, 0, 0, 0], [0, d*n*.5, 0, 0]], elapsed_physical=86400.,
                          backlog=20, first_hot_step=None, severe_frames=0)
                     for (a, b), d in zip(p.LEVELS, means, strict=True)])
    return rows


def json_default(value):
    return value.tolist() if isinstance(value, np.ndarray) else value.item()


class PersistLogin(unittest.TestCase):
    def test_full_cross_and_direction(self):
        self.assertEqual(p.SYSTEMS, tuple(range(19293248, 19293296)))
        self.assertEqual(p.LEVELS, ((1280, 1280), (1408, 1408), (1536, 1536),
                                    (1536, 1280), (1280, 1536)))
        report = p.trial(cases())
        self.assertTrue(report["better"] and report["both_steps_material"] and report["actor"])
        self.assertAlmostEqual(report["actor_saving"], .3)
        self.assertAlmostEqual(report["physics_saving"], .1)
        self.assertAlmostEqual(report["change_in_actor_saving"], 0)
        self.assertAlmostEqual(sum(r["contrasts"]["all"]["contribution_s"] for r in report["paired"]), .4)
        self.assertEqual(len(report["improved_twice_ids"]), 48)
        self.assertEqual(report["comparison"]["all"]["strict"]["total"]["systems"], 48)
        json.dumps(report, default=json_default, allow_nan=False)

    def test_only_estimates_and_intermediate_reversal(self):
        report = p.trial(cases((1., 1.1, .7, 1., .7)))
        self.assertTrue(report["better"])
        self.assertFalse(report["actor"] or report["both_steps"])
        self.assertAlmostEqual(report["actor_saving"], 0.)
        self.assertAlmostEqual(report["physics_saving"], .3)

    def test_only_early_stable_cannot_exclude_late_failure(self):
        rows = cases()
        rows[0][2].update(backlog=10001, first_hot_step=3, severe_frames=1)
        rows[1][2].update(elapsed_physical=87301)
        rows[2][2].update(backlog=10000, elapsed_physical=87300)
        result = p.trial(rows)
        self.assertFalse(result["better"] or result["native_zero_failures"] or result["actor"])
        self.assertEqual(result["risk"][2]["first_warm_ids"].tolist(), [p.SYSTEMS[0]])
        c = result["comparison"]["all"]
        self.assertEqual(c["both"]["total"]["systems"], 46)
        self.assertEqual(c["strict"]["total"]["systems"], 45)
        self.assertEqual(c["strict1280"]["total"]["systems"], 48)
        self.assertEqual(c["stable1280"]["total"]["new_hot"], 1)
        self.assertEqual(c["stable1280"]["total"]["new_long"], 1)
        self.assertTrue(c["both"]["material"])
        self.assertFalse(c["all"]["positive"])

    def test_omission_influence_and_empty_strict_set(self):
        rows = cases()
        for r in rows:
            r[0].update(backlog=21)
        r = rows[0][2]
        n = r["requests"]
        r.update(delay=100., total=100.*n, costs=[[100.*n, 0, 0, 0], [0, 0, 0, 0]])
        c = p.trial(rows)["comparison"]["all"]
        self.assertLess(c["all"]["total"]["gain"], 0)
        self.assertEqual(c["all"]["total"]["omitted_at_bounds"][1], p.SYSTEMS[0])
        self.assertAlmostEqual(c["all"]["total"]["omitting_one"][1], .4)
        self.assertFalse(c["strict"]["positive"])
        self.assertEqual(c["strict1280"]["total"]["systems"], 0)

    def test_nonidentical_or_incomplete_rejected(self):
        for k in ("requests", "hash", "index", "actor", "sensors"):
            rows = cases()
            rows[7][3][k] += 1
            with self.assertRaises(ValueError):
                p.trial(rows)
        with self.assertRaises(ValueError):
            p.trial(cases()[:-1])

    def test_physical_path_and_final_cost(self):
        f = np.zeros((12*p.STEP, 24))
        f[:, 0:2] = 1
        f[:, 3] = 1
        f[-1, 19:21] = (86400, len(f))
        row = dict(nodes=1, requests=len(f), delay=1., total=len(f), elapsed_physical=86400.,
                   cpu_wire_radio=[1., 0., 0.], startup=0., integration_error=0., backlog=0)
        z = dict(frames=f, history=np.ones((len(f), 1, 1)), hist=np.array([len(f)]),
                 x=np.ones((12, 22, 1)), count=np.full(12, 23), paths=np.tile(np.arange(23), 12),
                 logp=np.zeros(12*23), exposure=np.zeros((12, 34)))
        z["exposure"][:, 0] = p.STEP
        self.assertEqual(p.physical(row, z)["costs"][1][0], 11*p.STEP)
        f[-1, 23] = 1
        with self.assertRaises(ArithmeticError):
            p.physical(row, z)
        f[-1, 23] = 0
        z["paths"][0] = 1
        with self.assertRaises(AssertionError):
            p.physical(row, z)


if __name__ == "__main__":
    unittest.main()
