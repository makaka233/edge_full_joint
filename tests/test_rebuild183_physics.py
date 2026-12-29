"""Short model-free physical checks for the synthetic REBUILD183 workload."""
import ctypes as ct
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from agents.reach178 import Reach
from training.environment import DoublePtr, checked
from training.flow183 import ROOT, World, engine


def placement(s, seed):
    # Hardware-blind, uniformly sampled feasible additions for a regression.
    random = np.random.default_rng(seed)
    mask = Reach(s["stages"], s["nodes"])
    x = np.zeros((22, 32), dtype=np.uint8)
    while True:
        valid = np.flatnonzero(mask.allowed(x))
        if not len(valid):
            return x
        x.flat[random.choice(valid)] = 1


def equal(a, b):
    if a.keys() != b.keys():
        raise AssertionError("Different physical fields")
    for key in a:
        np.testing.assert_array_equal(a[key], b[key], err_msg=key)


def ledger(w):
    native = w._sim.native
    fn = native.dll.agentd182_work
    out = np.empty((2, 32))
    fn.argtypes = [ct.c_void_p, DoublePtr, ct.c_size_t]
    checked(fn(native.handle, out.ctypes.data_as(DoublePtr), out.size))
    return out


class Physical183(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dll = engine()
        cls.p3 = engine(p3=True)
        cls.folder = ROOT/"physicsB"
        cls.folder.mkdir(exist_ok=True)

    def record(self, name, **values):
        def sha(path):
            return hashlib.sha256(path.read_bytes()).hexdigest()
        doc = dict(engine=self.dll.name, sha256=sha(self.dll), p3=self.p3.name, p3_sha256=sha(self.p3),
                   test_sha256=sha(Path(__file__)), **values)
        (self.folder/(name+".json")).write_text(json.dumps(doc, allow_nan=False, indent=2), "utf8")

    def test_categories_and_rates(self):
        table = np.full((32, 8), np.nan)
        ks, hs = set(), set()
        for seed in range(183071, 183087):
            with World(self.dll, seed, 4) as w:
                s = w.observe()
                kernels, hardware, f = s["kernel"], s["hardware"], s["factor"]
                self.assertEqual(kernels.dtype, np.int64)
                self.assertEqual(hardware.dtype, np.int64)
                self.assertEqual(kernels.shape, (22,))
                self.assertTrue(np.isin(kernels, np.arange(32)).all())
                np.testing.assert_array_equal(np.bincount(hardware), np.full(8, 4))
                np.testing.assert_array_equal(np.sort(f, axis=1),
                                              np.tile(np.repeat([.0625, .375, 1.], [8,8,16]), (22, 1)))
                ks.add(tuple(kernels))
                hs.add(tuple(hardware))
                for i, k in enumerate(kernels):
                    for j, h in enumerate(hardware):
                        if np.isnan(table[k, h]):
                            table[k, h] = f[i, j]
                        self.assertEqual(f[i, j], table[k, h])
                nominal = w._sim.catalog.nodes[:, 0]
                np.testing.assert_array_equal(np.unique(nominal), [1.50, 2.25])
                cpu = s["nodes"][:, 0]
                self.assertTrue((cpu >= nominal*.85*.55-1.e-12).all())
                self.assertTrue((cpu <= nominal*1.15+1.e-12).all())
                links = s["links"]
                ratios = links[:, 2]/w._sim.catalog.links[:, 2]
                self.assertTrue(((ratios >= .9-1.e-12) & (ratios <= 1.5+1.e-12)).all())
                np.testing.assert_allclose(10*ratios, np.rint(10*ratios), atol=1.e-12)
                np.testing.assert_array_equal(np.unique(w._sim.catalog.links[:, 2]), [2000, 4000, 8000])
                times = (s["routes"]/links[:, 2]).sum(2)
                u, v = links[:, :2].astype(int).T
                self.assertTrue((times[:, v] <= times[:, u] + 1./links[:, 2] + 1.e-14).all())
                np.testing.assert_array_equal(s["routes"] @ (np.eye(32)[u]-np.eye(32)[v]),
                                              np.eye(32)[:, None]-np.eye(32)[None])
        self.assertTrue(np.isfinite(table).all())
        self.assertEqual((len(ks), len(hs)), (16, 16))
        self.record("inventory", independent_seeds=len(ks), classes_verified=int(table.size),
                    nominal_cpu=[1.5, 2.25], candidate_interval_multiplier=32, link_divisor=1,
                    factor_levels=[.0625, .375, 1.], routing="uniform eligible replica")

    def test_settlement_and_restore(self):
        seed = 183071
        with World(self.dll, seed, 4) as w, tempfile.TemporaryDirectory(dir=self.folder) as tmp:
            s = w.observe()
            x = placement(s, seed)
            first = w.step(x)
            after = w.observe()
            self.assertGreater(first["pending"], 0)
            cpu = s["stages"][:, 3:4]*s["factor"]
            submitted, inflight = ledger(w)
            expected = (first["od"].sum(1)*cpu).sum(0)
            diff = float(np.abs(expected-submitted-inflight).max())
            np.testing.assert_allclose(submitted+inflight, expected, rtol=1.e-12, atol=1.e-9)
            carry = after["carry"][:, :32, :]
            np.testing.assert_allclose(carry[..., 3]*after["nodes"][:, 0], carry[..., 2]*cpu,
                                       rtol=1.e-12, atol=1.e-10)
            path = Path(tmp)/"warm.bin"
            w.save(path)
            with self.assertRaises(RuntimeError):
                World.load(self.p3, path)
            cost = first["cost"]
            with w.fork() as branch, World.load(self.dll, path) as restored:
                for other in (branch, restored):
                    equal(after, other.observe())
                for j in range(1, 4):
                    obs = w.observe()
                    for key in ("kernel", "hardware", "factor"):
                        np.testing.assert_array_equal(obs[key], s[key])
                    self.assertEqual(obs["valid"].sum(), 8*j)
                    self.assertEqual(round(obs["history"].sum()*900), w.metrics()["arrived"])
                    action = placement(obs, seed+j)
                    y = w.step(action)
                    cost += y["cost"]
                    for other in (branch, restored):
                        equal(y, other.step(action))
                        self.assertEqual(w.fingerprint(), other.fingerprint())
                        np.testing.assert_array_equal(ledger(w), ledger(other))
                    self.assertAlmostEqual(cost, y["delay"]+y["age"], delta=max(1.e-5, cost*2.e-8))
            self.assertTrue(y["done"])
            self.assertEqual(y["arrived"], y["completed"])
            self.assertEqual(y["pending"], 0)
            self.assertEqual(ledger(w)[1].sum(), 0.)
            self.record("restore", seed=seed, periods=4, arrivals=y["arrived"], completed=y["completed"],
                        first_pending=first["pending"], first_inflight_gcycles=float(inflight.sum()),
                        max_gcycles_error=diff, history_windows=24, fork_exact=True, disk_exact=True,
                        admission_rate=y["arrived"]/(4*7200), total_delay_s=y["delay"], tail_s=y["tail"])

    def test_neutral_routing_and_p3_comparison(self):
        rows = []
        for seed in range(183071, 183079):
            with World(self.dll, seed, 1) as random, World(self.p3, seed, 1) as p3:
                s = random.observe()
                equal(s, p3.observe())
                x = placement(s, seed)
                a, b = random.step(x), p3.step(x)
                self.assertEqual(a["arrived"], a["completed"])
                self.assertEqual(a["arrived"], b["completed"])
                self.assertEqual(random.fingerprint()[0], p3.fingerprint()[0])
                self.assertFalse(np.array_equal(a["od"], b["od"]))
                self.assertTrue(22500 < a["arrived"] < 33750)
                assigned = a["od"].sum(1)
                mean = assigned.sum(1, keepdims=True)/x.sum(1, keepdims=True)
                sigma = np.sqrt(mean*(1.-1./x.sum(1, keepdims=True)))
                z = np.abs(assigned-x*mean)/np.maximum(1.,sigma)
                self.assertLess(z.max(), 7.)
                self.assertFalse(assigned[x == 0].any())
                rows.append(dict(seed=seed, arrivals=a["arrived"], neutral_s=a["delay"]/a["arrived"],
                                 p3_s=b["delay"]/b["arrived"], pending=a["boundary_pending"],
                                 p3_pending=b["boundary_pending"], max_standardized_deviation=float(z.max()),
                                 input_fingerprint=random.fingerprint()[0]))
        self.record("routing", scenarios=rows, same_external_inputs=True)


if __name__ == "__main__":
    unittest.main()
