"""Native REBUILD179 regressions. No model, optimizer or evaluation seed is used."""

import ctypes as ct
import json
import math
import unittest
from pathlib import Path

import numpy as np

from agents.reach178 import Reach
from simulation.agentd175_env import build_engine
from training.flow178 import World as Reference
from training.flow179 import ROOT, SCENARIOS, World, _bounds, engine, quantiles


def random_action(s, seed):
    # Uniform among feasible additions, for physics tests only.
    legal = Reach(s["stages"], s["nodes"])
    rng = np.random.default_rng(seed)
    x = np.zeros((22, 32), np.uint8)
    for k in range(x.size):
        if k >= 95 and x.any(1).all():
            break
        indices = np.flatnonzero(legal.allowed(x))
        if not len(indices):
            break
        x.flat[rng.choice(indices)] = 1
    if not x.any(1).all():
        raise ValueError("invalid test action")
    return x


def equal_measurements(left, right):
    if left.keys() != right.keys():
        raise AssertionError("missing physical measurements")
    for key in left:
        np.testing.assert_array_equal(left[key], right[key], err_msg=key)


class Physical179(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dll = engine()
        cls.folder = ROOT / "physical_check"
        cls.folder.mkdir(exist_ok=True)
        cls.seed = 179200

    def report(self, name, data):
        path = self.folder / (name + ".json")
        path.write_text(json.dumps(dict(engine=Path(self.dll).name, **data),
                                   indent=2, allow_nan=False), "utf8")

    def test_native_histogram(self):
        with World(self.dll, self.seed, 1) as w:
            fn = w._sim.native.dll.rebuild160_latency_bucket
            fn.argtypes = [ct.c_double]
            for seconds in [0, 2.**-20, .001, .25, .9999, 250, 10000, 2.**24]:
                lo, hi = _bounds(fn(seconds))
                self.assertTrue(lo <= seconds < hi)
                if lo:
                    self.assertLessEqual((hi-lo)/lo, 1/1024)
            h = {str(fn(t)): n for t, n in ((1, 950), (2, 40), (3, 9), (4, 1))}
            q = quantiles(h)
            for idx, name in enumerate(("p95", "p99", "p999"), 1):
                self.assertEqual(q[name+"_s_lower"], idx)
            self.assertEqual(w.latencies()["count"], 0)

    def test_real_backlog_fork_restore_and_reference(self):
        # Compile the existing uninstrumented P3 reference from the same source
        # tree. No model or cached legacy binary enters this comparison.
        ref = build_engine(output_dir=ROOT, reference=True)
        state = self.folder / "warm.bin"
        with World(self.dll, self.seed, 3) as live, Reference(ref, self.seed, 2) as cold:
            first = random_action(live.observe(), self.seed)
            equal_measurements(live.step(first), cold.step(first))
            start = live.metrics()
            self.assertGreater(start["pending"], 0)
            self.assertGreater(start["age"], 0)
            live.save(state)
            with self.assertRaises(ValueError):
                live.fork(periods=1)
            with self.assertRaises(ValueError):
                live.fork(periods=4)
            with World.load(self.dll, state) as restored, live.fork(periods=2) as short:
                self.assertEqual(start, restored.metrics())
                self.assertEqual(live.latencies(), restored.latencies())
                self.assertEqual(live.latencies(), short.latencies())
                for other in (cold, short, restored):
                    equal_measurements(live.observe(), other.observe())
                action = random_action(live.observe(), self.seed+1)
                scored = short.step(action)
                self.assertEqual(live.metrics(), start)
                equal_measurements(scored, cold.step(action))
                self.assertTrue(scored["done"])
                self.assertEqual(scored["pending"], 0)
                self.assertGreater(scored["tail"], 0)
                self.assertAlmostEqual(scored["cost"], scored["delay"]-start["delay"]
                                       -start["age"], delta=1.e-4)
                ordinary = live.step(action)
                equal_measurements(ordinary, restored.step(action))
                self.assertEqual(live.fingerprint(), restored.fingerprint())
                self.assertEqual(live.fingerprint()[0], short.fingerprint()[0])
                self.assertEqual(live.fingerprint()[0], cold.fingerprint()[0])
                for name in ("boundary_dwell", "bins", "od", "served", "columns",
                             "interference", "completed_stage", "boundary_pending"):
                    np.testing.assert_array_equal(scored[name], ordinary[name], err_msg=name)
                self.assertAlmostEqual(scored["cost"]-ordinary["cost"], scored["tail"],
                                       delta=1.e-5)
                self.assertGreater(ordinary["pending"], 0)
                self.assertFalse(ordinary["done"])
                q = short.latencies()
                self.assertEqual(q["count"], scored["completed"])
                final = random_action(live.observe(), self.seed+2)
                equal_measurements(live.step(final), restored.step(final))
                self.assertEqual(live.latencies(), restored.latencies())
                self.assertEqual(live.fingerprint(), restored.fingerprint())
                self.assertEqual(live.metrics()["pending"], 0)
                self.report("accounting", dict(seed=self.seed, start=start,
                    ordinary_pending=ordinary["pending"], scored=short.metrics(),
                    short_cost=scored["cost"], tail=scored["tail"],
                    continued=live.metrics(), short_quantiles=q,
                    reference=Path(ref).name, exact_observations=True,
                    exact_resume=True, exact_external_stream=True))

    def test_external_scenarios(self):
        result = {}
        for name in SCENARIOS:
            with World(self.dll, self.seed, 2, scenario=name) as w:
                nodes = w.observe()["nodes"]
                if name == "base":
                    original = nodes
                if name in ("resource", "joint"):
                    np.testing.assert_array_equal(nodes[:, 1], original[:, 1])
                    np.testing.assert_array_equal(nodes[:, 2], np.roll(original[:, 2], -9))
                    self.assertFalse(np.array_equal(nodes[:, 0], original[:, 0]))
                else:
                    np.testing.assert_array_equal(nodes, original)
                y = w.step(random_action(w.observe(), self.seed+11))
                result[name] = dict(arrivals=y["arrived"], fingerprint=w.fingerprint()[0],
                                    pending=y["boundary_pending"], cpu_sum=nodes[:, 0].sum())
                if name == "joint":
                    state = self.folder / "joint.bin"
                    w.save(state)
                    with World.load(self.dll, state) as restored:
                        self.assertEqual(restored.scenario, name)
                        equal_measurements(w.observe(), restored.observe())
                        action = random_action(w.observe(), self.seed+12)
                        equal_measurements(w.step(action), restored.step(action))
                        self.assertEqual(w.latencies(), restored.latencies())
        self.assertEqual(result["base"]["fingerprint"], result["resource"]["fingerprint"])
        self.assertNotEqual(result["base"]["fingerprint"], result["demand"]["fingerprint"])
        self.assertEqual(result["base"]["arrivals"], result["demand"]["arrivals"])
        self.assertGreater(result["joint"]["arrivals"], result["base"]["arrivals"])
        self.report("scenarios", dict(seed=self.seed, scenes=result))


if __name__ == "__main__":
    unittest.main()
