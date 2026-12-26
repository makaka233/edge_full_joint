"""Physical smoke only. Test matrices never feed an Agent-D training run."""
import json
import math
import os
import time
import unittest
import uuid

import numpy as np

from simulation.agentd_env import AgentDEnv, OUTPUT, PERIOD, build_engine


def fixture(obs, seed):
    """A different legal hardware assignment for each test step."""
    rng = np.random.default_rng(seed)
    nodes = obs["nodes"]
    stages = obs["stages"]
    x = np.zeros((22, 32), np.uint8)
    for i in np.argsort(-stages[:, 7]):
        possible = np.flatnonzero((nodes[:, 2] >= stages[i, 7]) & ~x.any(0))
        x[i, rng.choice(possible)] = 1
    return x


@unittest.skipUnless(os.environ.get("AGENTD173_NATIVE_TESTS") == "1",
                     "set AGENTD173_NATIVE_TESTS=1 to build and exercise the native engine")
class TestAgentDEnvironment(unittest.TestCase):
    def test_live_clocks_feedback_and_settlement(self):
        dll = build_engine()
        seed = 173271
        log = OUTPUT / f"native_smoke_{seed}_{uuid.uuid4().hex[:8]}.jsonl"
        print(f"evidence: {log}", flush=True)
        with AgentDEnv(dll, seed, periods=2) as env, log.open("x", encoding="utf8") as fp:
            o = env.observe()
            self.assertEqual(o["history"].shape, (24, 32, 8))
            self.assertEqual(o["valid"].sum(), 0)
            self.assertFalse(o["previous"].any())
            self.assertEqual(o["nodes"][:, 1].sum(), 864)
            self.assertEqual(o["nodes"][:, 2].sum(), 13504)
            self.assertEqual(o["routes"].shape, (32, 32, 104))
            with self.assertRaises(RuntimeError):
                env.step(np.zeros((22, 32), np.uint8))
            with self.assertRaises(ValueError):
                env.step(np.full((22, 32), .5))
            self.assertEqual(env.native.report().time, 0)
            costs = []
            for t in range(2):
                x = fixture(o, seed+t)
                start = time.monotonic()
                row = env.step(x)
                elapsed = time.monotonic()-start
                f = row.pop("feedback")
                record = dict(**row, t=t, seed=seed, dll=dll.name, elapsed_s=elapsed,
                              dispatch=f[:704].sum(), link_mbit=f[704:2992].sum(),
                              busy_s=f[2992:3128].sum(), residual_s=f[3128:].sum())
                print(json.dumps(record), file=fp, flush=True)
                print(record, flush=True)
                self.assertEqual(row["done"], t == 1)
                self.assertGreater(row["arrived"], 0)
                self.assertEqual(row["completed"]+row["pending"], row["arrived"])
                self.assertEqual(f.shape, (3296,))
                self.assertGreater(f[704:2992].sum(), 0)
                self.assertGreater(f[2992:3128].sum(), 0)
                self.assertTrue(np.all(f[:704].reshape(22, 32)[x == 0] == 0))
                costs.append(row["cost"])
                if t == 0:
                    o = env.observe()
                    self.assertEqual(o["valid"].sum(), 8)
                    self.assertEqual(round(o["history"].sum()*900), row["arrived"])
                    np.testing.assert_array_equal(o["previous"], x)
                    np.testing.assert_allclose(o["residual"], f[3128:], rtol=0, atol=1.e-8)
                    np.testing.assert_allclose(f[2992:3128], env.native.resource_times()[0])
                    self.assertEqual(row["time"], PERIOD)
                    self.assertEqual(row["tail"], 0)
            self.assertEqual(row["pending"], 0)
            self.assertGreaterEqual(row["time"], 2*PERIOD)
            self.assertTrue(math.isclose(sum(costs), row["delay"], rel_tol=1.e-7))
            self.assertEqual(env.native.audit()["marks"], row["arrived"])
            with self.assertRaises(RuntimeError):
                env.step(x)
