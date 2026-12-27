"""Native REBUILD174 acceptance. Use RUN_NATIVE174=1 for real 7200 s periods."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
import os
from time import perf_counter
import unittest

import numpy as np

from simulation.agentd174_env import AgentDEnv, OUTPUT, build_engine


def matrix(state, seed, fill):
    """Only generates legal physical regression fixtures, never policy inputs."""
    rng = np.random.default_rng(seed)
    capacity = state["nodes"][:, 1:3].copy()
    demand = state["stages"][:, 6:8]
    x = np.zeros((22, 32), np.uint8)
    for s in rng.permutation(22):
        feasible = (capacity >= demand[s]).all(axis=1) & ~x.any(axis=0)
        n = rng.choice(np.flatnonzero(feasible))
        x[s, n] = 1
        capacity[n] -= demand[s]
    if fill:
        for j in rng.permutation(704):
            s, n = divmod(j, 32)
            if not x[s, n] and np.all(capacity[n] >= demand[s]):
                x[s, n] = 1
                capacity[n] -= demand[s]
    return x


@unittest.skipUnless(os.environ.get("RUN_NATIVE174") == "1", "real physical periods")
class Physical174(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib = build_engine()
        cls.ref = build_engine(reference=True)

    def assert_identical(self, a, b):
        self.assertEqual(a.keys(), b.keys())
        for key in a:
            np.testing.assert_array_equal(a[key], b[key], err_msg=key)

    def test_4x2_and_real_pair(self):
        """Compare both paths under a training-shaped concurrent workload."""
        records = {}
        for name, dll in (("ref", self.ref), ("opt", self.lib)):
            with ExitStack() as stack:
                envs = [stack.enter_context(AgentDEnv(dll, 6900200+i)) for i in range(4)]
                twin = stack.enter_context(envs[2].fork())
                order = envs+[twin]
                mats = [[matrix(env.observe(), 6900100+j*50+i, True)
                         for i, env in enumerate(order)] for j in range(2)]
                outcomes = []
                start = perf_counter()
                with ThreadPoolExecutor(max_workers=5) as pool:
                    for layouts in mats:
                        outcomes.extend(pool.map(lambda pair: pair[0].step(pair[1]),
                                                 zip(order, layouts)))
                        self.assertEqual(envs[2].fingerprint()[0], twin.fingerprint()[0])
                elapsed = perf_counter()-start
                if name == "ref":
                    baseline = outcomes
                else:
                    for a, b in zip(baseline, outcomes):
                        self.assert_identical(a, b)
                records[name] = dict(dll=dll.name, seconds=elapsed,
                                     phase="4 main x 2 + 1 branch x 2",
                                     first_pending=[o["pending"] for o in outcomes[:5]],
                                     final_pending=[o["pending"] for o in outcomes[5:]])
        records["equal"] = True
        print(json.dumps(records), flush=True)
        (OUTPUT / "native_4x2_6900200.json").write_text(
            json.dumps(records, indent=2), encoding="utf8")

    def test_real_fork_restore_and_tail(self):
        seed = 6900100
        checkpoint = OUTPUT / "regression_6900100.bin"
        start = perf_counter()
        with AgentDEnv(self.lib, seed, 3) as main, AgentDEnv(self.ref, seed, 3) as ref:
            obs = main.observe()
            x = matrix(obs, seed+81, False)
            y = matrix(obs, seed+82, True)
            with ThreadPoolExecutor(max_workers=4) as pool:
                heavy, before = pool.map(lambda env: env.step(x), (main, ref))
                self.assert_identical(heavy, before)
                self.assertEqual(main.fingerprint(), ref.fingerprint())
                self.assertGreater(heavy["pending"], 0)
                self.assert_identical(main.observe(), ref.observe())
                main.save(checkpoint)
                fork_start = perf_counter()
                with main.fork() as twin, AgentDEnv(self.lib, seed, 3) as restored:
                    fork_ms = 1000 * (perf_counter() - fork_start)
                    restored.restore(checkpoint)
                    self.assert_identical(main.observe(), restored.observe())
                    envs = main, ref, twin, restored
                    outputs = list(pool.map(lambda env: env.step(y), envs))
                    for env, value in zip(envs, outputs):
                        self.assert_identical(outputs[0], value)
                        self.assert_identical(main.observe(), env.observe())
                        self.assertEqual(main.fingerprint(), env.fingerprint())
                    # The restored path and branch both diverge from the main
                    # layout. Separate resource state, identical external stream.
                    z = matrix(obs, seed+83, True)
                    a, b, c, d = pool.map(lambda pair: pair[0].step(pair[1]),
                                          zip(envs, (y, y, z, z)))
                    self.assert_identical(a, b)
                    self.assert_identical(c, d)
                    self.assertNotEqual(a["cost"], c["cost"])
                    self.assertEqual(main.fingerprint()[0], twin.fingerprint()[0])
                    self.assertTrue(a["done"] and c["done"])
                    self.assertEqual(a["pending"] + c["pending"], 0)
                    total = heavy["dwell"] + outputs[0]["dwell"] + a["dwell"]
                    np.testing.assert_allclose(total.sum(), a["delay"], rtol=2e-9)
                    components = np.array([total[2992:].sum(), total[704:2992].sum(),
                                           total[:704].sum()])
                    elapsed = main.native.breakdown()["parts"]
                    np.testing.assert_allclose(components,
                                               [elapsed[0], sum(elapsed[1:3]), elapsed[3]],
                                               rtol=2e-9)
                    metrics = dict(dll=self.lib.name, reference=self.ref.name,
                                   seconds=perf_counter()-start, fork_ms=fork_ms,
                                   first_pending=heavy["pending"], tail=a["tail"],
                                   dwell_sum=float(total.sum()), delay=a["delay"],
                                   arrived=a["arrived"], fingerprint=main.fingerprint(),
                                   counterfactual_cost=c["cost"], cost=a["cost"])
                    print(json.dumps(metrics), flush=True)
                    (OUTPUT / "native_regression_6900100.json").write_text(
                        json.dumps(metrics, indent=2), encoding="utf8")


if __name__ == "__main__":
    unittest.main()
