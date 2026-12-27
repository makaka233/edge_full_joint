"""Run with RUN_NATIVE175=1 for real 7200-second periods and settlement."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from time import perf_counter
import unittest

import numpy as np

from simulation.agentd174_env import AgentDEnv as Native174, build_engine as build174
from simulation.agentd175_env import AgentDEnv, OUTPUT, build_engine


def fixture(state, seed, fill):
    """Generate physical regression layouts without loading any policy."""
    rng = np.random.default_rng(seed)
    available = state["nodes"][:, 1:3].copy()
    demand = state["stages"][:, 6:8]
    x = np.zeros((22, 32), np.uint8)
    for i in rng.permutation(22):
        mask = (available >= demand[i]).all(axis=1) & ~x.any(axis=0)
        node = rng.choice(np.flatnonzero(mask))
        x[i, node] = 1
        available[node] -= demand[i]
    if fill:
        for j in rng.permutation(704):
            i, node = divmod(j, 32)
            if not x[i, node] and np.all(available[node] >= demand[i]):
                x[i, node] = 1
                available[node] -= demand[i]
    return x


def timed_step(env, layout):
    start = perf_counter()
    result = env.step(layout)
    return result, perf_counter() - start


@unittest.skipUnless(os.environ.get("RUN_NATIVE175") == "1", "real physical periods")
class Physical175(unittest.TestCase):
    def identical(self, actual, reference):
        for key in reference:
            np.testing.assert_array_equal(actual[key], reference[key], err_msg=key)

    def check_scheduler(self, layout, state, samples):
        # Independent vectorized P3 reconstruction for samples with matching
        # request frames. Older frames retain their original next-stage work.
        stages = state["stages"]
        cap = state["nodes"][:, 0]
        path = (state["routes"] / state["links"][:, 2]).sum(2)
        idle = (path[None] * stages[:, 4, None, None] +
                stages[:, 3, None, None] / cap)
        minimum = np.where(layout[:, None], idle, np.inf).min(2)
        future = np.where((stages[:, 1] + 1 < stages[:, 2])[:, None],
                          np.roll(minimum, -1, axis=0), 0)
        i, origin, dest = samples[:, :3].astype(int).T
        frame = (samples[:, 3] == stages[i, 3]) & (samples[:, 4] == stages[i, 4])

        def f32(x):
            return x.astype(np.float32).astype(np.float64)

        def scale(x):
            return ((x / 20).astype(np.float32) * 20).astype(np.float64)

        queued = scale(samples[:, 5:37] * cap)
        seconds = f32(path[origin] * samples[:, 4:5])
        score = ((queued + f32(samples[:, 3:4])) / scale(cap)
                 + seconds * (1 + .06 * scale(samples[:, 37:]))
                 + .45 * f32(future[i]))
        chosen = np.where(layout[i], score, np.inf).argmin(1)
        np.testing.assert_array_equal(chosen[frame], dest[frame])
        return int(frame.sum())

    def check_period(self, layout, out, previous, following):
        total = out["boundary_dwell"]
        dwell = np.c_[total[:704].reshape(22, 32), total[704:2992].reshape(22, 104)]
        dispatch = out["od"].sum(axis=1)
        np.testing.assert_array_equal(dispatch.ravel(), out["feedback"][:704])
        np.testing.assert_allclose(total.sum() + out["tail"], out["cost"], rtol=2.e-9)
        np.testing.assert_allclose(out["served"].sum(0), out["feedback"][2992:3128],
                                   rtol=2.e-9, atol=2.e-7)
        np.testing.assert_allclose(out["bins"].sum(0), dwell.sum(0), rtol=2.e-9,
                                   atol=2.e-7)
        self.assertTrue((out["columns"][:, 0] != out["columns"][:, 1]).all())
        self.assertLess(out["columns"].max(), 22)
        competition = out["interference"].sum(-1).T
        # The two columns cannot exceed the resource delay beyond own service.
        self.assertTrue((competition + out["served"] <= dwell * (1 + 2.e-9) + 2.e-7).all())
        samples = out["p3"]
        self.assertGreater(len(samples), 0)
        i, origin, dest = samples[:, :3].astype(int).T
        self.assertTrue(np.all(layout[i, dest]))
        self.assertTrue(np.all(out["od"][i, origin, dest]))
        self.assertFalse(np.any(samples[:, 5:37][layout[i] == 0]))
        self.assertFalse(np.any(samples[:, 37:][layout[i] == 0]))
        p3_checked = self.check_scheduler(layout, previous, samples)
        if following is not None:
            self.assertEqual(out["tail"], 0)
            np.testing.assert_array_equal(total, out["dwell"])
            def cpu(state):
                c = state["carry"]
                return c[:, :32, 0] + c[:, :32, 2]
            np.testing.assert_array_equal(cpu(previous) + dispatch - out["completed_stage"],
                                          cpu(following))
            c = following["carry"]
            residual = np.r_[c[:, :32, 1].sum(0), c[:, :32, 3].sum(0), c[:, 32:, 1].sum(0)]
            np.testing.assert_allclose(residual, following["residual"], atol=2.e-7)
            if previous["t"] == 0:
                # With no old frames, every assignment commits its exact work
                # and full path bytes. Capacities may change on the boundary.
                stages = previous["stages"]
                flows = np.einsum("iab,abe->ie", out["od"], previous["routes"])
                work = np.c_[dispatch * stages[:, 3:4], flows * stages[:, 4:5]]
                links = previous["links"][:, 2]
                cap = np.r_[previous["nodes"][:, 0], links]
                new_cap = np.r_[following["nodes"][:, 0], links]
                accounted = out["served"] * cap + (c[:, :, 1] + c[:, :, 3]) * new_cap
                np.testing.assert_allclose(work, accounted, rtol=2.e-9, atol=2.e-7)
                # A resource hosting just one sampled stage yields an exact
                # diagonal identity, including same-stage queue contention.
                only = ((dwell > 0).sum(0) == 1)
                measured = (out["columns"] == dwell.argmax(0)[:, None]).any(1)
                mask = only & measured
                self.assertGreater(mask.sum(), 0)
                np.testing.assert_allclose((competition + out["served"])[:, mask],
                                           dwell[:, mask], rtol=2.e-9, atol=2.e-7)
        return dict(cost=out["cost"], pending=out["pending"], tail=out["tail"],
                    sampled_p3=len(samples), verified_p3=p3_checked,
                    assignments=int(dispatch.sum()),
                    max_service_error=float(np.abs(out["served"].sum(0) -
                                                   out["feedback"][2992:3128]).max()),
                    max_bin_error=float(np.abs(out["bins"].sum(0) - dwell.sum(0)).max()))

    def test_equivalence_carry_fork_and_settlement(self):
        seed = 6900100
        lib = build_engine()
        reference = build174(OUTPUT)
        snapshot = OUTPUT / "native175_regression_6900100.bin"
        result = dict(dll=lib.name, reference=reference.name, seed=seed, periods=[])
        with (AgentDEnv(lib, seed, 3) as env, Native174(reference, seed, 3) as ref,
              ThreadPoolExecutor(max_workers=4) as pool):
            start = env.observe()
            self.identical(start, ref.observe())
            self.assertFalse(np.any(start["carry"]))
            for t in range(3):
                x = fixture(start, seed + 81 + t, t != 0)
                live = [env, ref]
                if t == 1:
                    env.save(snapshot)
                    restored = AgentDEnv(lib, seed, 3)
                    self.addCleanup(restored.close)
                    restored.restore(snapshot)
                    fork = env.fork()
                    self.addCleanup(fork.close)
                    live.extend([fork, restored])
                    for twin in live[2:]:
                        self.identical(twin.observe(), start)
                (actual, timing), (before, baseline), *twins = pool.map(
                    lambda e: timed_step(e, x), live)
                self.identical(actual, before)
                for twin, _ in twins:
                    self.identical(actual, twin)
                for other in live[1:]:
                    self.assertEqual(env.fingerprint(), other.fingerprint())
                nxt = None if actual["done"] else env.observe()
                if nxt is not None:
                    for other in live[1:]:
                        self.identical(nxt, other.observe())
                period = self.check_period(x, actual, start, nxt)
                period.update(seconds=timing, reference_seconds=baseline)
                result["periods"].append(period)
                start = nxt
            self.assertGreater(result["periods"][0]["pending"], 0)
            self.assertGreater(actual["tail"], 0)
            self.assertEqual(actual["pending"], 0)
            np.testing.assert_allclose(sum(p["cost"] for p in result["periods"]),
                                       actual["delay"], rtol=2.e-9)
            result.update(fingerprint=env.fingerprint(), equal=True)
        print(json.dumps(result), flush=True)
        (OUTPUT / "native175_regression_6900100.json").write_text(
            json.dumps(result, indent=2), encoding="utf8")


if __name__ == "__main__":
    unittest.main()
