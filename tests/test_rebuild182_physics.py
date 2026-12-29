"""Short, model-free tests of hardware-adjusted P3, work, carry and replay."""
import ctypes as ct
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from agents.reach178 import Reach
from simulation.agentd175_env import build_engine
from training.environment import DoublePtr, checked
from training.flow181 import World as Ordinary
from training.flow182 import ROOT, World, engine


def _layout(s, seed):
    """Random physical test matrix. Never used as a training example."""
    x = np.zeros((22, 32), dtype=np.uint8)
    rng = np.random.default_rng(seed)
    legal = Reach(s["stages"], s["nodes"])
    while True:
        candidates = np.flatnonzero(legal.allowed(x))
        if not len(candidates):
            break
        x.flat[rng.choice(candidates)] = 1
    if not x.any(axis=1).all():
        raise ValueError("Coverage failed")
    return x


def same(a, b):
    if a.keys() != b.keys():
        raise AssertionError("Incompatible physical measurements")
    for k in a:
        np.testing.assert_array_equal(a[k], b[k], err_msg=k)


def work_ledger(world):
    native = world._sim.native
    fn = native.dll.agentd182_work
    fn.argtypes = [ct.c_void_p, DoublePtr, ct.c_size_t]
    out = np.empty((2, 32))
    checked(fn(native.handle, out.ctypes.data_as(DoublePtr), out.size))
    return out


def replay_first_p3(state, x, sample):
    """Reconstruct the frozen scheduler from passive samples, in a single frame."""
    stages, routes = state["stages"], state["routes"]
    capacity = state["nodes"][:, 0]
    times = (routes/state["links"][:, 2]).sum(2)
    work = stages[:, 3:4]*state["factor"]
    inputs = stages[:, 4]
    path = times[None, :, :]*inputs[:, None, None]
    eligible = np.where(x[:, None, :], path+(work/capacity)[:, None, :], np.inf)
    following = np.zeros_like(work)
    before_final = np.flatnonzero(stages[:, 1]+1 < stages[:, 2])
    following[before_final] = eligible[before_final+1].min(2).astype(np.float32)
    i, origin, destination = sample[:, :3].astype(int).T
    np.testing.assert_array_equal(sample[:, 3], work[i, destination])
    np.testing.assert_array_equal(sample[:, 4], inputs[i])

    def p3_float(value, scale):
        return (np.float32(value/scale)*np.float32(scale)).astype(np.float64)

    queued = p3_float(sample[:, 5:37]*capacity, 20.)
    hops = p3_float(sample[:, 37:69], 20.)
    local = (queued+p3_float(work[i], 2.))/p3_float(capacity, 20.)
    wire = np.float32(path[i, origin]).astype(float)*(1.+.06*hops)
    score = local+wire+.45*following[i]
    selected = np.where(x[i], score, np.inf).argmin(1)
    np.testing.assert_array_equal(selected, destination)
    return len(sample)


class Physical182(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dll = engine()
        cls.folder = ROOT/"physics"
        cls.folder.mkdir(exist_ok=True)

    def evidence(self, name, **data):
        record = dict(dll=self.dll.name, dll_sha256=hashlib.sha256(self.dll.read_bytes()).hexdigest(),
                      test_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), **data)
        (self.folder/(name+".json")).write_text(json.dumps(record, indent=2, allow_nan=False), "utf8")

    def test_factor_inventory_and_paths(self):
        seeds = list(range(182071, 182079))
        signatures, capacities, ram, ssd = set(), set(), set(), set()
        for seed in seeds:
            with World(self.dll, seed, 2) as flow, World(self.dll, seed, 2, mode=0) as off:
                s, base = flow.observe(), off.observe()
                f = s["factor"]
                self.assertEqual(f.dtype, np.float64)
                self.assertEqual(f.shape, (22, 32))
                np.testing.assert_array_equal(base["factor"], np.ones_like(f))
                np.testing.assert_array_equal(np.sort(f, axis=1),
                                              np.tile(np.repeat([.25, .625, 1.], [8, 8, 16]), (22, 1)))
                np.testing.assert_array_equal(np.unique(f.T, axis=0, return_counts=True)[1], [8]*4)
                signatures.add(flow.factor_digest)
                links = s["links"]
                np.testing.assert_array_equal(links[::2], links[1::2][:, [1, 0, 2]])
                scale = links[:, 2]/base["links"][:, 2]
                self.assertTrue(np.isin(scale, np.arange(9, 16)/10).all())
                capacities.add(tuple(links[:, 2]))
                length = (s["routes"]/links[:, 2]).sum(2)
                u, v = links[:, :2].astype(int).T
                graph = np.full((32, 32), np.inf)
                np.fill_diagonal(graph, 0.)
                graph[u, v] = 1./links[:, 2]
                for k in range(32):
                    graph = np.minimum(graph, graph[:, k, None]+graph[k, None, :])
                np.testing.assert_allclose(length, graph, rtol=1.e-13)
                incidence = np.eye(32)[u]-np.eye(32)[v]
                np.testing.assert_array_equal(s["routes"] @ incidence,
                                              np.eye(32)[:, None]-np.eye(32)[None])
                ram.add(tuple(s["nodes"][:, 1]))
                ssd.add(tuple(s["nodes"][:, 2]))
                layout = _layout(s, seed)
                flow._sim.native.validate_layout(layout)
                with self.assertRaises(RuntimeError):
                    flow._sim.native.validate_layout(np.ones_like(layout))
                with self.assertRaises(RuntimeError):
                    flow._sim.native.validate_layout(np.zeros_like(layout))
                self.assertEqual(flow.metrics()["time"], 0.)
        self.assertTrue(all(len(item) == len(seeds) for item in (signatures, capacities, ram, ssd)))
        self.evidence("inventory", seeds=seeds, hardware_tables=len(signatures),
                      paths=1024*len(seeds), bandwidth_profiles=len(capacities),
                      ram_profiles=len(ram), ssd_profiles=len(ssd))

    def test_hardware_and_continuation(self):
        seed = 182071
        with World(self.dll, seed, 2) as flow, tempfile.TemporaryDirectory(dir=self.folder) as tmp:
            s = flow.observe()
            x = _layout(s, seed)
            y = flow.step(x)
            ns = flow.observe()
            count = replay_first_p3(s, x, y["p3"])
            self.assertGreater(count, 0)
            # No old arrivals in frame zero. Summing all stage dispatches
            # independently accounts for CPU submissions and wired commitments.
            all_work = s["stages"][:, 3:4]*s["factor"]
            expected = (y["od"].sum(1)*all_work).sum(0)
            submitted, inflight = work_ledger(flow)
            actual = submitted+inflight
            np.testing.assert_allclose(actual, expected, rtol=1.e-12, atol=1.e-9)
            np.testing.assert_array_equal(ns["factor"], s["factor"])
            carry = ns["carry"][:, :32]
            np.testing.assert_allclose(carry[..., 3]*ns["nodes"][:, 0], carry[..., 2]*all_work,
                                       rtol=1.e-12, atol=1.e-10)
            np.testing.assert_allclose(inflight, (carry[..., 2]*all_work).sum(0),
                                       rtol=1.e-12, atol=1.e-10)
            self.assertGreater(inflight.sum(), 0.)
            self.assertGreater(y["pending"], 0)
            state = Path(tmp)/"warm.bin"
            flow.save(state)
            action = _layout(ns, seed+1)
            with flow.fork() as sibling, World.load(self.dll, state) as restored:
                for other in (sibling, restored):
                    same(ns, other.observe())
                    np.testing.assert_array_equal(work_ledger(other), work_ledger(flow))
                    self.assertEqual(other.factor_digest, flow.factor_digest)
                final = flow.step(action)
                for other in (sibling, restored):
                    same(final, other.step(action))
                    self.assertEqual(other.fingerprint(), flow.fingerprint())
                    self.assertEqual(other.latencies(), flow.latencies())
                    np.testing.assert_array_equal(work_ledger(other), work_ledger(flow))
            self.assertTrue(final["done"])
            self.assertEqual(final["arrived"], final["completed"])
            self.assertEqual(final["pending"], 0)
            self.assertEqual(work_ledger(flow)[1].sum(), 0.)
            self.evidence("continuation", seed=seed, p3_sample_count=count,
                          first_arrived=y["arrived"], first_pending=y["pending"],
                          inflight_gcycles=float(inflight.sum()), factor=flow.factor_digest,
                          max_cpu_gcycles_error=float(np.abs(expected-actual).max()),
                          requests=final["arrived"], completed=final["completed"],
                          first_cost_s=y["cost"], final_cost_s=final["cost"], tail_s=final["tail"],
                          network=flow.network_digest, fingerprint=flow.fingerprint(),
                          fork_exact=True, disk_restore_exact=True)

    def test_mode_zero_matches_181b(self):
        reference = build_engine(output_dir=ROOT, study181=True, finite181=True)
        seed = 182081
        with Ordinary(reference, seed, 1, mode=0) as old, World(self.dll, seed, 1, mode=0) as off:
            observed = off.observe()
            np.testing.assert_array_equal(observed.pop("factor"), np.ones((22, 32)))
            same(old.observe(), observed)
            x = _layout(observed, seed)
            old_result = old.step(x)
            same(off.step(x), old_result)
            self.assertEqual(old.fingerprint(), off.fingerprint())
            self.assertEqual(old.latencies(), off.latencies())
            self.evidence("mode0", reference=reference.name, seed=seed,
                          requests=old_result["arrived"], fingerprint=old.fingerprint(),
                          exact=True)


if __name__ == "__main__":
    unittest.main()
