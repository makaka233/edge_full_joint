"""Evaluation-only checks; no learner optimization or persisted model."""
import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from agents.actor174 import Readout
from agents.physics174 import Physical
import training.evaluate174 as ev


def _obs(t):
    nodes = np.full((32, 3), 2.)
    stages = np.zeros((22, 8))
    stages[:, 6:] = 1.
    return dict(nodes=nodes, stages=stages, t=t, history=np.zeros((24, 32, 8)),
                valid=np.ones(24, bool), previous=np.zeros((22, 32)),
                residual=np.zeros(168), links=np.zeros((104, 3)),
                routes=np.zeros((32, 32, 104)), alpha=np.ones(8), beta=np.ones(8))


class _Fake:
    def __init__(self, dll, seed, periods):
        self.seed, self.periods, self.t, self.area = seed, periods, 0, 0.

    def fork(self):
        return copy.copy(self)

    def fingerprint(self):
        return self.t + self.seed, self.t, self.t, self.t

    def observe(self):
        return _obs(self.t)

    def step(self, x):
        self.t += 1
        done = self.t == self.periods
        pending = 0 if done else 1
        arrived = self.seed * self.t
        tail = 7. if done else 0.
        cost = self.seed ** 2 + float(x[0].sum()) + tail
        self.area += cost
        return dict(cost=cost, delay=self.area, feedback=np.zeros(3296),
                    boundary_pending=1, pending=pending, tail=tail, arrived=arrived,
                    completed=arrived - pending, done=done)

    def close(self):
        pass


def _policy(phys, actor, state, obs, rng, controls):
    assert not controls
    return SimpleNamespace(x=ev._blind(obs, rng), logp=-1., order=rng.permutation(32))


class Evaluate174(unittest.TestCase):
    @patch.object(ev, "PERIODS", 12)
    @patch.object(ev, "sample", _policy)
    @patch.object(ev, "layout_logp", return_value=-1.)
    @patch.object(ev, "interventions")
    def test_realized_and_bootstrap_separate(self, interventions, _):
        import io
        obs = _obs(0)
        a = ev._blind(obs, np.random.default_rng(471))
        b = ev._blind(obs, np.random.default_rng(472))
        interventions.return_value = dict(base=a, swap=b)
        env = _Fake(None, 147, 12)
        before = env.fingerprint()
        policy = SimpleNamespace(variant="F", behavior=None, actor=None,
                                 critic=lambda values: values["t"] + 1.)
        info = ev._audit(env, policy, 147, 0, {}, obs, io.StringIO())
        self.assertEqual(set(info["swap_vs_base_by_depth"]), {2, 4, 8})
        self.assertEqual(info["extra_periods"], 16)
        self.assertEqual(before, env.fingerprint())

    def test_log_probability_forcing(self):
        threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(174)
            obs = _obs(4)
            rng = np.random.default_rng(12)
            obs["history"] = rng.random((24, 32, 8))
            obs["nodes"][:, 0] = rng.uniform(12., 27., size=32)
            obs["previous"] = ev._blind(obs, rng)
            feedback = rng.random(3296)
            for variant in ("F", "L", "S", "J"):
                with self.subTest(variant=variant):
                    policy = SimpleNamespace(behavior=Physical(), actor=Readout(variant), variant=variant)
                    state = ev.pack(obs, feedback, policy.variant)
                    self.assertEqual(float(state["joint"]), float(variant != "J"))
                    if variant == "S":
                        self.assertTrue(torch.equal(state["h"][..., 1], state["h"][..., 2]))
                    path = ev.sample(policy.behavior, policy.actor, state, obs,
                                     np.random.default_rng(1), controls=True)
                    if variant == "L":
                        for step in path.steps:
                            self.assertFalse(step.feat[:, 26:].any())
                    self.assertAlmostEqual(ev.layout_logp(policy, state, obs, path.order, path.x),
                                           path.logp, places=9)
            with self.assertRaises(ValueError):
                ev.layout_logp(policy, state, obs, path.order, np.zeros_like(path.x))

    @patch.object(ev, "PERIODS", 4)
    @patch.object(ev, "AUDIT_STEPS", (1,))
    @patch.object(ev, "sample", _policy)
    @patch.object(ev, "AgentDEnv", _Fake)
    @patch.object(ev, "layout_logp", return_value=-1.)
    def test_audit_isolation_cohort_weighting_and_exclusive_evidence(self, _):
        root = Path("runs/results/REBUILD174")
        root.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=root) as tmp:
            path = Path(tmp)
            policy = SimpleNamespace(behavior=None, actor=SimpleNamespace(variant="F"), variant="F")
            first = ev.evaluate(None, policy, [5, 13], path / "first", audit=True)
            plain = ev.evaluate(None, policy, [13, 5], path / "second")
            self.assertEqual(first["total_arrived"], 4 * 18)
            self.assertEqual(first["cost"], plain["cost"])
            self.assertEqual(first["mean_delay_s"], first["cost"] / 72)
            self.assertGreater(first["extra_periods"], 0)
            self.assertEqual(plain["extra_periods"], 0)
            for result in first["results"]:
                self.assertEqual(result["tail"], 7.)
                self.assertEqual(len(result["audits"]), 1)
                lines = (path / "first" / result["evidence"]).read_text("utf8").splitlines()
                records = list(map(json.loads, lines))
                self.assertEqual(records[-1]["event"], "complete")
                self.assertEqual(sum(r["event"] == "step" for r in records), 4)
                self.assertEqual(sum(r["cost"] for r in records if r["event"] == "step"),
                                 result["cost"])
            with self.assertRaises(FileExistsError):
                ev.evaluate(None, policy, [5], path / "first")
            with self.assertRaises(ValueError):
                ev.evaluate(None, policy, [5, 5], path / "third")


if __name__ == "__main__":
    unittest.main()
