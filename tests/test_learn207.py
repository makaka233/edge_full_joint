"""Training mechanics only. Mock completions are not physical evidence."""
import copy
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from agents.joint207 import Policy
from training import learn207


def _episode(seed, steps, method, folder, sha, *, policy, train_agents, trigger):
    assert steps == 2 and method == "resource" and trigger == "periodic"
    folder.mkdir()
    o = dict(ram=np.array([3., 4.]), ssd=np.array([8., 7.]), cpu=np.array([.6, .8]),
             r=np.ones(2), s=np.ones(2), biz=np.zeros(2, int), offset=np.array([0, 2]),
             inputs=np.ones(1), data=np.array([2., 0.]), open=1,
             work=np.array([[.04, .01], [.1, .2]]), backlog=np.zeros(2),
             traffic=np.zeros(2), nominal_bw=np.full(2, 100.), bw=np.full(2, 90.),
             rates=np.ones((2, 1)), sizes=np.ones((2, 1)), forecast=np.ones((2, 1)),
             region=np.arange(2), prev=None, pinned=np.zeros((2, 2), bool),
             routes=np.array([[[0, 0], [1, 0]], [[0, 1], [0, 0]]]), prop=np.zeros((2, 2)))
    if "D" in train_agents:
        o["prev"] = policy.deploy(o)
    if "T" in train_agents:
        policy.trigger(o)
    if "S" in train_agents:
        policy.dispatch(0, np.arange(2), np.arange(20, dtype=float).reshape(2, 10) / 100.)
    severe = "_000001_s" in folder.name
    return dict(all_requests=3 if severe else 1, delay_ms=2e6 if severe else 100.,
                seconds=.1, horizon=14400., tape=str(seed), stable=not severe,
                decisions=[dict(copies=np.int64(2))], meta={"open": 0})


def _rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


class TestLearning(unittest.TestCase):
    def setUp(self):
        tmp = Path("runs/results/REBUILD207")
        tmp.mkdir(parents=True, exist_ok=True)
        d = tempfile.TemporaryDirectory(dir=tmp)
        self.addCleanup(d.cleanup)
        self.folder = Path(d.name) / "training"
        state, threads = torch.get_rng_state(), torch.get_num_threads()
        self.addCleanup(torch.set_rng_state, state)
        self.addCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(1)
        torch.manual_seed(207)

    def train(self, episode, agents="DST", batch=2):
        mock = SimpleNamespace(episode=episode)
        with patch.dict(sys.modules, {"training.physical207": mock}):
            return learn207.train(self.folder, "mock", agents, 33, 2, 1, batch, 1)

    def test_batched_replay_matches_individual_scores(self):
        p = Policy()
        ref = copy.deepcopy(p)
        policy = learn207.Rollout(p, True)
        rng = np.random.default_rng(1)
        with patch.object(learn207, "_CHUNK", 3):
            for k in (1, 2, 2, 4, 5, 3):
                x = rng.random((k, 10))
                j = policy.dispatch(0, np.arange(k), x)
                ref.dispatch_logits(x).double().log_softmax(0)[j].backward()
                x.fill(np.nan)  # native storage may be overwritten between calls
        score = policy.gradients("S")["S"]
        exact = torch.cat([v.grad.flatten() for v in ref.s.parameters()]).double()
        torch.testing.assert_close(score, exact, atol=1e-5, rtol=1e-5)

    def test_weighted_scores_and_separate_evaluation(self):
        out = self.train(_episode)
        self.assertEqual(out["effective"], 1)
        self.assertEqual(out["physical_episodes"], dict(train=2, evaluation=4, without_worst=2))
        rows = _rows(self.folder / "episodes.jsonl")
        ids = lambda phase: {r["system"] for r in rows if r["phase"] == phase}
        self.assertFalse(ids("train") & ids("evaluation"))
        self.assertEqual(ids("evaluation"), ids("without_worst"))
        self.assertEqual(min(r["raw_reward"] for r in rows), -6000.)
        update, = _rows(self.folder / "updates.jsonl")
        self.assertAlmostEqual(update["delay_ms"], (100. + 3 * 2e6) / 4)
        self.assertEqual(update["stable"], 1)
        self.assertIn("effect_on_eval_ms", update)
        self.assertEqual(len(update["policy_changes"]), 2)
        for item in update["influence"]:
            self.assertTrue(all(x <= item["request_weight"] for x in item["gradient_norm"].values()))
        self.assertTrue(all(0 < x <= .050001 for x in update["delta_l2"].values()))
        checkpoint = torch.load(self.folder / "step_000001.pt", weights_only=True)
        self.assertEqual(checkpoint["effective"], 1)
        self.assertEqual(checkpoint["config"]["sha"], "mock")

    def test_deterministic_dispatch_is_no_update(self):
        def noop(*args, **kwargs):
            kwargs["policy"].dispatch(0, np.array([0]), np.ones((1, 10)))
            kwargs["train_agents"] = ""
            return _episode(*args, **kwargs)
        out = self.train(noop, agents="S", batch=1)
        self.assertEqual(out["effective"], 0)
        self.assertIsNone(out["wall_s_per_effective"])
        self.assertEqual(out["physical_episodes"]["without_worst"], 0)

    def test_open_requests_prevent_update(self):
        def unfinished(*args, **kwargs):
            row = _episode(*args, **kwargs)
            row["meta"]["open"] = 2
            return row
        with self.assertRaisesRegex(ValueError, "incomplete physical episode"):
            self.train(unfinished)
        self.assertFalse((self.folder / "step_000001.pt").exists())

    def test_unpaired_evaluation_rejected(self):
        def mismatched(*args, **kwargs):
            row = _episode(*args, **kwargs)
            if args[3].name.startswith("without_worst"):
                row["tape"] = "different external requests"
            return row
        with self.assertRaisesRegex(ValueError, "unpaired evaluation"):
            self.train(mismatched)
        self.assertFalse((self.folder / "summary.json").exists())

    def test_validation_precedes_creation(self):
        for agents, steps in (("DD", 2), ("T", 1), ("", 3)):
            with self.assertRaises(ValueError):
                learn207.train(self.folder, "mock", agents, 1, steps, 1, 1, 1)
        self.assertFalse(self.folder.exists())
