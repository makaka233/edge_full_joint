"""Offline REBUILD68 checks. No environment advance or parameter update."""
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import torch

from agents.deployment.global_graph import (conditional_distribution, draw, GlobalActor,
                                            preference_summary, replay)
from agents.deployment.global_mask import END
from training.global_rollout import Lane, evidence
from training.global_update import update
from training.rebuild58 import TRIALS, models, optimizers, plan, read
from training.rebuild62_report import bundle, progress
from training.rollout import atomic, digest


TRIAL = TRIALS["rebuild68"]


class ConditionalPolicy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        TRIAL.run.parent.mkdir(parents=True, exist_ok=True)
        cls.cfg = read(TRIAL.config)
        cls.dll, cls.catalog, cls.routes = TRIAL.load()

    def setUp(self):
        torch.manual_seed(self.cfg["model_seed"])
        tmp = TemporaryDirectory(dir=TRIAL.run.parent)
        self.addCleanup(tmp.cleanup)
        self.run = Path(tmp.name)/"first"
        self.folder = self.run/"train"
        self.folder.mkdir(parents=True)
        self.lane = Lane(0, self.dll, self.cfg, False)
        self.addCleanup(self.lane.close)
        self.actor, self.critic = models(self.cfg, self.catalog, self.routes)

    def test_conditional_marginals_and_derivatives(self):
        mask = torch.zeros(3, 22, 32, dtype=torch.bool)
        mask[:2, 0, :2] = True
        mask[:2, 1, :3] = True
        host = torch.zeros(3, 22, 32)
        host[0, 0, :2] = torch.tensor([2., -2.])
        host.requires_grad_()
        stage = torch.zeros(3, 22, requires_grad=True)
        stop = torch.zeros(3, requires_grad=True)
        lp = conditional_distribution(stage, host, stop, mask, torch.tensor([False, True, True]))
        p = lp.detach().exp().numpy()
        np.testing.assert_allclose(p.sum(1), 1.)
        self.assertEqual(np.count_nonzero(p[:, :END]), 10)
        np.testing.assert_allclose(p[:, END], [0., 1/23, 1.])
        np.testing.assert_allclose(p[0, :END].reshape(22, 32).sum(1)[:2], [.5, .5])
        self.assertAlmostEqual(p[0, 0]/p[0, 1], np.exp(4))
        (lp[0, 0]+lp[1, END]+lp[2, END]).backward()
        torch.testing.assert_close(stage.grad[0, :2], torch.tensor([.5, -.5]))
        self.assertEqual(host.grad[0, 1:].abs().sum().item(), 0.)
        self.assertAlmostEqual(host.grad[0, 0, 0].item(), 1-2*p[0, 0])
        self.assertTrue(torch.isfinite(host.grad).all())
        torch.testing.assert_close(stop.grad, torch.tensor([0., 22/23, 0.]))
        summary = preference_summary(p[:, :-1])
        self.assertEqual(summary["stage"]["choices"], 2)
        self.assertAlmostEqual(summary["stage"]["tv"], 0.)
        self.assertGreater(summary["host"]["tv"], 0.)
        self.assertIsNone(preference_summary(p[2:, :-1])["stage"]["tv"])

    def test_initial_path_and_resource_totals(self):
        step = self.lane.begin(self.actor, self.catalog, 0)
        old = GlobalActor(self.catalog, self.routes)
        path = step["path"]
        other = draw(old, self.catalog, step["observation"], step["frame"],
                     np.random.default_rng([self.cfg["model_seed"], self.lane.seed, 1, 58]))
        self.assertEqual(path["actions"], other["actions"])
        np.testing.assert_allclose(path["logs"], other["logs"], atol=1e-12)
        stats = path["stats"]
        policy = stats["policy"]
        np.testing.assert_array_equal(policy["stage_counts"], path["layout"].sum(1))
        capacity = step["frame"][32:96].reshape(2, 32).sum(1)
        counts = np.asarray(policy["coverage_counts"])
        self.assertTrue(np.all(counts > 0))
        self.assertEqual(counts.sum(), stats["coverage"])
        np.testing.assert_allclose(policy["coverage_free_gib"],
                                   capacity-counts @ self.catalog.stages[:, 6:])
        used = path["layout"].sum(1) @ self.catalog.stages[:, 6:]
        np.testing.assert_allclose(policy["free_gib"], capacity-used)
        for key in ("stage", "host"):
            self.assertLess(policy["before"][key]["tv"], 1e-12)
        self.assertLessEqual(stats["replicas"], 222)
        path["masks"][0, 0] ^= 1
        with self.assertRaisesRegex(RuntimeError, "mask"):
            replay(self.actor, self.catalog, step["observation"], step["frame"], path)

    def test_optimizer_groups(self):
        opts = optimizers(self.cfg, self.actor, self.critic)
        slow, fast = opts[0].param_groups
        self.assertEqual([slow["lr"], fast["lr"], opts[1].param_groups[0]["lr"]],
                         [.0003, .0015, .001])
        self.assertEqual({id(p) for p in fast["params"]},
                         {id(self.actor.stage_score.weight), id(self.actor.host_score.weight)})
        params = slow["params"] + fast["params"]
        self.assertEqual(len(params), len(set(map(id, params))))
        self.assertEqual(set(map(id, params)), set(map(id, self.actor.parameters())))
        self.assertFalse(set(map(id, params)) & set(map(id, self.critic.parameters())))
        with self.assertRaises(RuntimeError):
            GlobalActor(self.catalog, self.routes).load_state_dict(self.actor.state_dict())

    def test_cold_start_restoration(self):
        # Match the CLI process. Other suites may already have serialized a
        # native checkpoint before the first lazy Adam import on Windows.
        code = ("import json,torch; from training.rebuild58 import TRIALS,read,check_runtime; "
                "t=TRIALS['rebuild68']; torch.set_num_threads(1); torch.manual_seed(580000); "
                "print(json.dumps(check_runtime(t,read(t.config))))")
        output = subprocess.check_output([sys.executable, "-B", "-c", code], text=True)
        self.assertEqual(json.loads(output)["zero_period_restored_lanes"], 8)

    def test_nonzero_scores_and_replay(self):
        # Nonzero synthetic weights exercise the graph Jacobian without Adam.
        with torch.no_grad():
            self.actor.host_score.weight.uniform_(-.05, .05)
            self.actor.stage_score.weight.uniform_(-.05, .05)
            self.critic.value[-1].weight.fill_(.01)
        s = self.lane.begin(self.actor, self.catalog, 0)
        obs, frame = s["observation"], s["frame"]
        x, mask, lp, err = replay(self.actor, self.catalog, obs, frame, s["path"])
        self.assertLess(err, 2e-6)
        y = self.critic(self.critic.prepare(obs, frame), x, mask, 1.)
        self.assertEqual(tuple(y.shape), (len(lp), 1))
        (-lp.sum()+y.mean()).backward()
        for net in (self.actor, self.critic):
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in net.parameters()))
            self.assertGreater(sum(p.grad.norm().item() for p in net.graph.parameters()), 0.)

    def test_synthetic_batch_and_archive(self):
        opts = optimizers(self.cfg, self.actor, self.critic)
        step = self.lane.begin(self.actor, self.catalog, 0)
        block = [dict(step, period=j+1, cost=c, failed=missing, missing=missing)
                 for j, (c, missing) in enumerate(((.25, False), (5., False),
                                                  (20., True), (.01, True)))]
        # Same path, four synthetic labels. No next-state reads, no optimizer step.
        with patch("training.global_update.successor_cost", side_effect=AssertionError), \
                patch("training.global_update.targets", side_effect=AssertionError), \
                patch.object(torch.optim.Adam, "step", return_value=None) as mocked:
            row = update(self.actor, self.critic, opts, self.catalog, [block]*8, 0, 1.)
        self.assertEqual(mocked.call_count, 2)
        self.assertEqual(row["failures"], 16)
        for head in ("stage", "host"):
            self.assertGreater(row["actor"]["head_norms"][head], 0.)
        self.assertEqual(row["actor"]["displacement"], 0.)
        for s, label in zip(row["samples"], block*8, strict=True):
            self.assertIsNone(s["boot"])
            self.assertEqual(s["targets"], [(label["cost"], label["missing"])])
            self.assertEqual(len(s["empty_costs"]), 1)
            expected = np.log(2)-label["cost"]
            self.assertAlmostEqual(s["advantage"], min(0, expected) if label["missing"]
                                   else expected, delta=1e-5)
        row.update(version=1, batch_s=1.)
        atomic(self.run/"manifest.json", dict(config=self.cfg, deadline=0))
        atomic(self.folder/"update-001.json", row)
        atomic(self.folder/"slot-0001-0.json", evidence(block[0]))
        self.assertIn("before_stage", progress(self.run, False)["last_update"]["policy"])
        archive = bundle(self.run)
        self.assertEqual(archive.name, "REBUILD68-analysis.zip")
        with ZipFile(archive) as z:
            self.assertIsNone(z.testzip())
            slot = json.loads(z.read("train/slots.jsonl").splitlines()[0])
            self.assertNotIn("actions", slot)
            self.assertNotIn("logp", slot)
            self.assertEqual(slot["policy"], step["path"]["stats"]["policy"])
            self.assertFalse(any(name.endswith((".pt", ".state")) for name in z.namelist()))

    def test_manifest_isolation(self):
        self.assertEqual(TRIAL.config_sha, digest(TRIAL.config))
        self.assertNotEqual(TRIAL.run, TRIALS["rebuild62"].run)
        trial = replace(TRIAL, run=self.run)
        with patch("training.rebuild58.subprocess.run"), patch(
                "training.rebuild58.subprocess.check_output", return_value="test"):
            manifest = plan(False, trial)
            self.assertEqual(manifest, plan(True, trial))
            with self.assertRaisesRegex(ValueError, "changed"):
                plan(True, replace(TRIALS["rebuild62"], run=self.run))
            with self.assertRaisesRegex(ValueError, "configuration"):
                plan(True, replace(trial, config_sha="bad"))


if __name__ == "__main__":
    unittest.main()
