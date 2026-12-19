"""Windows acceptance plumbing. No physical steps, optimizer steps or training."""
from dataclasses import replace
import json
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile
from pathlib import Path

import torch

from agents.deployment.global_mask import GlobalMask
from training.environment import Environment
from training.global_rollout import Lane, restore_checkpoint, write_checkpoint
from training.rebuild58 import CONFIG, TRIALS, plan, read, restore_reports
from training.rebuild62_report import bundle, progress
from training.remote import exclusive, is_active
from training.rollout import atomic

if __package__:
    from . import test_rebuild58
else:
    import test_rebuild58

TRIAL = TRIALS["rebuild62"]


class TestNewEngine(test_rebuild58.TestPolicy):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(5)
        dll, cls.catalog, cls.routes = TRIAL.load()
        with Environment(dll, 58000000, 168, occupancy=True) as env:
            cls.obs, cls.frame = env.observe(), env.resources()
        cls.check = GlobalMask(cls.catalog, cls.frame)

    def test_wrong_binary(self):
        with self.assertRaisesRegex(ValueError, "engine hash"):
            replace(TRIAL, expected_sha="0"*64).load()
        self.assertNotEqual(TRIAL.run, TRIALS["rebuild58"].run)


class TestRemote(unittest.TestCase):
    def setUp(self):
        TRIAL.run.parent.mkdir(parents=True, exist_ok=True)
        tmp = TemporaryDirectory(dir=TRIAL.run.parent)
        self.addCleanup(tmp.cleanup)
        self.run_dir = Path(tmp.name)/"first"
        self.folder = self.run_dir/"train"
        self.folder.mkdir(parents=True)
        self.trial = replace(TRIAL, run=self.run_dir)
        self.cfg = read(CONFIG)

    def test_manifest_and_lock(self):
        with patch("training.rebuild58.subprocess.run"), patch(
                "training.rebuild58.subprocess.check_output", return_value="fake"):
            plan(False, self.trial, preview=True)
            self.assertFalse((self.run_dir/"manifest.json").exists())
            original = plan(False, self.trial)
            self.assertEqual(original, plan(True, self.trial))
            self.assertEqual(original["deadline"]-original["start"], 21600)
            with self.assertRaises(ValueError):
                plan(False, self.trial)
        lock = self.run_dir/"run.lock"
        with exclusive(lock):
            self.assertTrue(is_active(lock))
        self.assertFalse(is_active(lock))

    def test_checkpoint_gap(self):
        dll, _, _ = self.trial.load()
        lane = Lane(0, dll, self.cfg, False)
        self.addCleanup(lane.close)
        lane.open()
        signature = lane.signature()
        for v in (1, 2):
            write_checkpoint(self.folder, v, [lane], update_record=dict(version=v))
            lane.close()
            restored = restore_checkpoint(self.folder, [lane])
            self.assertEqual(signature, lane.signature())
            restore_reports(self.run_dir, restored["generation"], restored["update_record"])
        self.assertEqual(read(self.run_dir/"pilot.json"), [dict(version=1, restored=True), dict(version=2)])

    def test_reporting(self):
        run = self.run_dir
        atomic(run/"manifest.json", dict(config=self.cfg, deadline=100))
        atomic(run/"status.json", dict(active=8, stage="training"))
        atomic(self.folder/"update-001.json", dict(
            version=1, batch_s=3, failures=1, mean_reward=-2, mean_replicas=22,
            samples=[dict(replay_error=0)], actor={}, critic={}))
        for index in (1, 5):
            atomic(self.folder/f"slot-{index:04d}-0.json", dict(
                lane=0, coverage=1, actions=[33, 704], logp=[-3,-1], stop_probs=[0,.4],
                failed=True, risk=dict(reason=2)))
        atomic(self.folder/"latest.pt", {"private": True})
        (run/"eval-0").mkdir()
        atomic(run/"eval-0"/"frozen.json", dict(results=[dict(failed=True)], history=["private"]))
        data = progress(run, False)
        self.assertFalse(data["active"])
        self.assertEqual((data["updates"], data["active_lanes"], data["frozen"]), (1, 8, [0]))
        with ZipFile(bundle(run)) as z:
            self.assertIsNone(z.testzip())
            self.assertNotIn("history", z.read("eval-0/results.json").decode())
            self.assertFalse(any(p.endswith(".pt") for p in z.namelist()))
            a, m, b, n = map(json.loads, z.read("train/slots.jsonl").splitlines())
            self.assertTrue(a["update_recorded"])
            self.assertFalse(b["update_recorded"])
            self.assertNotIn("actions", a)
            self.assertNotIn("logp", a)
            self.assertEqual(m["placement_counts"][1][1], 1)
            self.assertEqual(n["placement_counts"][1][1], 1)
            self.assertFalse(json.loads(z.read("summary.json"))["assessment_available"])
        atomic(run/"assessment.json", {"complete": True})
        with ZipFile(bundle(run)) as z:
            self.assertTrue(json.loads(z.read("summary.json"))["assessment_available"])


if __name__ == "__main__":
    unittest.main()
