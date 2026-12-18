"""REBUILD41 offline acceptance. No environment creation, simulation or real training."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import torch

from training import remote, remote_line
from training.paired import map_layout, read
from training.prefix_run import run_prefix
from training.remote_report import (acceptance, behavior, bundle, score_diagnostics,
                                    summarize_group)
from training.rollout import atomic, cohort
from training.trajectory import Lane

TEST_ROOT = remote.ROOT/"engineering"


def synthetic_group(seeds, ms):
    rows = []
    for l in seeds:
        delay = ms*.168
        report = dict(done=True, pending=0, completed=168, arrived=168, delay=delay, time=168*7200)
        audit = dict(marks=200, fingerprint=l.seed, parts=[0, 0, 0, delay], peak=3,
                     counts=[21]*8, delay=[delay/8]*8)
        step = dict(arrivals=1, audit=audit, frame_sha="synthetic", replicas=72)
        rows.append(dict(seed=l.seed, policy_seed=l.policy_seed, mean_ms=ms,
                         report=report, steps=[step]*168))
    return dict(group=1, trajectories=rows, mean_ms=ms)


class Engineering(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        TEST_ROOT.mkdir(exist_ok=True, parents=True)
        torch.set_num_threads(1)
        cls.dll, cls.cat, cls.base = remote.load_inputs(remote.FIXTURES/"engine.dll")
        cls.plan = remote.protocol()
        cls.cfg = cls.plan["lines"]["seed-410000"]

    def setUp(self):
        d = TemporaryDirectory(dir=TEST_ROOT)
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)

    def test_schedule(self):
        self.assertEqual(len(self.plan["lines"]), 3)
        original = read(Path("configs/rebuild39.json"))
        for i, cfg in enumerate(self.plan["lines"].values()):
            self.assertEqual(cfg["model_seed"], 410000+i)
            for key, value in original.items():
                if key not in ("model_seed", "train_groups") and not key.endswith("_start"):
                    self.assertEqual(cfg[key], value)
            self.assertEqual(cohort(cfg, "train", 23)[-1].seed, 41000000+10000*i+191*16)
        self.assertEqual(self.plan["streams"], 106803)
        self.assertEqual(self.plan["periods_per_line"]*3, 129024)
        self.assertEqual(self.plan["versions"][-1], 1008)
        with patch.object(remote, "identity", return_value=dict(torch="other")):
            with self.assertRaisesRegex(RuntimeError, "mismatch"):
                remote.check_plan(dict(torch="old"))

    def test_windows_lock_and_complete_skip(self):
        lock = self.root/"worker.lock"
        with remote.exclusive(lock):
            self.assertTrue(remote.is_active(lock))
            with self.assertRaisesRegex(RuntimeError, "already active"):
                with remote.exclusive(lock):
                    self.fail()
        self.assertFalse(remote.is_active(lock))
        spec = dict(self.plan, source_commit="mock", python="mock", torch="mock", numpy="mock")
        atomic(self.root/"run.json", spec)
        done = self.root/"seed-410001"
        done.mkdir()
        atomic(done/"status.json", dict(stage="complete"))
        with (patch.object(remote, "ROOT", self.root), patch.object(remote, "identity", return_value=spec),
              patch.object(remote, "parallel", return_value=False) as launch,
              patch.object(remote, "export", return_value=dict(finished=False))):
            with self.assertRaisesRegex(RuntimeError, "already started"):
                remote.main(["start"])
            self.assertEqual(remote.main(["resume", "--jobs", "2"]), 1)
            launch.assert_called_once_with(["seed-410000", "seed-410002"], 2, False)

    def test_restore_without_simulator(self):
        # Real runner, model, optimizer serialization and manifest matching at tick zero.
        args = SimpleNamespace(root=self.root, name="train", command="train", weights=None,
                               groups=24, verify=False, resume=False, until_update=0, until_boundary=0)
        commits = []
        with (patch.object(Lane, "open", return_value=None), patch("training.prefix_run.step_all",
              side_effect=AssertionError("must not step")), patch("training.prefix_run.manifest",
              return_value={"config": self.cfg})):
            run_prefix(args, self.cfg, self.dll, self.cat,
                       on_commit=lambda *p: commits.append(p))
            self.assertEqual(commits, [(0, 0, 0)])
            args.resume = True
            run_prefix(args, self.cfg, self.dll, self.cat)
        with patch("training.prefix_run.manifest", return_value={"config": {}}):
            with self.assertRaisesRegex(ValueError, "incompatible"):
                run_prefix(args, self.cfg, self.dll, self.cat)

    def test_resume_pilot_after_first_update(self):
        train = self.root/"train"
        train.mkdir()
        torch.save(dict(tick=4, group=0), train/"checkpoint.pt")
        calls = []

        def execute(args, *unused, **kwargs):
            calls.append((args.until_update, args.resume))
            if args.until_update == float("inf"):
                raise RuntimeError("synthetic stop")
        with (patch.object(remote_line, "run_prefix", side_effect=execute),
              patch.object(remote_line, "checkpoint"), patch.object(remote_line, "verify_pilot")):
            with self.assertRaisesRegex(RuntimeError, "synthetic stop"):
                remote_line.run_line(self.root, self.cfg, self.plan["versions"], self.dll,
                                     self.cat, self.base)
        self.assertEqual(calls, [(1, True), (2, True), (float("inf"), True)])
        self.assertTrue(read(self.root/"pilot.json")["verified"])

    def test_pairing_and_degradation(self):
        rows = {}
        versions = self.plan["versions"]
        for version in [*versions, "R0"]:
            path = self.root/"group.json"
            ms = {0: 1000, 168: 950, "R0": 600}.get(version, 800)
            atomic(path, synthetic_group(cohort(self.cfg, "eval", 0), ms))
            rows[version] = summarize_group(path)
        verdict = acceptance(rows, versions)
        self.assertTrue(verdict["comparisons"]["learning"]["passed"])
        self.assertTrue(verdict["comparisons"]["longer"]["passed"])
        self.assertFalse(verdict["comparisons"]["fixed"]["passed"])
        self.assertFalse(verdict["plateau"])
        rows[168]["trajectories"][1]["external_sha256"] = "changed"
        with self.assertRaisesRegex(RuntimeError, "unpaired"):
            acceptance(rows, versions)

    def test_archived_behavior(self):
        mask = np.zeros((2, 23), bool)
        mask[:, [0, 1, 22]] = True
        lp = np.full((2, 23), -np.inf)
        lp[:, [0, 1, 22]] = np.log([.2, .6, .2])
        self.assertAlmostEqual(score_diagnostics(mask, lp)["stage_explained"], 1)
        lp[1, :2] = lp[1, :2][::-1]
        self.assertAlmostEqual(score_diagnostics(mask, lp)["stage_explained"], 0)
        frame = np.ones(157)
        frame[32:96] = self.cat.nodes[:, 1:].T.flatten()
        x = map_layout(self.base, self.cat, frame[32:64], frame[64:96])
        batch = {i: dict(frame=frame, decision=dict(layout=x, mask=mask, log_probs=lp))
                 for i in range(8)}
        with patch("training.remote_report.torch.load", return_value=batch):
            stats = behavior(self.root, self.cat, range(8), fixed=False)
        self.assertAlmostEqual(stats["policy"]["mean_continue"], .8)
        self.assertEqual(stats["replicas"], 72)
        self.assertEqual(stats["retained"], 1)

    def test_compact_package(self):
        state = {}
        for name in self.plan["lines"]:
            folder = self.root/name
            train = folder/"train"
            train.mkdir(parents=True)
            (train/"policy-1008.pt").write_bytes(b"never export")
            (train/"slot.state").write_bytes(b"never export")
            for i in range(1, 1009):
                u = dict(index=i, terminal=i%42 == 0, advantages=[[1]], reference_s=[2.],
                         rewards=[[1]], values=[[1]])
                atomic(train/f"update-{i:03}.json", u)
            for i in range(1, 25):
                atomic(folder/f"train-{i:03}.json", dict(group=i))
            for v in [*self.plan["versions"], "R0"]:
                atomic(folder/f"frozen-{v}.json", dict(mean_ms=1))
            scores = {k: dict(passed=True) for k in ("learning", "longer", "fixed")}
            atomic(folder/"acceptance.json", dict(comparisons=scores))
            state[name] = dict(stage="complete", training=dict(updates=1008, group=24))
        self.assertTrue(bundle(self.root, self.plan, state)["finished"])
        with ZipFile(self.root/"REBUILD41-analysis.zip") as archive:
            self.assertTrue(all(p.endswith(".json") for p in archive.namelist()))
            self.assertIsNone(archive.testzip())
            rows = json.loads(archive.read("seed-410000/updates.json"))
            self.assertEqual([u["index"] for u in rows], list(range(1, 1009)))
        state[name]["stage"] = "failed"
        atomic(folder/"failure-000.json", dict(reason="synthetic"))
        self.assertFalse(bundle(self.root, self.plan, state)["finished"])
        with ZipFile(self.root/"REBUILD41-analysis.zip") as archive:
            self.assertIn(name+"/failure-000.json", archive.namelist())
