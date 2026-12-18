"""Windows remote checks using archives and empty checkpoints only."""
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
from training.paired import read
from training.prefix_run import run_prefix
from training.remote_report import acceptance, bundle, update_summary
from training.rollout import atomic, cohort
from training.trajectory import Lane


class RemoteMatching(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.plan = remote.protocol(matching=True)
        cls.cfg = cls.plan["lines"]["seed-490000"]
        cls.dll, cls.cat, cls.base = remote.load_inputs(remote.MATCH_FIXTURES/"engine.dll", True)
        cls.work = remote.MATCH_ROOT/"engineering"
        cls.work.mkdir(parents=True, exist_ok=True)

    def setUp(self):
        tmp = TemporaryDirectory(dir=self.work)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_schedule_and_engine_isolation(self):
        self.assertIsNone(self.base)
        with self.assertRaisesRegex(RuntimeError, "checksum"):
            remote.load_inputs(remote.FIXTURES/"engine.dll", True)
        self.assertEqual(self.plan["streams"], 106803)
        self.assertEqual(self.plan["periods_per_line"]*3, 124992)
        self.assertEqual(self.plan["tails_per_line"]*3, 744)
        self.assertNotIn("r0_sha256", self.plan)
        self.assertEqual(self.plan["versions"], list(range(0, 1009, 168)))
        for i, cfg in enumerate(self.plan["lines"].values()):
            self.assertEqual(cfg["model_seed"], 490000+i)
            self.assertEqual(cohort(cfg, "train", 23)[-1].seed, 49000000+i*10000+191*16)
            self.assertEqual(cohort(cfg, "eval", 0)[0].seed, 49200000+i*10000)
            self.assertTrue(cfg["matching48"])

    def test_restore_trace_state_without_simulation(self):
        args = SimpleNamespace(root=self.root, name="train", command="train", weights=None,
                               groups=24, verify=False, resume=False, until_update=0, until_boundary=0)
        with (patch.object(Lane, "open", return_value=None),
              patch("training.prefix_run.step_all", side_effect=AssertionError("must not step")),
              patch("training.prefix_run.manifest", return_value={"config": self.cfg})):
            run_prefix(args, self.cfg, self.dll, self.cat)
            args.resume = True
            run_prefix(args, self.cfg, self.dll, self.cat)
            path = self.root/"train"/"checkpoint.pt"
            saved = torch.load(path, map_location="cpu", weights_only=False)
            self.assertEqual(saved["traces"].shape[:2], (8, 2))
            self.assertIn("bilinear", saved["model"])
            self.assertIn("critic", saved)
            self.assertEqual(len(saved["optimizers"]), 2)
            saved["traces"][0, 0, 0] = 1.
            atomic(path, saved)
            with self.assertRaisesRegex(ValueError, "trace checkpoint"):
                run_prefix(args, self.cfg, self.dll, self.cat)

    def test_pilot_trace_checks(self):
        lanes = [SimpleNamespace(history=[dict(policy_version=t//4,
                       report=dict(delay=19., age=1., arrived=5)) for t in range(8)]) for _ in range(8)]
        data = dict(lanes=lanes, traces=torch.ones(8, 2, 2))
        for i in range(2):
            atomic(self.root/f"update-{i+1:03}.json", dict(index=i+1, n=32, history_size=i,
                   terminal=False, graph_grad=i, history_grad=i, trace_e=4., trace_f=4.,
                   actor_change=.1, critic_change=.1, match_grad=.2, quantity_grad=.1,
                   replay_error=1e-8, reference_s=[4.]*8))
        with patch.object(remote_line, "checkpoint", return_value=data) as load:
            remote_line.verify_pilot(self.root, True)
            load.assert_called_once_with(self.root, 8, reference_segments=3)
            data["traces"].zero_()
            with self.assertRaises(AssertionError):
                remote_line.verify_pilot(self.root, True)

    def test_resume_skips_finished_seed(self):
        spec = dict(self.plan, source_commit="synthetic", python="mock", numpy="mock", torch="mock")
        atomic(self.root/"run.json", spec)
        done = self.root/"seed-490001"
        done.mkdir()
        atomic(done/"status.json", dict(stage="complete"))
        with (patch.object(remote, "MATCH_ROOT", self.root),
              patch.object(remote, "identity", return_value=spec),
              patch.object(remote, "parallel", return_value=False) as launch,
              patch.object(remote, "export", return_value=dict(finished=False))):
            with self.assertRaisesRegex(RuntimeError, "already started"):
                remote.main(["start"], matching=True)
            remote.main(["resume", "--jobs", "2"], matching=True)
            launch.assert_called_once_with(["seed-490000", "seed-490002"], 2, False, matching=True)

    def test_seven_evaluations_no_control(self):
        train = self.root/"train"
        train.mkdir()
        atomic(train/"checkpoint.pt", dict(tick=8, group=0))
        atomic(self.root/"pilot.json", dict(verified=True))
        calls = []
        panel = cohort(self.cfg, "eval", 0)
        def run(args, cfg, *unused, fixed, on_commit):
            self.assertIsNone(fixed)
            calls.append(args.name)
            folder = self.root/args.name
            folder.mkdir(exist_ok=True)
            if args.weights:
                self.assertEqual(args.weights.name, args.name.replace("eval-", "policy-")+".pt")
            atomic(folder/"results.json", dict(groups_done=args.groups, periods=args.groups*168*8,
                                                updates=1008 if args.command == "train" else 0))
        def group(path):
            ms = 1000. if path.parent.name == "eval-000" else 900.
            return dict(mean_ms=ms, performance_reward_s=-ms/1000, trajectories=[
                dict(seed=l.seed, policy_seed=l.policy_seed, external_sha256=str(l.seed),
                     arrived=1, delay_s=ms/1000, mean_ms=ms) for l in panel])
        with (patch.object(remote_line, "run_prefix", side_effect=run),
              patch.object(remote_line, "summarize_group", side_effect=group),
              patch.object(remote_line, "behavior", return_value={}),
              patch.object(remote_line, "digest", return_value="mock"),
              patch.object(remote_line, "verify_training") as verify):
            remote_line.run_line(self.root, self.cfg, self.plan["versions"], self.dll, self.cat, None)
            verify.assert_called_once_with(train, 24, matching=True)
        self.assertEqual(calls, ["train"]+[f"eval-{v:03}" for v in self.plan["versions"]])
        verdict = read(self.root/"acceptance.json")
        self.assertTrue(verdict["comparisons"]["learning"]["passed"])
        self.assertFalse(verdict["comparisons"]["longer"]["passed"])
        self.assertNotIn("fixed", verdict["comparisons"])
        rows = {v: read(self.root/f"frozen-{v}.json") for v in self.plan["versions"]}
        rows[504]["trajectories"][1]["external_sha256"] = "changed"
        with self.assertRaisesRegex(RuntimeError, "unpaired"):
            acceptance(rows, self.plan["versions"], matching=True)

    def test_compact_evidence_and_reward_sign(self):
        u = dict(index=1, terminal=True, advantages=[[.1]], reference_s=[4.],
                 rewards=[[2.]], values=[[2.]], per_stage=[4]*22, ram_ssd=[.7,.6])
        self.assertEqual(update_summary(u, matching=True)["last_rmse"], 0.)
        folder = self.root/"seed-490000"/"train"
        folder.mkdir(parents=True)
        atomic(folder/"update-001.json", u)
        (folder/"policy-001.pt").write_bytes(b"local only")
        state = {k: dict(stage="pending") for k in self.plan["lines"]}
        state["seed-490000"] = dict(stage="training", training=dict(updates=1, group=0))
        self.assertFalse(bundle(self.root, self.plan, state)["finished"])
        with ZipFile(self.root/"REBUILD49-analysis.zip") as z:
            self.assertIsNone(z.testzip())
            self.assertTrue(all(n.endswith(".json") and "R0" not in n for n in z.namelist()))
            saved = json.loads(z.read("seed-490000/updates.json"))[0]
            np.testing.assert_equal(saved["per_stage"], u["per_stage"])
            self.assertEqual(saved["ram_ssd"], u["ram_ssd"])

    def test_complete_three_line_bundle(self):
        states = {}
        for name in self.plan["lines"]:
            folder = self.root/name
            folder.mkdir()
            states[name] = dict(stage="complete", training=dict(updates=1008, group=24))
            atomic(folder/"acceptance.json", dict(comparisons=dict(
                learning=dict(passed=True), longer=dict(passed=name != "seed-490002"))))
            for v in self.plan["versions"]:
                atomic(folder/f"frozen-{v}.json", dict(mean_ms=1000-v/10))

        def synthetic_read(path):
            if path.name.startswith("update-"):
                i = int(path.stem.split("-")[1])
                return dict(index=i, terminal=i%42 == 0, advantages=[[1.]], reference_s=[4.],
                            rewards=[[1.]], values=[[1.]], per_stage=[5]*22, ram_ssd=[.8,.7])
            if path.name.startswith("train-"):
                return dict(group=int(path.stem.split("-")[1]), performance_reward_s=-5.)
            return read(path)

        with patch("training.remote_report.read", side_effect=synthetic_read):
            result = bundle(self.root, self.plan, states)
        self.assertTrue(result["finished"])
        self.assertEqual(result["all_passed"], dict(learning=True, longer=False))
        with ZipFile(self.root/"REBUILD49-analysis.zip") as z:
            self.assertEqual(sum("frozen-" in name for name in z.namelist()), 21)
            for name in states:
                self.assertEqual(len(json.loads(z.read(f"{name}/updates.json"))), 1008)
                self.assertEqual(len(json.loads(z.read(f"{name}/groups.json"))), 24)
