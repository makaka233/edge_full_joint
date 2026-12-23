"""Final acceptance protocol tests with synthetic weights and mocked rollouts."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from agents.deployment.distribution import block_certificate
from training.deployment import block_evaluate, fingerprint, main, sha


class InferencePolicy(torch.nn.Module):
    def __init__(self, catalog, routes, caps, seed, *, coverage=False):
        super().__init__()
        assert coverage
        self.register_buffer("caps", torch.as_tensor(caps, dtype=torch.long))
        self.register_buffer("need", torch.ones((22, 2), dtype=torch.long))
        self.endpoint_logits = torch.nn.Parameter(torch.full((2, 22, 32), -10.))
        self.coverage_logits = torch.nn.Parameter(torch.eye(22, 32))


class CatalogEnvironment:
    def __init__(self, dll, seed, periods, *, occupancy=False):
        assert periods == 168 and occupancy

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def resources(self):
        return np.full(157, 2.)


class TestBlockEvaluate(TestCase):
    def setUp(self):
        root = Path("runs/results/REBUILD158")
        self.temp = TemporaryDirectory(prefix="evaluation-unit-", dir=root)
        self.addCleanup(self.temp.cleanup)
        self.run = Path(self.temp.name)
        self.protocol = self.run/"evaluation.json"
        self.protocol.write_bytes(Path("configs/evaluation158.json").read_bytes())
        train_cfg = json.loads(Path("configs/deployment158.json").read_bytes())
        self.training = dict(state="completed", experiment="REBUILD158", config=train_cfg,
                             commit="190b2ac35cc98bbf42a181fb539ea10a7e15183a",
                             engine=train_cfg["engine_sha256"], final={})
        for seed in train_cfg["seeds"]:
            self.save_model(seed)
        self.write_training()
        self.calls, self.now = [], 0.
        self.mode, self.stop_after_first = "risk", False
        patch("training.deployment.setup", return_value=(None, None, None)).start()
        patch("training.deployment.Environment", CatalogEnvironment).start()
        patch("agents.deployment.actor.BlockAgentD", InferencePolicy).start()
        patch("training.rollout.block_rollout", side_effect=self.rollout).start()
        patch("training.deployment.subprocess.check_output", return_value="e"*40).start()
        patch("training.deployment.time.monotonic", side_effect=lambda: self.now).start()
        self.addCleanup(patch.stopall)

    def save_model(self, seed, *, illegal=False):
        model = InferencePolicy(None, None, np.full((32, 2), 2), seed, coverage=True)
        if illegal:
            with torch.no_grad():
                model.endpoint_logits.fill_(10.)
        bits = ((model.endpoint_logits.detach() >= 0)
                | torch.nn.functional.one_hot(model.coverage_logits.argmax(-1), 32).bool()[None])
        path = self.run/f"{seed}-final.pt"
        torch.save(model.state_dict(), path)
        self.training["final"][str(seed)] = dict(weights_sha256=sha(path), fingerprint=fingerprint(model),
            certificate=block_certificate(bits, model.need, model.caps))

    def write_training(self):
        (self.run/"status.json").write_text(json.dumps(self.training), encoding="utf8")

    def row(self, seed, status):
        count = 1 if status == "risk" else 168
        steps = []
        for i in range(1, count+1):
            final = i == count
            arrived = 10 if final else 0
            completed = (10 if status == "settled" else 5) if final else 0
            pending = arrived-completed
            delay = 2. if final else 0.
            age = 50. if final and status != "settled" else 0.
            report = dict(time=i*7200., arrived=arrived, completed=completed, pending=pending,
                          delay=delay, age=age, done=final and status == "settled")
            risk = dict(time=i*7200., area=delay+age, pending=pending,
                        reason=2 if final and status == "risk" else 0)
            steps.append(dict(report=report, risk=risk))
        return dict(seed=seed, status=status, steps=steps, arrivals=arrived, pending=pending,
                    area=delay+age, seconds=count*7200., calls=count,
                    cost=None if status == "interrupted" else 1.,
                    decision_refs=[(i, 0) for i in range(count)],
                    proposal_packed=[np.packbits(np.eye(22, 32, dtype=np.uint8)).tobytes().hex()]*count)

    def rollout(self, dll, model, scenes, horizon, stream, *, frozen=False, workers=1):
        self.assertFalse(torch.is_grad_enabled())
        self.assertFalse(model.training)
        self.assertEqual((horizon, frozen, workers), (168, True, 4))
        self.calls.append((list(scenes), stream))
        status = "risk" if self.mode == "illegal" else self.mode
        rows = [self.row(seed, status) for seed in scenes]
        if self.mode == "illegal":
            rows[0].update(status="illegal", calls=0, steps=[], arrivals=0, pending=0, area=0.,
                           seconds=0., cost=2.1, illegal_violation=.1)
        if self.stop_after_first:
            self.now = 1201.
        return [], rows

    def evidence(self):
        folder = self.run/"acceptance-new"
        return (json.loads((folder/"status.json").read_bytes()),
                json.loads((folder/"results.json").read_bytes()))

    def test_fixed_population_keys_accounting_and_unique_output(self):
        folder = block_evaluate(self.run, self.protocol)
        self.assertEqual(folder, self.run/"acceptance-new")
        status, result = self.evidence()
        self.assertEqual(status["state"], "completed")
        self.assertEqual(status["research_goal"], "unmet_or_unverified")
        self.assertEqual((status["calls"], len(result["rows"])), (30, 30))
        self.assertEqual(status["training_commit"], self.training["commit"])
        self.assertEqual(status["evaluation_commit"], "e"*40)
        self.assertEqual(status["protocol_sha256"], sha(self.protocol))
        self.assertTrue(all(b["calls_before"]+b["reserved_calls"] <= 5200 for b in status["batches"]))
        expected = [(list(range(158400001, 158400009)), 15840000)]
        expected += [([158400001], 15840000+d) for d in range(1, 8)]
        self.assertEqual(self.calls, expected*2)
        for seed in (158101, 158102):
            audit = status["models"][str(seed)]
            self.assertEqual(audit["state"], "evaluated")
            self.assertEqual(audit["fingerprint"], self.training["final"][str(seed)]["fingerprint"])
            groups = result["models"][str(seed)]
            self.assertEqual(groups["new_scenarios"]["observed_episodes"], 8)
            self.assertEqual(groups["repeated_initial_scene"]["observed_episodes"], 8)
            self.assertEqual(groups["all_unique_episodes"]["observed_episodes"], 15)
            account = groups["all_unique_episodes"]["accounting"]
            self.assertEqual(account["outcomes"]["risk"], 15)
            self.assertEqual(account["pending"], 75)
            self.assertIsNone(account["full_population_end_to_end_mean_s"])
            self.assertIsNone(account["request_delay_quantiles_s"])
        with self.assertRaises(FileExistsError):
            block_evaluate(self.run, self.protocol)
        self.assertEqual(len(self.calls), 16)

    def test_budget_stop_does_not_promote_observed_subset_to_whole_population(self):
        self.mode, self.stop_after_first = "settled", True
        block_evaluate(self.run, self.protocol)
        status, result = self.evidence()
        self.assertEqual(status["state"], "budget_exhausted")
        self.assertEqual(len(result["rows"]), 8)
        self.assertEqual(sum(p["state"] == "pending" for p in status["plan"]), 22)
        self.assertEqual(len(self.calls), 1)
        own = result["models"]["158101"]
        self.assertAlmostEqual(own["new_scenarios"]["accounting"]["full_population_end_to_end_mean_s"], .2)
        self.assertIsNone(own["repeated_initial_scene"]["accounting"]["full_population_end_to_end_mean_s"])
        self.assertIsNone(result["overall"]["accounting"]["full_population_end_to_end_mean_s"])
        self.assertFalse(result["overall"]["all_planned_episodes_naturally_settled"])

    def test_uncertified_final_is_recorded_without_rollout_or_checkpoint_replacement(self):
        self.save_model(158101, illegal=True)
        self.write_training()
        block_evaluate(self.run, self.protocol)
        status, result = self.evidence()
        self.assertEqual(status["models"]["158101"]["state"], "not_certified")
        self.assertEqual(len(result["rows"]), 15)
        self.assertTrue(all(r["model_seed"] == 158102 for r in result["rows"]))
        self.assertEqual(sum(p["state"] == "not_certified" for p in status["plan"]), 15)
        self.assertEqual(len(self.calls), 8)

    def test_identity_failure_prevents_all_physical_calls_and_keeps_audit(self):
        self.training["final"]["158101"]["fingerprint"] = "incorrect"
        self.write_training()
        with self.assertRaisesRegex(ValueError, "parameters"):
            block_evaluate(self.run, self.protocol)
        status, result = self.evidence()
        self.assertEqual(status["state"], "stopped")
        self.assertFalse(self.calls)
        self.assertEqual(result["rows"], [])
        self.assertIn("fingerprint", status["models"]["158101"])

    def test_weight_sha_failure_prevents_loading_and_rollout(self):
        self.training["final"]["158101"]["weights_sha256"] = "0"*64
        self.write_training()
        with patch("training.deployment.torch.load", side_effect=AssertionError("unverified load")):
            with self.assertRaisesRegex(ValueError, "weight SHA"):
                block_evaluate(self.run, self.protocol)
        status, result = self.evidence()
        self.assertEqual(status["state"], "stopped")
        self.assertFalse(self.calls)
        self.assertEqual(result["rows"], [])

    def test_certified_illegal_proposal_stops_after_preserving_entire_batch(self):
        self.mode = "illegal"
        with self.assertRaisesRegex(ArithmeticError, "illegal matrix"):
            block_evaluate(self.run, self.protocol)
        status, result = self.evidence()
        self.assertEqual(status["state"], "bugstop")
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(len(result["rows"]), 8)
        self.assertEqual(result["rows"][0]["status"], "illegal")
        self.assertEqual(status["calls"], 7)
        self.assertIsNone(result["overall"]["accounting"])
        self.assertIn("accounting_error", result["overall"])

    def test_unsettled_tail_remains_unknown(self):
        self.mode = "interrupted"
        block_evaluate(self.run, self.protocol)
        status, result = self.evidence()
        self.assertEqual(status["calls"], 30*168)
        self.assertTrue(all(r["cost"] is None and r["pending"] == 5 for r in result["rows"]))
        self.assertTrue(all(not r["steps"][-1]["report"]["done"] for r in result["rows"]))
        self.assertEqual(result["overall"]["accounting"]["outcomes"]["interrupted"], 30)
        self.assertFalse(result["overall"]["accounting"]["all_episodes_naturally_settled"])
        self.assertIsNone(result["overall"]["accounting"]["full_population_end_to_end_mean_s"])

    def test_incomplete_training_is_rejected_before_creating_acceptance(self):
        self.training["state"] = "running"
        self.write_training()
        with self.assertRaisesRegex(ValueError, "completed REBUILD158"):
            block_evaluate(self.run, self.protocol)
        self.assertFalse(self.calls)
        self.assertFalse((self.run/"acceptance-new").exists())

    def test_cli_dispatches_only_to_acceptance_entry(self):
        with patch("sys.argv", ["deployment", "evaluate-block", "--run", str(self.run),
                                "--evaluation-config", str(self.protocol)]), \
                patch("training.deployment.block_evaluate", return_value=Path("acceptance")) as evaluate, \
                patch("builtins.print"):
            main()
        evaluate.assert_called_once_with(self.run, self.protocol)
