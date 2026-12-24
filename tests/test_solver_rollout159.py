"""Reproducible solver-policy boundary checks; no native simulator step."""
import json
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from agents.deployment.actor import State
from agents.deployment.distribution import Action, solver_sample159
from training.deployment_feedback import population_accounting
from training.rollout import solver_rollout159
from tests.test_block_rollout import FakeEnvironment, fake_advance


class SmallSolverPolicy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        means = torch.full((726,), -1.)
        means[:22] = 0
        means[22+torch.arange(22)*32+torch.arange(22)] = 2
        self.means = torch.nn.Parameter(means)
        self.register_buffer("std", torch.full((726,), .1))
        self.need = torch.ones((22, 2), dtype=torch.long)

    def forward(self, states):
        return self.means[None].expand(len(states), -1), torch.zeros(len(states))-.25

    def demand(self, states):
        return torch.full((len(states), 22), .01)


class TestSolverRollout159(TestCase):
    def test_sampler_same_train_eval_law_and_double_density(self):
        model = SmallSolverPolicy()
        states = [SimpleNamespace(caps=np.full((32, 2), 100)) for _ in range(2)]
        keys = [[159, 1, 0, 0], [159, 2, 0, 0]]
        with ThreadPoolExecutor(max_workers=2) as pool:
            actions, sampled = solver_sample159(model.train(), states, keys, pool=pool)
        again, evaluated = solver_sample159(model.eval(), states, keys)
        torch.testing.assert_close(sampled["raw"], evaluated["raw"], rtol=0, atol=0)
        replay = torch.distributions.Normal(sampled["means"].double(), model.std.double())
        replay = replay.log_prob(sampled["raw"].double()).sum(-1)
        torch.testing.assert_close(replay, sampled["logp"], rtol=0, atol=0)
        for key in ("raw", "means", "value", "logp"):
            self.assertFalse(sampled[key].requires_grad)
        for i in range(2):
            self.assertFalse(actions[i].action.flags.writeable)
            np.testing.assert_array_equal(actions[i].action, again[i].action)
            _, single = solver_sample159(model, [states[i]], [keys[i]])
            torch.testing.assert_close(sampled["raw"][i], single["raw"][0], rtol=0, atol=0)
            noise = np.random.default_rng(np.random.SeedSequence(keys[i])).normal(size=726)
            expected = model.means.detach().double()+model.std.double()*torch.tensor(noise)
            torch.testing.assert_close(sampled["raw"][i], expected, rtol=0, atol=0)
        self.assertEqual(len(sampled["metadata"]), 2)

    def run_rollout(self, mode, horizon, seeds, *, fail_solver_period=None, fail_engine_at=None, progress=None):
        FakeEnvironment.created = []
        FakeEnvironment.mode = mode
        self.sample_calls = []
        reserves = []
        self.reserves = reserves

        def observe(env):
            return SimpleNamespace(caps=np.full((32, 2), 100), seed=env.seed,
                                   period=env.period, valid=min(env.period*8, 24))

        def sample(model, states, keys, time_limit=3., pool=None):
            self.sample_calls.append(([(s.seed, s.period) for s in states], keys))
            if states[0].period == fail_solver_period:
                error = RuntimeError("synthetic solver UNKNOWN; no matrix emitted")
                error.solver_evidence = dict(keys=keys, marker="retained raw solver inputs")
                raise error
            matrix = np.eye(22, 32, dtype=np.uint8)
            matrix.flags.writeable = False
            raw = torch.zeros((len(states), 726), dtype=torch.float64)
            return [Action(matrix, -1.) for _ in states], dict(
                states=states, raw=raw, means=raw.float(),
                value=torch.full((len(states),), -.25),
                logp=torch.full((len(states),), -1., dtype=torch.float64),
                metadata=[dict(status="OPTIMAL") for _ in states],
                matrix=torch.tensor(np.stack([matrix]*len(states))))

        def advance(env, action, period, previous):
            if (env.seed, period) == fail_engine_at:
                raise RuntimeError("synthetic native execution failure")
            return fake_advance(env, action, period, previous)

        with patch("training.rollout.Environment", FakeEnvironment), \
                patch("training.rollout.observe", observe), \
                patch("training.rollout.advance", advance), \
                patch("agents.deployment.distribution.solver_sample159", sample):
            with ThreadPoolExecutor(max_workers=2) as pool:
                rows, transitions = solver_rollout159(None, pool, None, seeds, horizon, 159, reserves.append,
                                                       progress=progress)
        self.assertTrue(all(env.closed for env in FakeEnvironment.created))
        self.assertEqual(sum(reserves), sum(row["calls"] for row in rows))
        json.dumps(rows, allow_nan=False)
        population_accounting(rows)
        # These are the actual metric inputs consumed by solver_run159.record.
        metrics = dict(severe_fraction=float(np.mean([row["severe"] for row in rows])),
                       quality_fraction=float(np.mean([row["status"] in ("window", "settled")
                                                       and row["sum_s"] < 1 for row in rows])))
        json.dumps(metrics, allow_nan=False)
        return rows, transitions

    def test_four_period_returns_history_and_summary_integration(self):
        rows, transitions = self.run_rollout("ordinary", 4, [1, 2])
        self.assertEqual(len(transitions), 8)
        self.assertEqual([row["history_decisions"] for row in rows], [3, 3])
        self.assertEqual([row["calls"] for row in rows], [4, 4])
        for item in transitions:
            self.assertLess(item["return"], 0.)
            self.assertIsInstance(item["old_logp"], float)
            self.assertIsInstance(item["old_value"], float)
            self.assertEqual(item["episode"], item["seed"])
            self.assertAlmostEqual(item["return"], -rows[item["seed"]-1]["cost"])
        self.assertTrue(all(len(step["copies"]) == 22 and len(step["raw"]) == 726
                            for row in rows for step in row["steps"]))

    def test_risk_return_sign_and_earlier_failure_worse(self):
        rows, transitions = self.run_rollout("risk", 4, [1, 2])
        self.assertEqual(rows[0]["return"], -1.75)
        self.assertEqual(rows[0]["calls"], 1)
        self.assertLess(rows[0]["return"], -(2-3/4))
        self.assertEqual(transitions[0]["return"], -1.75)
        self.assertEqual(len(transitions), 5)

    def test_interrupted_tail_has_no_solver_or_trainable_return(self):
        rows, transitions = self.run_rollout("ordinary", 168, [1])
        self.assertEqual(rows[0]["status"], "interrupted")
        self.assertEqual(rows[0]["calls"], 171)
        self.assertEqual(rows[0]["solver_calls"], 168)
        self.assertEqual(len(self.sample_calls), 168)
        self.assertEqual(len(transitions), 168)
        self.assertIsNone(rows[0]["cost"])
        self.assertTrue(all(item["return"] is None for item in transitions))
        self.assertEqual(FakeEnvironment.created[0].seen[-1], FakeEnvironment.created[0].seen[-4])

    def test_settled_tail_keeps_same_action(self):
        rows, transitions = self.run_rollout("settles", 168, [1])
        self.assertEqual(rows[0]["status"], "settled")
        self.assertEqual(rows[0]["calls"], 170)
        self.assertEqual(rows[0]["solver_calls"], 168)
        self.assertTrue(all(item["return"] is not None for item in transitions))

    def test_parallel_solver_failure_keeps_full_inputs_and_unexecuted_success(self):
        model = SmallSolverPolicy()
        states = []
        for i in range(2):
            caps = np.full((32, 2), 100)
            caps[0, 0] = 10+i
            states.append(State(np.zeros((24, 32, 8, 2), np.float32), 0,
                                np.zeros((22, 32), np.float32), np.zeros((32, 5), np.float32),
                                np.zeros(104, np.float32), np.ones((22, 2), np.float32), caps))
        matrix = np.eye(22, 32, dtype=np.uint8)
        matrix.flags.writeable = False

        def solve(score, need, caps, **kwargs):
            if caps[0, 0] == 10:
                raise RuntimeError("synthetic CP-SAT UNKNOWN")
            return matrix, dict(status="OPTIMAL")

        keys = [[159, 1, 0], [159, 2, 0]]
        with patch("agents.deployment.distribution.solve_layout159", solve):
            with ThreadPoolExecutor(max_workers=2) as pool:
                with self.assertRaisesRegex(RuntimeError, "UNKNOWN") as caught:
                    solver_sample159(model, states, keys, pool=pool)
        evidence = caught.exception.solver_evidence
        json.dumps(evidence, allow_nan=False)
        self.assertEqual(evidence["keys"], keys)
        self.assertEqual(len(evidence["raw"]), 2)
        self.assertEqual(len(evidence["raw"][0]), 726)
        self.assertEqual(evidence["states"][0]["history"], states[0].history.tolist())
        self.assertEqual(evidence["caps"], [state.caps.tolist() for state in states])
        self.assertIn("UNKNOWN", evidence["outcomes"][0]["error"])
        self.assertEqual(evidence["outcomes"][1]["state"], "solved_not_executed")
        self.assertEqual(evidence["outcomes"][1]["matrix"], matrix.tolist())
        raw, means, std, logp = [torch.tensor(evidence[key], dtype=torch.float64)
                                 for key in ("raw", "means", "std", "logp")]
        replay = torch.distributions.Normal(means, std).log_prob(raw).sum(-1)
        torch.testing.assert_close(replay, logp, rtol=0, atol=0)

    def test_solver_failure_after_two_periods_preserves_interrupted_rows_and_evidence(self):
        events = []
        snapshot = lambda event: events.append(json.loads(json.dumps(event, allow_nan=False)))
        with self.assertRaisesRegex(RuntimeError, "UNKNOWN"):
            self.run_rollout("ordinary", 4, [1, 2], fail_solver_period=2, progress=snapshot)
        final = events[-1]
        self.assertEqual(final["phase"], "solver_failure")
        self.assertFalse(final["complete"])
        self.assertEqual(final["evidence"]["marker"], "retained raw solver inputs")
        self.assertEqual([row["status"] for row in final["rows"]], ["interrupted"]*2)
        self.assertEqual([len(row["steps"]) for row in final["rows"]], [2, 2])
        self.assertEqual([row["calls"] for row in final["rows"]], [2, 2])
        self.assertTrue(all(row["cost"] is None and not row["terminal"] for row in final["rows"]))
        self.assertTrue(all(row["termination_reason"] == "solver_failure_no_action" for row in final["rows"]))
        self.assertEqual(sum(self.reserves), 4)
        self.assertTrue(all(env.closed for env in FakeEnvironment.created))
        accounting = population_accounting(final["rows"])
        self.assertEqual(accounting["observed_arrivals"], 400)
        self.assertEqual(accounting["outcomes"]["interrupted"], 2)
        self.assertIsNone(accounting["full_population_end_to_end_mean_s"])

    def test_progress_marks_only_complete_windows_and_retains_mixed_execution_success(self):
        events = []
        snapshot = lambda event: events.append(json.loads(json.dumps(event, allow_nan=False)))
        self.run_rollout("ordinary", 4, [1, 2], progress=snapshot)
        periods = [event for event in events if event["phase"] == "period_completed"]
        self.assertEqual(len(periods), 4)
        self.assertTrue(all(row["status"] == "interrupted" for event in periods[:3] for row in event["rows"]))
        self.assertTrue(all(row["status"] == "window" for row in periods[-1]["rows"]))
        self.assertEqual(events[-1]["phase"], "rollout_completed")
        self.assertTrue(events[-1]["complete"])
        self.assertTrue(all(row["trainable"] and row["return"] < 0 for row in events[-1]["rows"]))

        events.clear()
        with self.assertRaisesRegex(RuntimeError, "native execution"):
            self.run_rollout("ordinary", 4, [1, 2], fail_engine_at=(1, 1), progress=snapshot)
        final = events[-1]
        self.assertEqual(final["phase"], "engine_failure")
        self.assertFalse(final["complete"])
        self.assertEqual([row["calls"] for row in final["rows"]], [1, 2])
        self.assertEqual([len(row["steps"]) for row in final["rows"]], [1, 2])
        self.assertEqual([row["arrivals"] for row in final["rows"]], [100, 200])
        self.assertEqual([row["status"] for row in final["rows"]], ["interrupted"]*2)
        self.assertIn("native execution", final["rows"][0]["execution_error"])
        self.assertEqual(final["rows"][1]["steps"][-1]["report"]["time"], 14400.)
        self.assertTrue(all(env.closed for env in FakeEnvironment.created))
        self.assertEqual(population_accounting(final["rows"])["observed_arrivals"], 300)
