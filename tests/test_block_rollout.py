"""Synthetic physical boundary tests; no DLL step or optimizer is called."""
from dataclasses import asdict
from threading import Barrier, Event
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from agents.deployment.distribution import Action
from training.environment import Report
from training.rollout import block_rollout, unpack


class FakeEnvironment:
    created = []
    mode = "ordinary"

    def __init__(self, dll, seed, periods, *, occupancy=False):
        assert periods == 168 and occupancy
        self.seed, self.period, self.closed = seed, 0, False
        self.current = Report(0., 0, 0, 0, 0., 0., False)
        self.seen = []
        self.audits = 0
        self.created.append(self)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.closed = True

    def report(self):
        return self.current

    def validate_layout(self, matrix):
        self.audits += 1
        if self.mode == "audit_mutates":
            matrix[0, 0] ^= 1
        if not matrix.any(1).all():
            raise RuntimeError("simulation DLL error -1")


def fake_observe(env):
    return SimpleNamespace(caps=np.full((32, 2), 100), seed=env.seed, period=env.period)


def fake_advance(env, action, period, previous):
    assert previous == (env.current.arrived, env.current.area)
    assert period == min(env.period, 168)
    env.seen.append(action.action.tobytes())
    env.period += 1
    done = FakeEnvironment.mode == "settles" and env.period == 170
    risk = 2 if FakeEnvironment.mode == "risk" and env.seed == 1 and env.period == 1 else 0
    n = min(env.period, 168) * 100
    env.current = Report(env.period * 7200., n, n if done else n-1, 0 if done else 1,
                         float(env.period), 0. if done else 1., done)
    if FakeEnvironment.mode == "advance_mutates":
        action.action[0, 0] ^= 1
    return dict(report=asdict(env.current), risk=dict(reason=risk, area=env.current.area,
                time=env.current.time, pending=env.current.pending))


class TestBlockRollout(TestCase):
    def setUp(self):
        FakeEnvironment.created = []
        FakeEnvironment.mode = "ordinary"
        self.calls = []
        self.mode = "legal"
        self.model = SimpleNamespace(need=torch.ones((22, 2), dtype=torch.long))
        self.enter = patch("training.rollout.Environment", FakeEnvironment).start()
        self.obs = patch("training.rollout.observe", fake_observe).start()
        self.advance = patch("training.rollout.advance", fake_advance).start()
        self.draw = patch("agents.deployment.distribution.block_sample", self.sample).start()
        self.old = patch("training.rollout.sample", side_effect=AssertionError("legacy sampler called")).start()
        self.addCleanup(patch.stopall)

    def sample(self, model, states, keys, *, frozen=False):
        self.calls.append(([(s.seed, s.period) for s in states], keys, frozen))
        actions = []
        for state in states:
            x = np.eye(22, 32, dtype=np.uint8)
            if self.mode == "illegal" and state.seed == 1:
                x.fill(0)
            if self.mode == "late_illegal" and state.seed == 1 and state.period == 1:
                x.fill(0)
            actions.append(Action(x, -1.))
        return actions, SimpleNamespace(batch=len(states))

    def test_illegal_has_no_step_no_retry_and_other_lane_continues(self):
        self.mode = "illegal"
        decisions, rows = block_rollout(None, self.model, [1, 2], 3, 156, frozen=True)
        self.assertEqual([r["status"] for r in rows], ["illegal", "window"])
        self.assertEqual([r["calls"] for r in rows], [0, 3])
        self.assertEqual(rows[0]["illegal_violation"], 22.)
        self.assertEqual(rows[0]["cost"], 24.)
        self.assertEqual(rows[0]["decision_refs"], [(0, 0)])
        self.assertEqual(rows[1]["decision_refs"], [(0, 1), (1, 0), (2, 0)])
        self.assertEqual(len(decisions), 3)
        self.assertEqual([c[0] for c in self.calls], [[(1, 0), (2, 0)], [(2, 1)], [(2, 2)]])
        self.assertTrue(all(c[2] for c in self.calls))
        self.assertTrue(all(e.closed for e in FakeEnvironment.created))
        self.assertEqual(FakeEnvironment.created[0].seen, [])
        for encoded, executed in zip(rows[1]["proposal_packed"], FakeEnvironment.created[1].seen):
            self.assertEqual(unpack(encoded).tobytes(), executed)

    def test_late_illegal_keeps_prior_physical_cost_and_history(self):
        self.mode = "late_illegal"
        _, rows = block_rollout(None, self.model, [1], 4, 156)
        row = rows[0]
        self.assertEqual((row["status"], row["calls"], len(row["steps"])), ("illegal", 1, 1))
        self.assertEqual(len(row["proposal_packed"]), 2)
        self.assertEqual((row["seconds"], row["arrivals"], row["pending"]), (7200., 100, 1))

    def test_risk_ends_lane_without_new_proposal(self):
        FakeEnvironment.mode = "risk"
        _, rows = block_rollout(None, self.model, [1, 2], 4, 156)
        self.assertEqual(rows[0]["status"], "risk")
        self.assertEqual(rows[0]["cost"], 1.75)
        self.assertEqual(rows[0]["calls"], 1)
        self.assertEqual(rows[1]["calls"], 4)

    def test_tail_holds_last_matrix_and_does_not_sample(self):
        FakeEnvironment.mode = "settles"
        decisions, rows = block_rollout(None, self.model, [1], 168, 156)
        self.assertEqual(len(decisions), 168)
        self.assertEqual(len(self.calls), 168)
        self.assertEqual(rows[0]["calls"], 170)
        self.assertEqual(rows[0]["status"], "settled")
        self.assertEqual(len(rows[0]["proposal_packed"]), 168)
        seen = FakeEnvironment.created[0].seen
        self.assertEqual(seen[-1], seen[-2])
        self.assertEqual(seen[-2], seen[-3])

    def test_unsettled_tail_is_interrupted_after_three_calls(self):
        decisions, rows = block_rollout(None, self.model, [1], 168, 156)
        self.assertEqual(rows[0]["calls"], 171)
        self.assertEqual(rows[0]["status"], "interrupted")
        self.assertIsNone(rows[0]["cost"])
        self.assertFalse(rows[0]["terminal"])
        self.assertEqual(len(rows[0]["steps"]), 171)
        self.assertEqual(len(rows[0]["proposal_packed"]), 168)
        self.assertEqual(len(rows[0]["decision_refs"]), 168)
        self.assertEqual(len(decisions), 168)
        self.assertEqual((rows[0]["area"], rows[0]["arrivals"], rows[0]["pending"]),
                         (172., 16800, 1))
        self.assertEqual(rows[0]["seconds"], 171 * 7200.)

    def test_mutation_is_error_and_handles_are_released(self):
        for workers in (1, 3):
            for mode in ("audit_mutates", "advance_mutates"):
                with self.subTest(mode=mode, workers=workers):
                    FakeEnvironment.mode = mode
                    with self.assertRaisesRegex(ArithmeticError, "changed"):
                        block_rollout(None, self.model, [1, 2], 1, 156, workers=workers)
                    self.assertTrue(all(e.closed for e in FakeEnvironment.created))

    def test_worker_counts_preserve_every_record_and_proposal(self):
        cases = (("legal", "ordinary", 4), ("illegal", "ordinary", 4),
                 ("late_illegal", "ordinary", 4), ("legal", "risk", 4),
                 ("legal", "settles", 168), ("legal", "ordinary", 168))
        for mode, physics, horizon in cases:
            with self.subTest(mode=mode, physics=physics, horizon=horizon):
                self.mode, FakeEnvironment.mode = mode, physics
                baseline = None
                for workers in (1, 4):
                    FakeEnvironment.created, self.calls = [], []
                    decisions, rows = block_rollout(None, self.model, [1, 2, 3], horizon,
                                                   158, frozen=True, workers=workers)
                    evidence = (rows, list(self.calls), [d.batch for d in decisions],
                                [list(e.seen) for e in FakeEnvironment.created])
                    self.assertTrue(all(e.closed for e in FakeEnvironment.created))
                    if baseline is None:
                        baseline = evidence
                    else:
                        self.assertEqual(evidence, baseline)

    def test_parallel_submission_follows_all_audits(self):
        barrier = Barrier(2, timeout=2.)
        def checked_advance(env, action, period, previous):
            self.assertTrue(all(e.audits == 1 for e in FakeEnvironment.created))
            self.assertFalse(env.closed)
            barrier.wait()
            return fake_advance(env, action, period, previous)
        with patch("training.rollout.advance", checked_advance):
            _, rows = block_rollout(None, self.model, [1, 2], 1, 158, workers=2)
        self.assertEqual([r["seed"] for r in rows], [1, 2])
        self.assertEqual([r["calls"] for r in rows], [1, 1])

    def test_worker_exception_waits_for_peer_before_releasing_handles(self):
        barrier, peer_finished = Barrier(2, timeout=2.), Event()
        def failing_advance(env, action, period, previous):
            barrier.wait()
            if env.seed == 1:
                raise RuntimeError("worker failure")
            # Give the first worker's error time to propagate while this peer
            # still owns its native handle; exit must wait for this operation.
            Event().wait(.02)
            self.assertTrue(all(not e.closed for e in FakeEnvironment.created))
            step = fake_advance(env, action, period, previous)
            peer_finished.set()
            return step
        with patch("training.rollout.advance", failing_advance):
            with self.assertRaisesRegex(RuntimeError, "worker failure"):
                block_rollout(None, self.model, [1, 2], 1, 158, workers=2)
        self.assertTrue(peer_finished.is_set())
        self.assertTrue(all(e.closed for e in FakeEnvironment.created))

    def test_invalid_horizon_has_no_environment_side_effect(self):
        for horizon in (0, 169, True, 1.5):
            with self.assertRaises(ValueError):
                block_rollout(None, self.model, [1], horizon, 156)
        self.assertFalse(FakeEnvironment.created)

    def test_invalid_worker_count_has_no_environment_side_effect(self):
        for workers in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                block_rollout(None, self.model, [1], 1, 158, workers=workers)
        self.assertFalse(FakeEnvironment.created)
