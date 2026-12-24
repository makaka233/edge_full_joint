"""Full-task accounting and opt-in native fork consistency (no training).

Native checks execute one fixed regression matrix, never policy weights.  Run
with EDGE_PAIRED_NATIVE_TESTS=1 to exercise the immutable original DLLs.  Large
snapshot files are removed from runs/results/REBUILD163 after each check, while
small JSON evidence remains.  Observer dispatch/link counters are deliberately
not serialized by the engine: only their post-restore increments are compared.
"""
from contextlib import ExitStack
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import time
from unittest import TestCase, skipUnless
import uuid

import numpy as np

from training.environment import CURRENT_ENGINE, OBSERVER, Environment, Report, load_library
from training.paired_objective import (
    AREA_LIMIT, NOMINAL_REQUESTS, NOMINAL_REQUESTS_PER_PERIOD,
    PERIODS, PERIOD_SECONDS, IncompleteTrajectory, pair_signal,
    population_metrics, terminal_cost, terminal_metrics,
)


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "runs/results/REBUILD163"
FIXTURE = ROOT / "tests/fixtures/edge/paired_snapshot.json"
HORIZON = PERIODS * PERIOD_SECONDS


def risk_for(report, reason=0):
    return dict(reason=reason, area=report.area, pending=report.pending,
                time=report.time, high=3600.0 if reason & 2 else 0.0)


class TestPairedObjective(TestCase):
    def settled(self, area, arrivals=NOMINAL_REQUESTS):
        report = Report(float(HORIZON + 1), arrivals, arrivals, 0, area, 0.0, True)
        return terminal_metrics(report, risk_for(report))

    def failed(self, seconds):
        report = Report(float(seconds), 100000, 1000, 99000, 1000., 356400000., False)
        return terminal_metrics(report, risk_for(report, 2))

    def test_nominal_units_do_not_replace_actual_request_weighting(self):
        row = self.settled(0.25 * NOMINAL_REQUESTS / 2, NOMINAL_REQUESTS // 2)
        self.assertEqual(row["cost"], 0.125)
        self.assertEqual(row["true_end_to_end_mean_s"], 0.25)
        self.assertEqual(row["completed_requests_mean_s"], 0.25)
        self.assertIsNone(row["request_delay_quantiles_s"])
        self.assertEqual(AREA_LIMIT / NOMINAL_REQUESTS, 30.0)

    def test_early_failure_cannot_save_unpaid_terminal_cost(self):
        early, later, tail = self.failed(7200), self.failed(HORIZON / 2), self.failed(HORIZON + 9)
        self.assertGreater(early["cost"], later["cost"])
        self.assertGreater(later["cost"], tail["cost"])
        self.assertEqual(tail["cost"], 60.0)
        self.assertGreater(tail["cost"], self.settled(AREA_LIMIT)["cost"])
        self.assertIsNone(early["true_end_to_end_mean_s"])
        self.assertEqual(early["risk_failure"], 1)

    def test_budget_exhaustion_and_empty_short_window_are_not_terminal(self):
        for seconds, pending in ((7200., 0), (float(HORIZON + 21600), 1)):
            report = Report(seconds, 100, 100 - pending, pending, 30., float(pending), False)
            row = terminal_metrics(report, risk_for(report))
            self.assertEqual(row["status"], "interrupted")
            self.assertIsNone(row["cost"])
            self.assertIsNone(row["risk_failure"])
            self.assertIsNone(row["true_end_to_end_mean_s"])
            with self.assertRaises(IncompleteTrajectory):
                terminal_cost(report, risk_for(report))
        with self.assertRaises(ValueError):
            terminal_metrics(report, risk_for(report), periods=2)

    def test_false_settlement_and_accounting_disagreement_fail(self):
        report = Report(7200., 10, 10, 0, 3., 0., True)
        with self.assertRaisesRegex(ValueError, "false full-task settlement"):
            terminal_cost(report, risk_for(report))
        report = Report(float(HORIZON), 10, 9, 1, 3., 1., False)
        invalid = risk_for(report)
        invalid["area"] += 2
        with self.assertRaisesRegex(ValueError, "area disagrees"):
            terminal_metrics(report, invalid)
        invalid = risk_for(report)
        invalid["pending"] = 0
        with self.assertRaisesRegex(ValueError, "pending disagrees"):
            terminal_metrics(report, invalid)

    def test_eta_recovers_units_but_does_not_drop_the_later_cost(self):
        # A 50 ms effect on one nominal interval is 50/168 ms in the full
        # nominal-request cost.  A separate 20 ms future effect is retained.
        first = -0.05 * NOMINAL_REQUESTS_PER_PERIOD
        later = 0.02 * NOMINAL_REQUESTS_PER_PERIOD
        left = self.settled(0.4 * NOMINAL_REQUESTS + first + later)
        right = self.settled(0.4 * NOMINAL_REQUESTS)
        signal = pair_signal(left, right, multiplier=7., eta=168,
                             first_interval_area_delta=first)
        self.assertAlmostEqual(168 * signal["first_interval_nominal_delta_s"], -0.05)
        self.assertAlmostEqual(168 * signal["observed_later_nominal_delta_s"], 0.02)
        self.assertAlmostEqual(signal["eta_delta_g"], -0.03)
        self.assertTrue(signal["linear_residence_decomposition_valid"])
        reversed_signal = pair_signal(right, left, multiplier=7., eta=168)
        self.assertAlmostEqual(reversed_signal["delta_g"], -signal["delta_g"])

    def test_pair_risk_cost_and_interrupted_branch_are_not_hidden(self):
        good, bad = self.settled(0.3 * NOMINAL_REQUESTS), self.failed(7200)
        signal = pair_signal(bad, good, multiplier=4.)
        self.assertEqual(signal["delta_failure"], 1)
        self.assertAlmostEqual(signal["delta_g"], bad["cost"] - good["cost"] + 4.)
        self.assertIsNone(signal["true_end_to_end_delta_s"])
        self.assertFalse(signal["linear_residence_decomposition_valid"])
        report = Report(7200., 100, 99, 1, 30., 1., False)
        unfinished = terminal_metrics(report, risk_for(report))
        with self.assertRaises(IncompleteTrajectory):
            pair_signal(unfinished, good, multiplier=0.)

    def test_population_keeps_failures_and_unfinished_ages(self):
        good = self.settled(20., arrivals=100)
        bad = self.failed(7200)
        summary = population_metrics([good, bad])
        self.assertEqual(summary["observed_arrivals"], 100100)
        self.assertEqual(summary["pending"], 99000)
        self.assertEqual(summary["protected_stop_fraction"], 0.5)
        self.assertAlmostEqual(summary["observed_residence_per_arrival_s"],
                               (good["area"] + bad["area"]) / 100100)
        self.assertIsNone(summary["full_population_end_to_end_mean_s"])
        report = Report(7200., 100, 99, 1, 30., 1., False)
        unfinished = terminal_metrics(report, risk_for(report))
        summary = population_metrics([good, bad, unfinished])
        self.assertIsNone(summary["mean_cost"])
        self.assertIsNone(summary["protected_stop_fraction"])
        self.assertEqual(summary["observed_protected_stop_fraction"], 1 / 3)


@skipUnless(os.name == "nt" and os.environ.get("EDGE_PAIRED_NATIVE_TESTS") == "1",
            "native continuation checks are explicit opt-in and execute no training")
class TestPairedNativeSnapshot(TestCase):
    def test_warm_snapshot_preserves_physics_demand_and_risk(self):
        fixture = json.loads(FIXTURE.read_text(encoding="utf8"))
        self.assertEqual(hashlib.sha256(CURRENT_ENGINE.read_bytes()).hexdigest(),
                         fixture["engine_sha256"])
        matrix = np.unpackbits(np.frombuffer(bytes.fromhex(fixture["packed"]), np.uint8)).reshape(22, 32)
        matrix = np.ascontiguousarray(matrix, dtype=np.uint8)
        raw = matrix.tobytes()
        RESULTS.mkdir(parents=True, exist_ok=True)
        folder = RESULTS / ("native-snapshot-" + uuid.uuid4().hex[:12])
        folder.mkdir()
        self.assertEqual(folder.resolve().parent, RESULTS.resolve())
        evidence = dict(fixture=fixture, cases=[], purpose="environment regression, no policy training")
        owned = []
        try:
            for path in (CURRENT_ENGINE, OBSERVER):
                with self.subTest(library=path.name), ExitStack() as stack:
                    dll = load_library(None if path == CURRENT_ENGINE else path)
                    case = dict(library=path.name, library_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                passed=False)
                    evidence["cases"].append(case)
                    start = time.monotonic()
                    source = stack.enter_context(Environment(dll, fixture["seed"], PERIODS, occupancy=True))
                    source.validate_layout(matrix)
                    source.step(matrix)
                    before = source.report()
                    self.assertEqual(before.time, 7200.)
                    self.assertFalse(before.done)
                    self.assertEqual(source.risk()["reason"], 0)
                    self.assertGreater(source.risk()["high"], 0)
                    self.assertEqual(before.pending, fixture["expected_boundary"]["pending"])
                    self.assertEqual(source.audit()["fingerprint"], fixture["expected_boundary"]["fingerprint"])
                    checkpoint = folder / (path.stem + ".state")
                    metadata = Path(str(checkpoint) + ".demand")
                    owned.extend((checkpoint, metadata))
                    source.save(checkpoint)
                    self.assertTrue(checkpoint.is_file() and metadata.is_file())
                    case.update(before=asdict(before), risk_before=source.risk(),
                                snapshot_bytes=checkpoint.stat().st_size + metadata.stat().st_size)
                    branches = []
                    restore_started = time.monotonic()
                    for _ in range(2):
                        clone = stack.enter_context(Environment(dll, fixture["seed"], PERIODS, occupancy=True))
                        clone.restore(checkpoint)
                        self.same_physical_state(source, clone)
                        branches.append(clone)
                    case["two_restores_seconds"] = time.monotonic() - restore_started
                    with Environment(dll, fixture["seed"] + 1, PERIODS, occupancy=True) as wrong:
                        with self.assertRaises(RuntimeError):
                            wrong.restore(checkpoint)
                    with Environment(dll, fixture["seed"], PERIODS - 1, occupancy=True) as wrong:
                        with self.assertRaises(RuntimeError):
                            wrong.restore(checkpoint)
                    observers = hasattr(dll, "rebuild138_read")
                    envs = [source, *branches]
                    traffic_before = [env.traffic_totals() for env in envs] if observers else None
                    outcomes = [env.step(matrix) for env in envs]
                    self.assertEqual(outcomes, [outcomes[0]] * 3)
                    self.assertEqual(matrix.tobytes(), raw)
                    for clone in branches:
                        self.same_physical_state(source, clone)
                    if observers:
                        traffic_after = [env.traffic_totals() for env in envs]
                        deltas = [[after[i] - before[i] for i in range(1, 4)]
                                  for before, after in zip(traffic_before, traffic_after)]
                        for clone in deltas[1:]:
                            for reference, actual in zip(deltas[0], clone):
                                np.testing.assert_array_equal(reference, actual)
                        case["observer_future_increments_equal"] = True
                        case["observer_cumulative_counts_are_not_snapshot_state"] = True
                    case.update(after=asdict(source.report()), risk_after=source.risk(),
                                request_fingerprint=source.audit()["fingerprint"],
                                wall_seconds=time.monotonic() - start, passed=True)
        finally:
            # Only the exact two files created for each owned checkpoint are
            # removed.  No recursive deletion and no cleanup outside this run.
            for path in owned:
                self.assertEqual(path.resolve().parent, folder.resolve())
                if path.exists():
                    path.unlink()
            (folder / "evidence.json").write_text(json.dumps(evidence, indent=2, allow_nan=False), encoding="utf8")

    def same_physical_state(self, expected, actual):
        self.assertEqual(expected.report(), actual.report())
        self.assertEqual(expected.risk(), actual.risk())
        self.assertEqual(expected.audit(), actual.audit())
        np.testing.assert_array_equal(expected.resources(), actual.resources())
        if expected.report().done or expected.risk()["reason"]:
            # The unchanged native API deliberately rejects observations at
            # terminal states; training must not request another policy action.
            for env in (expected, actual):
                with self.assertRaises(RuntimeError):
                    env.observe()
        else:
            left, n_left = expected.observe()
            right, n_right = actual.observe()
            self.assertEqual(n_left, n_right)
            np.testing.assert_array_equal(left, right)
        np.testing.assert_array_equal(expected.resource_times(), actual.resource_times())
