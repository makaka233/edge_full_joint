"""Opt-in snapshot regression for the simulation engine and its observer."""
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

from training.environment import CURRENT_ENGINE, OBSERVER, Environment, load_library


PERIODS = 168
ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "runs/results/REBUILD172"
FIXTURE = ROOT / "tests/fixtures/edge/paired_snapshot.json"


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
