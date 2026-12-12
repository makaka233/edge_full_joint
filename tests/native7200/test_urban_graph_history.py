"""Read-only tests of past-only graph observations and archived provenance."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pytest

from edge_joint.native7200.validation import urban_graph_history as audit


@pytest.mark.parametrize("day,period", [(22, 1), (23, -1), (26, 12), (23, True), (23, 1.5)])
def test_only_registered_decisions(day, period):
    with pytest.raises(ValueError):
        audit.load_prefix(day, period)


def test_bootstrap_does_not_open_a_demand_stream(monkeypatch):
    monkeypatch.setattr(audit, "UrbanDemand", lambda *args: pytest.fail("No completed GS"))
    _, history, evidence = audit.load_prefix(23, 0)
    assert history["old"] is None and evidence["old_sha256"] is None
    assert history["counts"].shape == (0, 32, 10)
    assert history["utilization"].shape == (0, 168)
    assert evidence["requests"] == 0 and evidence["request_sha256"] == []


@pytest.mark.parametrize("day,p,requests", [(23, 4, 291607), (26, 8, 1030726)])
def test_previous_layout_and_realized_history_at_switch(monkeypatch, day, p, requests):
    calls = []
    original = audit.UrbanDemand.requests

    def logged(self, step):
        calls.append(step)
        return original(self, step)

    monkeypatch.setattr(audit.UrbanDemand, "requests", logged)
    _, history, evidence = audit.load_prefix(day, p)
    assert calls == list(range(12 * day, 12 * day + p))
    assert set(history) == {"old", "counts", "utilization"}
    assert history["counts"].dtype == np.int64 and history["counts"].shape == (p, 32, 10)
    assert history["counts"].sum() == evidence["requests"] == requests
    assert history["utilization"].shape == (p, 168)
    assert json.loads(json.dumps(evidence)) == evidence
    folder = audit.PROJECT / evidence["source"]
    layout = json.loads((folder / "plans.json").read_bytes())["D"]
    assert layout[p-1] != layout[p]
    assert history["old"].dtype == np.bool_ and history["old"].shape == (28, 32)
    assert np.packbits(history["old"]).tobytes().hex() == layout[p-1]
    assert sha256(history["old"]).hexdigest() == evidence["old_sha256"]
    rows = [json.loads(line) for line in (folder / "D.jsonl").read_bytes().splitlines()[:p]]
    np.testing.assert_array_equal(history["utilization"], [row["utilization"] for row in rows])
    np.testing.assert_array_equal(history["counts"].sum((1, 2)), [row["arrived"] for row in rows])


@pytest.mark.parametrize("name", ["receipt.json", "hashes.json", "input.json", "plans.json", "D.jsonl"])
def test_changed_bytes_fail_without_writing_files(monkeypatch, name):
    original = Path.read_bytes

    def corrupt(path):
        return original(path) + (b" " if path.name == name else b"")

    monkeypatch.setattr(Path, "read_bytes", corrupt)
    with pytest.raises(ValueError, match="Changed urban evidence"):
        audit.load_prefix(23, 1)


def test_same_request_count_but_one_different_identity_fails(monkeypatch):
    original = audit.UrbanDemand.requests

    def alter(self, step):
        rows = original(self, step).copy()
        rows["uid"][0] += 1
        return rows

    monkeypatch.setattr(audit.UrbanDemand, "requests", alter)
    with pytest.raises(ValueError, match="Request identity"):
        audit.load_prefix(23, 1)


def test_deployment_ledger_mismatch_after_authentication(monkeypatch):
    original = audit._sealed

    def alter(path, expected):
        data = original(path, expected)
        if path.name == "plans.json":
            plans = json.loads(data)
            plans["D"][0] = "00" * 112
            return json.dumps(plans).encode()
        return data

    monkeypatch.setattr(audit, "_sealed", alter)
    with pytest.raises(ValueError, match="Deployment mismatch"):
        audit.load_prefix(23, 1)
