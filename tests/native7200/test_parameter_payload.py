"""Synthetic serialization checks only, no native engine or policy."""
import json

import pytest

from edge_joint.native7200.validation.parameter_payload import HEADER, SOURCE, measure


@pytest.fixture(scope="module")
def result():
    return measure(json.loads(SOURCE.read_bytes()))


def test_independent_coverage(result):
    rows, notes = result
    assert HEADER.size == 32
    assert len(rows) == 38 and len({r["name"] for r in rows}) == 10
    assert all(r["delta_B"] == 0 and len(r["sha256"]) == 64 for r in rows)
    inter = [r for r in rows if r["role"] == "intermediate"]
    assert len(inter) == 18 and sum(r["serialized_B"] for r in inter) == 3527424
    assert sum(r["method"] == "empty_slot" for r in rows) == 19
    print(json.dumps(notes))


def test_actual_transforms(result):
    rows, notes = result
    measured = {(r["name"], r["boundary"]): r for r in rows}
    for service, size in (("traffic", 1228832), ("activity", 737312), ("speech", 192032),
                          ("machinery", 393344), ("point_cloud", 393248)):
        row = measured[service, 1]
        assert row["method"] != "empty_slot" and row["serialized_B"] == size
    for name, frames, pad in (("speech", 600, 240), ("acoustic", 400, 360)):
        clock = notes["audio"][name]
        assert clock["padded_frames"] == frames and clock["raw_frames"] == frames-2
        assert clock["pad_right"] == pad
    for evidence in notes["compression"].values():
        assert max(evidence["smooth_B"]) < evidence["slot_B"] < min(evidence["noise_B"])
    assert notes["point_cloud"]["even_rows"] != notes["point_cloud"]["positive_x_rows"]


def test_mismatch_not_silently_repaired(result):
    raw = json.loads(SOURCE.read_bytes())
    raw["services"][0]["payloads"][1][0] += 1
    rows, notes = measure(raw)
    assert [i for i, row in enumerate(rows) if row["delta_B"]] == [1]
    assert rows[1]["delta_B"] == -307200
    assert notes == result[1]
    assert [row["sha256"] for row in rows] == [row["sha256"] for row in result[0]]


def test_misidentified_service_rejected():
    raw = json.loads(SOURCE.read_bytes())
    raw["services"][0]["name"] = "unknown"
    with pytest.raises(ValueError, match="identity"):
        measure(raw)
