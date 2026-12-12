"""Preflight and terminal comparisons only. Never loads a native engine or weights."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pytest

from edge_joint.native7200.validation import urban_score_physics as study


def test_exact_budget_names_and_unmodified_boolean_actions():
    hw = study.city_profile()["hardware"]
    layout = np.eye(28, 32, dtype=bool)
    cases = {day: dict.fromkeys(study.ARMS, layout) for day in (23, 26)}
    study._check_cases(cases, hw)
    assert len(study.ARMS) == 12 and "ref" not in study.ARMS
    for bad in (layout.astype(int), layout[:27], ~layout, np.zeros_like(layout)):
        cases[26]["s13_A_mean"] = bad
        with pytest.raises(ValueError, match="Illegal layout"):
            study._check_cases(cases, hw)
    cases[26].pop("s13_A_mean")
    with pytest.raises(ValueError, match="arm budget"):
        study._check_cases(cases, hw)
    with pytest.raises(ValueError, match="both urban days"):
        study._check_cases({23: cases[23]}, hw)


def test_missing_archive_must_fail_before_native_load(monkeypatch):
    receipt = json.loads(study._sealed(study.STUDY/"receipt.json", study.RECEIPT_SHA))
    monkeypatch.setattr(study, "S_FILE", study.STUDY/"nonexistent.pt")
    monkeypatch.setattr(study.ct, "CDLL", lambda _: pytest.fail("DLL must not load"))
    with pytest.raises(ValueError, match="Missing or changed frozen dependency"):
        study._runtime(receipt, study.city_profile())


@pytest.mark.parametrize("day,key,total", [(23, 20270211, 60673), (26, 20270212, 59423)])
def test_reference_before_tail_and_different_boundary_rejected(day, key, total):
    folder = study.STUDY / str(study.HARDWARE) / str(key)
    first = json.loads((folder/"D.jsonl").read_bytes().splitlines()[0])
    assert first["arrived"] == total
    current = dict(first, day=day, key=key, end_active=first["active"])
    result = study._compare_reference(folder, first, {}, current)
    assert result["identical_terminals"] and not any(result["current_minus_archived"].values())
    with pytest.raises(ValueError, match="metrics differ"):
        study._compare_reference(folder, first, {}, dict(current, reward_raw=0))
    with pytest.raises(ValueError, match="boundary differs"):
        study._compare_reference(folder, first, {}, dict(current, end_active=-1))


def test_only_crossing_arrivals_may_differ(monkeypatch):
    old = np.array([0.7, 7199., 7200.25])
    new = np.array([0.7, 7199., 7200.30])
    row = dict(terminal_sha256=sha256(old).hexdigest(), active=1, arrived=3,
               reward_raw=-4., completed_ms=300., penalized_ms=300.,
               p99_completed_ms=405., timeouts=0)
    current = dict(row, day=26, key=20270212, end_active=1,
                   terminal_sha256=sha256(new).hexdigest())
    monkeypatch.setattr(study, "digest", lambda path: "locked")
    monkeypatch.setattr(np, "load", lambda path, **kw: old if path.name == "D_terminal.npy" else new)
    args = Path("20270212"), row, {"D_terminal.npy": "locked"}, current
    assert study._compare_reference(*args)["changed_after_boundary"] == 1
    new[0] += .001
    current["terminal_sha256"] = sha256(new).hexdigest()
    with pytest.raises(ValueError, match="before boundary"):
        study._compare_reference(*args)
