"""Density controls, archive integrity and pairing without loading a DLL."""
from copy import deepcopy
from pathlib import Path
import json

import numpy as np
import pytest

from edge_joint.native7200.validation import urban_density_physics as audit


def archive():
    source = json.loads((audit.OLD/"physical/physical.json").read_bytes())["source"]
    hw = audit.city_profile()["hardware"]
    return source, hw


def test_locked_controls_and_source_mismatch():
    source, hw = archive()
    _, rows, prior = audit._archive(source, hw)
    assert len(rows) == 16 and set(prior) == {23, 26}
    assert {r["arm"] for r in rows} == {f"s{s}_{a}_{m}" for s in (13, 14)
                                       for a in "AB" for m in ("sample", "mean")}
    for changed in (dict(source, dll_sha256="bad"), dict(source, scheduler={})):
        with pytest.raises(ValueError, match="runtime"):
            audit._archive(changed, hw)


@pytest.mark.parametrize("name", ["physical.json", "summary.json", "s13_day26_p0.json"])
def test_changed_historical_bytes_are_rejected(monkeypatch, name):
    source, hw = archive()
    original = Path.read_bytes
    monkeypatch.setattr(Path, "read_bytes", lambda path: original(path) + (b" " if path.name == name else b""))
    with pytest.raises(ValueError, match="Changed urban evidence"):
        audit._archive(source, hw)


def test_arms_and_same_count_required_before_model_load():
    hw = audit.city_profile()["hardware"]
    x = np.eye(28, 32, dtype=bool)
    cases = {d: dict.fromkeys(audit.ARMS, x) for d in (23, 26)}
    audit._validate(cases, hw)
    assert len(audit.ARMS) == 8
    y = x.copy()
    y[1, 0] = True
    cases[23]["s13_M_sample"] = y
    with pytest.raises(ValueError, match="Unequal"):
        audit._validate(cases, hw)
    del cases[23]["s13_M_sample"]
    with pytest.raises(ValueError, match="budget"):
        audit._validate(cases, hw)


def synthetic_pairs():
    old, hw = archive()
    _, refs, prior = audit._archive(old, hw)
    rows = list(prior.values())
    for r in refs:
        name = r["arm"]
        if "_A_" in name:
            rows.extend([dict(r, arm=name.replace("_A_", f"_{a}_")) for a in "QM"])
    return rows, refs


def test_count_requires_strict_reward_and_delay_with_nonworse_tails():
    rows, refs = synthetic_pairs()
    counts, pairs = audit._compare(rows, refs)
    assert len(pairs) == 24 and counts["mean"]["A"] == counts["sample"]["M"] == 0
    for r in rows:
        if "_Q_" in r["arm"]:
            r["reward_raw"] += .01
            r["penalized_ms"] -= 1
    counts, pairs = audit._compare(rows, refs)
    assert counts["mean"]["A"] == counts["sample"]["M"] == 4
    assert all(r["delta_penalized_ms"] == pytest.approx(-1) for r in pairs if r["control"] == "M")
    for field in ("timeouts", "p99_completed_ms"):
        new = deepcopy(rows)
        target = next(r for r in new if r["arm"] == "s13_Q_mean")
        target[field] += 1
        assert audit._compare(new, refs)[0]["mean"]["M"] == 3


@pytest.mark.parametrize("field", ["request_sha256", "main_external_sha256", "replicas"])
def test_unequal_inputs_or_density_cannot_be_joined(field):
    rows, refs = synthetic_pairs()
    next(r for r in rows if r["arm"] == "s14_M_sample")[field] = -1
    with pytest.raises(ValueError):
        audit._compare(rows, refs)
