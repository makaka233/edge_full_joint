"""Synthetic files only. No imports of model or simulation code."""
from copy import deepcopy
import json

import numpy as np
import pytest

from research.REBUILD192 import compatibility as c


def metadata(monkeypatch):
    train = dict(revision=c.TRAIN, dll="9a84bd4bcb3fb0518a67.dll",
                 argv=["deployment", "study192", "learn", "--run", "h3_duration", "--seed", "192941",
                       "--steps", "12", "--pairs", "2", "--updates", "1536", "--workers", "4",
                       "--metered", "--context", "--extend"],
                 hashes=dict(zip(c.FILES, c.OLD)) | {"engine.cpp":"immutable",
                                                     "run192.py":sorted(c.RUNNERS)[0]})
    monkeypatch.setattr(c, "TRAIN_MANIFEST", c.digest(c.canonical(train["hashes"])))
    new = deepcopy(train)
    new.update(argv=["deployment", "study192", "validate"], revision="different-launch-head")
    new["hashes"].update(zip(c.FILES, c.HASHES[c.SCALE]))
    return train, new


def test_only_exact_disabled_triplet_is_recognized(monkeypatch):
    train, run = metadata(monkeypatch)
    assert c.version(train, run) == c.SCALE
    for key in [*c.FILES, "engine.cpp", "run192.py"]:
        bad = deepcopy(run)
        bad["hashes"][key] = "unreviewed"
        with pytest.raises(ValueError):
            c.version(train, bad)
    bad = deepcopy(run)
    bad["hashes"]["validate192.py"] = c.HASHES[c.SNAP][2]
    with pytest.raises(ValueError, match="evaluator"):
        c.version(train, bad)
    for source in (run, train):
        source["argv"].append("--scale")
        with pytest.raises(ValueError):
            c.version(train, run)
        source["argv"].pop()
    run["dll"] = "other"
    with pytest.raises(ValueError, match="native"):
        c.version(train, run)


def test_changed_git_blob_rejected_without_running_it(monkeypatch):
    calls = []
    def fake(argv, cwd):
        calls.append(argv)
        return b"raise RuntimeError('not executable evidence')"
    monkeypatch.setattr(c.subprocess, "check_output", fake)
    with pytest.raises(ValueError, match="unverified Git source"):
        c.git_proof()
    assert calls == [["git", "--no-replace-objects", "cat-file", "blob", c.TRAIN+":training/agent192.py"]]


def arrays():
    data = {k:np.zeros(3, dtype="float64") for k in c.KEYS}
    data["x"] = np.ones((2, 2), dtype="uint8")
    data["paths"] = np.array([2, 5, 8], dtype="int64")
    return data


def test_all_arrays_bit_exact_and_dtype_shape_key_sensitive(tmp_path):
    a, b = tmp_path/"a.npz", tmp_path/"b.npz"
    data = arrays()
    np.savez(a, **data)
    np.savez_compressed(b, **data)
    assert c.identical_arrays(a, b) == c.identical_arrays(a, a)
    for key in c.KEYS:
        wrong = arrays()
        wrong[key].view(np.uint8).flat[0] ^= 1
        np.savez(b, **wrong)
        with pytest.raises(ValueError, match="bit mismatch"):
            c.identical_arrays(a, b)
    for replacement in (np.array([-0., 0., 0.]), np.zeros(3, dtype="int64"), np.zeros((3, 1))):
        np.savez(b, **(data | {"logp":replacement}))
        with pytest.raises(ValueError, match="bit mismatch"):
            c.identical_arrays(a, b)
    data.pop("offered")
    np.savez(b, **data)
    with pytest.raises(ValueError, match="keys"):
        c.identical_arrays(a, b)


def test_dual_witness_rejects_wrong_weights_and_nontiming_metrics(tmp_path, monkeypatch):
    train, run = metadata(monkeypatch)
    monkeypatch.setattr(c, "folder", lambda name: tmp_path/name)
    # The separate duration tests exercise the full synthetic ledger audit.
    monkeypatch.setattr(c, "system", lambda rows, files: None)
    (tmp_path/"h3_duration").mkdir()
    (tmp_path/"h3_duration"/"w00096.pt").write_bytes(b"dummy weights")
    monkeypatch.setattr(c, "WEIGHTS", c.digest(b"dummy weights"))
    results = {c.LABEL:{"delay":2.}}
    monkeypatch.setattr(c, "SUMMARY", c.digest(c.canonical(results)))
    for name, rev, time in (("h3_dev_0_96", c.SNAP, 3), ("h3_compat_96", c.SCALE, 2)):
        path = tmp_path/name
        path.mkdir()
        run["hashes"].update(zip(c.FILES, c.HASHES[rev]))
        run["argv"][3:] = ["--snapshot", "--run", name, "--first", "0", "--systems", "12",
                           "--steps", "12", "--workers", str(time), "--groups", "h3_duration:96:base"]
        (path/"run.json").write_bytes(c.canonical(run))
        (path/"sources.json").write_bytes(c.canonical({c.LABEL:c.WEIGHTS}))
        (path/"summary.json").write_bytes(c.canonical(dict(wall=time, results=results)))
        details = []
        for i in range(12):
            row = dict(actor_s=time, engine_s=time, wall_s=time, elapsed_physical=90000.,
                       arm=0, index=i, steps=12, split="dev", update=None, hash=i, seed=i)
            (path/f"{i}.json").write_bytes(c.canonical({c.LABEL:[row]}))
            file = path/f"{i}_{c.LABEL}_0.npz"
            np.savez(file, **arrays())
            details.append([c.digest(c.row_bytes(row)), c.identical_arrays(file, file)])
    monkeypatch.setattr(c, "REPLAY", c.digest(c.canonical(details)))
    assert c.replay_proof(train)["systems"] == 12
    last = path/"11.json"
    original = last.read_bytes()
    for key in ("hash", "seed", "elapsed_physical"):
        data = json.loads(original)
        data[c.LABEL][0][key] += 1
        last.write_bytes(c.canonical(data))
        with pytest.raises(ValueError, match="non-timing"):
            c.replay_proof(train)
    last.write_bytes(original)
    (path/"sources.json").write_bytes(c.canonical({c.LABEL:"not the same checkpoint"}))
    with pytest.raises(ValueError, match="checkpoint SHA"):
        c.replay_proof(train)
