"""In-memory H8 queue tests. No real run, evaluation process or output directory."""
import hashlib
import itertools
import json
from pathlib import Path

import pytest

from research.REBUILD192 import admission_panels as h7
from research.REBUILD192 import balanced_panels as queue


def test_h8_matches_entire_h7_grid_without_mutating_it():
    original = list(h7.plan())
    jobs = list(queue.plan())
    assert original == list(h7.plan())
    assert len(jobs) == len({j["name"] for j in jobs}) == 36
    assert sum(len(j["at"])*j["systems"] for j in jobs) == 512
    day = [0, 8, 24, 48, 96, 160, 256, 384, 512, 640, 768, 896, 960, 992,
           1000, 1024, 1152, 1280, 1408, 1536]
    for first in (0, 24, 36):
        grid = [48, 512, 1000, 1536] if first == 36 else day
        assert [u for j in jobs if j["first"] == first for u in j["at"]] == grid
    for job, ref in zip(jobs, original, strict=True):
        assert job["src"] == "h8_balance" and job["name"] == ref["name"].replace("h7_dev", "h8_dev")
        assert job["update"] == max(job["at"])
        assert job["cmd"] == [s.replace("h7_dev", "h8_dev").replace("h7_login", "h8_balance")
                              if s != "admission" else "stagebalance" for s in ref["cmd"]]
        assert job["cmd"][4:7] == ["study192", "stagebalance", "validate"]


@pytest.fixture
def files(monkeypatch):
    data = {}

    def get(path):
        if path not in data:
            raise FileNotFoundError(path)
        value = data[path]
        return value if isinstance(value, bytes) else json.dumps(value).encode()

    monkeypatch.setattr(Path, "read_bytes", get)
    monkeypatch.setattr(Path, "is_file", lambda p: p in data)
    return data


def test_source_git_manifest_and_worktree(files, monkeypatch):
    module = queue.ROOT/"training/stagebalance192.py"
    source = queue.OUT/"h8_balance"/"run.json"
    rev = "a"*40
    raw = b"# frozen source\n"
    files[module] = raw
    files[source] = dict(argv=["deployment.py", "study192", "stagebalance", "learn", "--run", "h8_balance",
                               "--seed", "192941", "--steps", "12", "--pairs", "2", "--updates", "1536",
                               "--workers", "4"], revision=rev, hashes={"stagebalance192.py": hashlib.sha256(raw).hexdigest()})

    def git(cmd, cwd):
        assert cmd == ["git", "--no-replace-objects", "cat-file", "blob", rev+":training/stagebalance192.py"]
        assert cwd == queue.ROOT
        return raw

    monkeypatch.setattr(queue.subprocess, "check_output", git)
    assert queue.training_source() == (files[source], queue.sha(source))
    files[module] += b"changed"
    with pytest.raises(ValueError, match="module"):
        queue.training_source()
    files[source]["hashes"]["stagebalance192.py"] = queue.sha(module)
    with pytest.raises(ValueError, match="module"):
        queue.training_source()
    files[source]["argv"][-1] = "1"
    with pytest.raises(ValueError, match="command"):
        queue.training_source()


def test_peer_count_partial_and_missing_logs(files):
    assert queue.QUEUES == ("queue_a", "queue_b", "queue_c", "queue_d")
    paths = [queue.OUT/q/"events.jsonl" for q in queue.QUEUES]
    active = b'{"event":"started"}\r\n'
    done = b'{"event":"finished"}\n'
    assert queue.available()
    for flags in itertools.product((False, True), repeat=4):
        for path, flag in zip(paths, flags):
            files[path] = done+active if flag else active+done
        assert queue.available() == (sum(flags) < 2)
    files.clear()
    files[paths[0]] = active
    for ambiguous in (b'{"event":"fin', b'invalid\n', b'{}\n'):
        files[paths[3]] = active+ambiguous
        assert not queue.available()
    for end in (b'{"event":"failed"}\n', b'{"event":"checked"}\n', done):
        files[paths[3]] = active+end
        assert queue.available()


def test_three_hour_timeout_per_job_without_launch(monkeypatch):
    clock = [0.]
    monkeypatch.setattr(queue.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(queue.time, "sleep", lambda dt: clock.__setitem__(0, clock[0]+dt))
    monkeypatch.setattr(queue, "ready", lambda j: clock[0] > 15.)
    monkeypatch.setattr(queue, "available", lambda: clock[0] >= 45.)
    job = next(queue.plan())
    queue.wait_for(job)
    assert clock[0] == 45.
    monkeypatch.setattr(queue, "available", lambda: False)
    with pytest.raises(TimeoutError):
        queue.wait_for(job)
    assert clock[0] == 45. + 10800.
    monkeypatch.setattr(queue, "ready", lambda j: False)
    monkeypatch.setattr(queue, "available", lambda: True)
    with pytest.raises(TimeoutError):
        queue.wait_for(job)
    assert clock[0] == 45. + 21600.


@pytest.mark.parametrize("first, update", [(0, 48), (24, 1000), (36, 1536)])
def test_models_and_request_inventory(files, first, update):
    job = next(j for j in queue.plan() if (j["first"], j["update"]) == (first, update))
    train = dict(dll="test.dll", hashes={"stagebalance192.py": "same"})
    root = queue.OUT/job["name"]
    files[root/"run.json"] = dict(train, argv=["deployment.py", *job["cmd"][4:]])
    groups = {f"h8_balance-{u}-base": u for u in job["at"]}
    sources, results = {}, {}
    for g, u in groups.items():
        path = queue.OUT/"h8_balance"/f"w{u:05d}.pt"
        files[path] = str(u).encode()
        sources[g] = queue.sha(path)
        results[g] = dict(cases=job["systems"], requests=10*job["systems"], delay=2., peak=10001, severe=1)
    files[root/"sources.json"] = sources
    files[root/"summary.json"] = dict(results=results, wall=15.)
    for i in range(first, first+job["systems"]):
        files[root/f"{i}.json"] = {
            g: [dict(index=i, arm=0, split="dev", steps=job["steps"], observations=2*u, integration_error=1e-9,
                     requests=10, hash=i, total=20., backlog=10001 if i == first else 10000)]
            for g, u in groups.items()}
        for g in groups:
            files[root/f"{i}_{g}_0.npz"] = b"test"
    assert queue.check(job, train)["results"] == results
    label = f"h8_balance-{update}-base"
    row = files[root/f"{first}.json"][label][0]
    for k, bad in (("observations", update), ("integration_error", float("nan")), ("arm", 1)):
        old, row[k] = row[k], bad
        with pytest.raises(ValueError):
            queue.check(job, train)
        row[k] = old
    if len(groups) > 1:
        row["hash"] += 1
        with pytest.raises(ValueError, match="requests"):
            queue.check(job, train)
        row["hash"] -= 1
    results[label]["severe"] = 0
    with pytest.raises(ValueError, match="summary"):
        queue.check(job, train)
    sources[label] = "wrong"
    with pytest.raises(ValueError, match="model"):
        queue.check(job, train)
    files[root/"run.json"]["dll"] = "other.dll"
    with pytest.raises(ValueError, match="engine"):
        queue.check(job, train)
