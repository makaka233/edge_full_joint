"""In-memory admission queue tests. No trainer or evaluation processes."""
import hashlib
import json
from pathlib import Path

import pytest

from research.REBUILD192 import admission_panels as queue
from research.REBUILD192 import ensemble_panels


def test_h7_grid_and_exact_commands():
    jobs = list(queue.plan())
    assert len(jobs) == len({j["name"] for j in jobs}) == 36
    full = [0, 8, 24, 48, 96, 160, 256, 384, 512, 640, 768, 896, 960, 992, 1000, 1024,
            1152, 1280, 1408, 1536]
    for first in (0, 24, 36):
        expected = full if first < 36 else [48, 512, 1000, 1536]
        assert [u for j in jobs if j["first"] == first for u in j["at"]] == expected
    for j, h6 in zip(jobs, ensemble_panels.plan(), strict=True):
        assert j["src"] == "h7_login" and j["name"] == h6["name"].replace("h6_dev", "h7_dev")
        assert j["update"] == max(j["at"])
        assert j["cmd"] == [s.replace("h6_dev", "h7_dev").replace("h6_joint", "h7_login")
                            if s != "ensemble" else "admission" for s in h6["cmd"]]
        assert j["cmd"][4:7] == ["study192", "admission", "validate"]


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


def test_source_bound_to_git_blob_manifest_and_worktree(files, monkeypatch):
    module = queue.ROOT/"training/admission192.py"
    source = queue.OUT/"h7_login"/"run.json"
    rev = "a"*40
    raw = b"# frozen source\n"
    files[module] = raw
    files[source] = dict(argv=["deployment.py", "study192", "admission", "learn",
                               "--run", "h7_login", "--seed", "192941", "--steps", "12",
                               "--pairs", "2", "--updates", "1536", "--workers", "4"],
                         revision=rev, hashes={"admission192.py": hashlib.sha256(raw).hexdigest()})

    def git(cmd, cwd):
        assert cmd == ["git", "show", rev+":training/admission192.py"] and cwd == queue.ROOT
        return raw

    monkeypatch.setattr(queue.subprocess, "check_output", git)
    assert queue.training_source() == (files[source], queue.sha(source))
    files[module] += b"changed"
    with pytest.raises(ValueError, match="module"):
        queue.training_source()
    files[source]["hashes"]["admission192.py"] = queue.sha(module)
    with pytest.raises(ValueError, match="module"):
        queue.training_source()
    files[source]["argv"][-1] = "1"
    with pytest.raises(ValueError, match="command"):
        queue.training_source()


def test_slots_including_waiting_and_partial_peer_logs(files):
    paths = [queue.OUT/q/"events.jsonl" for q in ("queue_a", "queue_b", "queue_c")]
    active = b'{"event":"started"}\r\n'
    done = b'{"event":"finished"}\n'
    assert queue.available()
    files[paths[0]] = active
    assert queue.available()
    files[paths[1]] = done+active
    assert not queue.available()
    files[paths[1]] += done
    assert queue.available()
    files[paths[2]] = active + b'{"event":"fin'
    assert not queue.available()
    files[paths[2]] = active + b"broken\n"
    assert not queue.available()
    files[paths[2]] = active + b'{"event":"failed"}\n'
    assert queue.available()


def test_two_hours_per_job_without_launch(monkeypatch):
    now = [0.]
    monkeypatch.setattr(queue.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(queue.time, "sleep", lambda dt: now.__setitem__(0, now[0]+dt))
    monkeypatch.setattr(queue, "ready", lambda j: now[0] > 15.)
    monkeypatch.setattr(queue, "available", lambda: now[0] >= 45.)
    job = next(queue.plan())
    queue.wait_for(job)
    assert now[0] == 45.
    monkeypatch.setattr(queue, "available", lambda: False)
    with pytest.raises(TimeoutError):
        queue.wait_for(job)
    assert now[0] == 45. + 7200.
    monkeypatch.setattr(queue, "ready", lambda j: False)
    monkeypatch.setattr(queue, "available", lambda: True)
    with pytest.raises(TimeoutError):
        queue.wait_for(job)
    assert now[0] == 45. + 2*7200.


def test_check_each_model_and_request_population(files):
    job = next(queue.plan())
    train = dict(dll="test.dll", hashes={"admission192.py": "same"})
    root = queue.OUT/job["name"]
    files[root/"run.json"] = dict(train, argv=["deployment.py", *job["cmd"][4:]])
    groups = {f"h7_login-{u}-base": u for u in job["at"]}
    sources, results = {}, {}
    for g, u in groups.items():
        path = queue.OUT/"h7_login"/f"w{u:05d}.pt"
        files[path] = str(u).encode()
        sources[g] = queue.sha(path)
        results[g] = dict(cases=12, requests=120, delay=2., peak=10001, severe=1)
    files[root/"sources.json"] = sources
    files[root/"summary.json"] = dict(results=results, wall=15.)
    for i in range(12):
        files[root/f"{i}.json"] = {
            g: [dict(index=i, arm=0, split="dev", steps=12, observations=2*u, integration_error=1e-9,
                     requests=10, hash=i, total=20., backlog=10001 if i == 0 else 10000)]
            for g, u in groups.items()}
        for g in groups:
            files[root/f"{i}_{g}_0.npz"] = b"test"
    assert queue.check(job, train)["results"] == results
    row = files[root/"1.json"]["h7_login-8-base"][0]
    for k, bad in (("observations", 8), ("integration_error", float("nan")), ("hash", 55)):
        old, row[k] = row[k], bad
        with pytest.raises(ValueError):
            queue.check(job, train)
        row[k] = old
    results["h7_login-48-base"]["severe"] = 0
    with pytest.raises(ValueError, match="summary"):
        queue.check(job, train)
    sources["h7_login-0-base"] = sources["h7_login-8-base"]
    with pytest.raises(ValueError, match="model"):
        queue.check(job, train)
