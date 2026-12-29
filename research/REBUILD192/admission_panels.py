"""Frozen H7 development grid. Run from the project root after H7 starts.

python -B -m research.REBUILD192.admission_panels --out queue_d

Only validates checkpoints. A slot check observes queues A/B/C at dispatch
time. Their existing schedulers are independent and do not take a shared lock.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import time

from .panels import OUT, ROOT, ready, sha

SOURCE = "h7_login"
MODULE = "training/admission192.py"
TRAIN = ["study192", "admission", "learn", "--run", SOURCE, "--seed", "192941",
         "--steps", "12", "--pairs", "2", "--updates", "1536", "--workers", "4"]
SHORT = [48, 96, 160, 256, 384, 512, 640, 768, 896, 960, 1000, 1024, 1152, 1280, 1408, 1536]
LONG = [48, 512, 1000, 1536]
QUEUES = ("queue_a", "queue_b", "queue_c")
WAIT = 7200


def plan():
    for u in SHORT:
        for first, size, steps in ((0, 12, 12), (24, 12, 12), (36, 8, 336)):
            if steps == 336 and u not in LONG:
                continue
            at = {48: [0, 8, 24, 48], 1000: [992, 1000]}.get(u, [u]) if steps == 12 else [u]
            name = f"h7_dev_{first}_{u}"
            cmd = [sys.executable, "-B", "-m", "training.deployment", "study192", "admission",
                   "validate", "--run", name, "--source", SOURCE, "--first", str(first),
                   "--systems", str(size), "--steps", str(steps), "--workers", "2", "--at", *map(str, at)]
            yield dict(src=SOURCE, name=name, first=first, systems=size, steps=steps, at=at, update=u, cmd=cmd)


def read(path):
    return json.loads(path.read_bytes())


def training_source():
    raw = (OUT/SOURCE/"run.json").read_bytes()
    meta = json.loads(raw)
    rev = meta["revision"]
    if meta["argv"][1:] != TRAIN or not re.fullmatch("[0-9a-f]{40}", rev):
        raise ValueError("wrong training command or revision")
    # Bind the newly introduced LF module to the actual training commit.
    # A later unrelated commit must not change this identity.
    module = subprocess.check_output(["git", "show", rev+":"+MODULE], cwd=ROOT)
    expected = meta["hashes"].get(Path(MODULE).name)
    if expected != hashlib.sha256(module).hexdigest() or expected != sha(ROOT/MODULE):
        raise ValueError("training admission module differs from source revision")
    return meta, hashlib.sha256(raw).hexdigest()


def check(j, train=None):
    if train is None:
        train, _ = training_source()
    d = OUT/j["name"]
    info = read(d/"run.json")
    if (info["argv"][1:] != j["cmd"][4:] or info["dll"] != train["dll"] or
            any(info["hashes"].get(k) != v for k, v in train["hashes"].items())):
        raise ValueError("wrong validation command, engine or source hashes")
    keys = {f"{SOURCE}-{k}-base": k for k in j["at"]}
    sources = {g: sha(OUT/SOURCE/f"w{k:05d}.pt") for g, k in keys.items()}
    summary = read(d/"summary.json")
    if read(d/"sources.json") != sources or set(summary["results"]) != set(keys):
        raise ValueError("model mismatch")
    rows = {g: [] for g in keys}
    for i in range(j["first"], j["first"] + j["systems"]):
        data = read(d/f"{i}.json")
        if set(data) != set(keys):
            raise ValueError("missing checkpoint")
        for g, cases in data.items():
            if len(cases) != 1:
                raise ValueError("wrong number of cases")
            r = cases[0]
            if ((r["index"], r["split"], r["arm"], r["steps"]) != (i, "dev", 0, j["steps"]) or
                    r["observations"] != 2*keys[g] or not 0 <= r["integration_error"] <= 1e-7 or
                    not (d/f"{i}_{g}_0.npz").is_file()):
                raise ValueError("incorrect system, observations, replay or tape")
            rows[g].append(r)
        if len({(v[0]["hash"], v[0]["requests"]) for v in data.values()}) != 1:
            raise ValueError("different external requests")
    for g, cases in rows.items():
        result = summary["results"][g]
        n = sum(r["requests"] for r in cases)
        if (result["cases"] != len(cases) or result["requests"] != n or n <= 0 or
                result["peak"] != max(r["backlog"] for r in cases) or
                result["severe"] != sum(r["backlog"] > 10000 for r in cases) or
                not math.isclose(result["delay"], sum(r["total"] for r in cases)/n,
                                 rel_tol=1e-12, abs_tol=1e-12)):
            raise ValueError("inconsistent panel summary")
    return dict(results=summary["results"], sha=sha(d/"summary.json"), seconds=summary["wall"])


def occupied(queue):
    try:
        data = (OUT/queue/"events.jsonl").read_bytes()
    except FileNotFoundError:
        # The queue can be waiting for its first checkpoint with only plan.json.
        return False
    if not data:
        return False
    if not data.endswith(b"\n"):
        return True  # partial write
    try:
        return json.loads(data.splitlines()[-1])["event"] not in ("checked", "finished", "failed")
    except (IndexError, KeyError, TypeError, ValueError):
        return True


def available():
    return sum(occupied(q) for q in QUEUES) < 2


def wait_for(j):
    deadline = time.monotonic() + WAIT
    while time.monotonic() < deadline:
        if ready(j) and available():
            return
        time.sleep(min(15, max(0., deadline-time.monotonic())))
    raise TimeoutError(f"{j['name']}: no checkpoint or evaluation slot within two hours")


def main(argv=None):
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    if Path.cwd() != ROOT or not args.out.isidentifier() or args.out in QUEUES:
        raise ValueError("project root or output")
    train, stamp = training_source()
    jobs = list(plan())
    dest = OUT/args.out
    dest.mkdir()
    start = time.monotonic()
    with (dest/"plan.json").open("x", encoding="utf8") as f:
        json.dump(dict(jobs=jobs, script=sha(Path(__file__)), training=stamp,
                       training_revision=train["revision"], admission_sha=train["hashes"][Path(MODULE).name],
                       revision=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                                        text=True).strip()), f, indent=2)

    def log(event, job, **data):
        line = json.dumps(dict(time=time.time(), event=event, job=job["name"], **data), allow_nan=False)
        with (dest/"events.jsonl").open("a", encoding="utf8") as f:
            print(line, file=f)
        print(line, flush=True)

    def verify():
        if (stamp != sha(OUT/SOURCE/"run.json") or
                sha(ROOT/MODULE) != train["hashes"][Path(MODULE).name]):
            raise ValueError("source changed during evaluation queue")

    for j in jobs:
        if (OUT/j["name"]).exists():
            verify()
            log("checked", j, **check(j, train))
            continue
        wait_for(j)
        verify()
        with (dest/(j["name"]+".log")).open("xb") as out:
            child = subprocess.Popen(j["cmd"], stdout=out, stderr=subprocess.STDOUT, cwd=ROOT)
            log("started", j, pid=child.pid)
            rc = child.wait()
        if rc:
            log("failed", j, exit=rc)
            raise RuntimeError(j["name"])
        try:
            verify()
            report = check(j, train)
        except Exception as exc:
            log("failed", j, error=str(exc))
            raise
        log("finished", j, **report)
    with (dest/"finished.json").open("x", encoding="utf8") as f:
        json.dump(dict(count=len(jobs), seconds=time.monotonic()-start), f)


if __name__ == "__main__":
    main()
