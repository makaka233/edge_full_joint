"""H8 checkpoint evaluation queue. Run at the project root after H8 starts.

python -B -m research.REBUILD192.balanced_panels --out queue_e

Inspect peers A through D at dispatch. They have no shared reservation lock.
Wait at most three hours per job for a committed checkpoint and an open slot.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import time

from . import admission_panels as previous, panels
from .admission_panels import occupied, read
from .panels import OUT, ROOT, ready, sha


SOURCE = "h8_balance"
MODULE = "training/stagebalance192.py"
TRAIN = ["study192", "stagebalance", "learn", "--run", SOURCE, "--seed", "192941",
         "--steps", "12", "--pairs", "2", "--updates", "1536", "--workers", "4"]
QUEUES = (*previous.QUEUES, "queue_d")
WAIT = 3*3600


def plan():
    """Reuse H7's exact checkpoint bundles, validation arguments and job order."""
    for job in previous.plan():
        if (job["cmd"][4:7] != ["study192", "admission", "validate"] or
                job["name"] != f"h7_dev_{job['first']}_{job['update']}"):
            raise ValueError("unexpected H7 validation grid")
        name = f"h8_dev_{job['first']}_{job['update']}"
        replace = {job["name"]: name, job["src"]: SOURCE, "admission": "stagebalance"}
        cmd = [replace.get(word, word) for word in job["cmd"]]
        yield dict(job, name=name, src=SOURCE, cmd=cmd)


def training_source():
    raw = (OUT/SOURCE/"run.json").read_bytes()
    meta = json.loads(raw)
    rev = meta["revision"]
    if meta["argv"][1:] != TRAIN or not re.fullmatch("[0-9a-f]{40}", rev):
        raise ValueError("wrong H8 training command or revision")
    module = subprocess.check_output(["git", "--no-replace-objects", "cat-file", "blob", rev+":"+MODULE],
                                     cwd=ROOT)
    expected = meta["hashes"].get(Path(MODULE).name)
    if expected != hashlib.sha256(module).hexdigest() or expected != sha(ROOT/MODULE):
        raise ValueError("training stagebalance module differs from source revision")
    return meta, hashlib.sha256(raw).hexdigest()


def check(job, train=None):
    if train is None:
        train, _ = training_source()
    dest = OUT/job["name"]
    info = read(dest/"run.json")
    if (info["argv"][1:] != job["cmd"][4:] or info["dll"] != train["dll"] or
            any(info["hashes"].get(k) != v for k, v in train["hashes"].items())):
        raise ValueError("wrong validation command, engine or source hashes")
    keys = {f"{SOURCE}-{u}-base": u for u in job["at"]}
    sources = {g: sha(OUT/SOURCE/f"w{u:05d}.pt") for g, u in keys.items()}
    summary = read(dest/"summary.json")
    if read(dest/"sources.json") != sources or set(summary["results"]) != set(keys):
        raise ValueError("model mismatch")
    rows = {g: [] for g in keys}
    for i in range(job["first"], job["first"]+job["systems"]):
        data = read(dest/f"{i}.json")
        if set(data) != set(keys):
            raise ValueError("missing checkpoint")
        for g, cases in data.items():
            if len(cases) != 1:
                raise ValueError("wrong number of arms")
            r = cases[0]
            if ((r["index"], r["split"], r["arm"], r["steps"]) != (i, "dev", 0, job["steps"]) or
                    r["observations"] != 2*keys[g] or not 0 <= r["integration_error"] <= 1.e-7 or
                    not (dest/f"{i}_{g}_0.npz").is_file()):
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
                                 rel_tol=1.e-12, abs_tol=1.e-12)):
            raise ValueError("inconsistent panel summary")
    return dict(results=summary["results"], sha=sha(dest/"summary.json"), seconds=summary["wall"])


def available():
    return sum(occupied(q) for q in QUEUES) < 2


def wait_for(job):
    deadline = time.monotonic()+WAIT
    while time.monotonic() < deadline:
        if ready(job) and available():
            return
        time.sleep(min(15., max(0., deadline-time.monotonic())))
    raise TimeoutError(f"{job['name']}: no checkpoint or evaluation slot within three hours")


def main(argv=None):
    cli = argparse.ArgumentParser(allow_abbrev=False)
    cli.add_argument("--out", required=True)
    args = cli.parse_args(argv)
    if Path.cwd() != ROOT or not args.out.isidentifier() or args.out in QUEUES:
        raise ValueError("project root or output")
    train, stamp = training_source()
    jobs = list(plan())
    dest = OUT/args.out
    dest.mkdir()
    started = time.monotonic()
    with (dest/"plan.json").open("x", encoding="utf8") as f:
        json.dump(dict(jobs=jobs, script=sha(Path(__file__)), training=stamp,
                       dependencies={Path(m.__file__).name: sha(Path(m.__file__)) for m in (previous, panels)},
                       training_revision=train["revision"], stagebalance_sha=train["hashes"][Path(MODULE).name],
                       peers=QUEUES, wait_s=WAIT, revision=subprocess.check_output(
                           ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()), f, indent=2)

    def log(event, job, **data):
        line = json.dumps(dict(time=time.time(), event=event, job=job["name"], **data), allow_nan=False)
        with (dest/"events.jsonl").open("a", encoding="utf8") as f:
            print(line, file=f)
        print(line, flush=True)

    def verify():
        if (stamp != sha(OUT/SOURCE/"run.json") or
                sha(ROOT/MODULE) != train["hashes"][Path(MODULE).name]):
            raise ValueError("source changed during evaluation queue")

    for job in jobs:
        try:
            if (OUT/job["name"]).exists():
                verify()
                log("checked", job, **check(job, train))
                continue
            wait_for(job)
            verify()
            with (dest/(job["name"]+".log")).open("xb") as out:
                child = subprocess.Popen(job["cmd"], stdout=out, stderr=subprocess.STDOUT, cwd=ROOT)
                log("started", job, pid=child.pid)
                rc = child.wait()
            if rc:
                raise RuntimeError(f"{job['name']} exit {rc}")
            verify()
            report = check(job, train)
        except Exception as exc:
            log("failed", job, error=str(exc))
            raise
        log("finished", job, **report)
    with (dest/"finished.json").open("x", encoding="utf8") as f:
        json.dump(dict(count=len(jobs), seconds=time.monotonic()-started), f)


if __name__ == "__main__":
    main()
