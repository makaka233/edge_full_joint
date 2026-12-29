"""H7 30-parameter development queue. Only dispatch frozen validation commands.

python -B -m research.REBUILD192.loginlinear_panels --out queue_h
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import time

from . import admission_panels as full, compact_panels as grid, group_panels as group
from .admission_panels import read, occupied
from .panels import OUT, ROOT, ready, sha
from .group_panels import blob, git_digest


SOURCE = "h7_linear"
LOCK = "9bb74cecdcebe2d758bc28af2b1a60ae4564d7d9"
QUEUES = (*group.QUEUES, "queue_g")
WAIT = 3*3600
TRAIN = ["study192", "loginlinear", "learn", "--run", SOURCE, "--seed", "192941", "--updates", "1536",
         "--pairs", "2", "--steps", "12", "--workers", "4"]
MODULES = ("loginlinear192.py", "linear192.py", "compact192.py", "admission192.py")


def plan():
    for job in grid.plan():
        if (job["src"] != grid.SOURCE or job["cmd"][4:7] != ["study192", "compact", "validate"]
                or job["name"] != f"compact_dev_{job['first']}_{job['update']}"):
            raise ValueError("unexpected shared control grid")
        name = f"loginlinear_dev_{job['first']}_{job['update']}"
        replace = {job["name"]: name, grid.SOURCE: SOURCE, "compact": "loginlinear"}
        yield dict(job, name=name, src=SOURCE, cmd=[replace.get(v, v) for v in job["cmd"]])


def dispatch_matches(locked, head, local):
    """Compare the entire study192 prefix. Older rounds dispatch only after its return."""
    def scope(data):
        prefix, marker, _ = data.replace(b"\r\n", b"\n").partition(b"        return study192(entry[1:])\n")
        return prefix if marker else None

    old, cur = scope(locked), scope(head)
    if not old or not cur or cur != scope(local):
        return False
    start, sep, end = old.partition(b'        if entry[1:2] == ["loginlinear"]:\n')
    if not sep or not cur.startswith(start) or not cur.endswith(sep+end):
        return False
    extra = cur[len(start):-len(sep+end)]
    seen = set()
    while extra:
        m = re.match(rb'        if entry\[1:2\] == \["([a-z][a-z0-9_]*)"\]:\n', extra)
        if not m or m[0] in old or m[1] in seen:
            return False
        seen.add(m[1])
        name = m[1]+b"192"
        branch = (m[0]+b"            from training."+name+b" import main as "+name+b"\n"
                  +b"            return "+name+b"(entry[2:])\n")
        if not extra.startswith(branch):
            return False
        extra = extra[len(branch):]
    return True


def source_ready():
    path = "training/deployment.py"
    return (dispatch_matches(blob(LOCK, path), blob("HEAD", path), (ROOT/path).read_bytes())
            and not subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=all", "--",
                                             "training/*192.py", "simulation/*192.py",
                                             "simulation/edge192"], cwd=ROOT))


def training_source():
    raw = (OUT/SOURCE/"run.json").read_bytes()
    run, old = json.loads(raw), read(OUT/full.SOURCE/"run.json")
    rev = run["revision"]
    if (not re.fullmatch("[0-9a-f]{40}", rev) or run["argv"][1:] != TRAIN or run["dll"] != old["dll"]
            or run.get("world_dll") or old["argv"][1:] != full.TRAIN
            or any(run["hashes"].get(k) != v for k, v in old["hashes"].items())):
        raise ValueError("H7 shared control training command, DLL or H7 source mismatch")
    entry = "training/deployment.py"
    current = blob(rev, entry)
    if not dispatch_matches(blob(LOCK, entry), current, current):
        raise ValueError("unexpected training dispatcher")
    for k in MODULES:
        path = "training/"+k
        if not (sha(ROOT/path) == git_digest(LOCK, path) == run["hashes"][k] == git_digest(rev, path)):
            raise ValueError("changed H7 shared control dependency "+k)
    return run, hashlib.sha256(raw).hexdigest()


def check(job, train):
    root = OUT/job["name"]
    meta, summary = read(root/"run.json"), read(root/"summary.json")
    keys = {f"{SOURCE}-{u}-base": u for u in job["at"]}
    hashes = {k: sha(OUT/SOURCE/f"w{u:05d}.pt") for k, u in keys.items()}
    if (meta["argv"][1:] != job["cmd"][4:] or meta["dll"] != train["dll"] or meta.get("world_dll")
            or any(meta["hashes"].get(k) != v for k, v in train["hashes"].items())
            or read(root/"sources.json") != hashes or summary["results"].keys() != keys.keys()):
        raise ValueError("H7 shared control panel source mismatch")
    entry = "training/deployment.py"
    current = blob(meta["revision"], entry)
    if not dispatch_matches(blob(train["revision"], entry), current, current):
        raise ValueError("changed validation dispatcher")
    rows = {k: [] for k in keys}
    for i in range(job["first"], job["first"]+job["systems"]):
        data = read(root/f"{i}.json")
        if set(data) != set(keys) or any(len(a) != 1 for a in data.values()):
            raise ValueError("wrong panel or arm count")
        if len({(a[0]["hash"], a[0]["requests"]) for a in data.values()}) != 1:
            raise ValueError("external stream changed")
        for k, (r,) in data.items():
            if ((r["index"], r["split"], r["arm"], r["steps"]) != (i, "dev", 0, job["steps"])
                    or r["observations"] != 2*keys[k] or not 0 <= r["integration_error"] <= 1.e-7
                    or not (root/f"{i}_{k}_0.npz").is_file()):
                raise ValueError("wrong panel system, replay or missing tape")
            rows[k].append(r)
    for k, cases in rows.items():
        a = summary["results"][k]
        n = sum(r["requests"] for r in cases)
        if (a["cases"] != len(cases) or a["requests"] != n or n <= 0
                or a["peak"] != max(r["backlog"] for r in cases)
                or a["severe"] != sum(r["backlog"] > 10000 for r in cases)
                or not math.isclose(a["delay"], sum(r["total"] for r in cases)/n,
                                    abs_tol=1.e-12, rel_tol=1.e-12)):
            raise ValueError("summary mismatch")
    return dict(sha=sha(root/"summary.json"), results=summary["results"], seconds=summary["wall"])


def available():
    if sum(occupied(q) for q in QUEUES) >= 2:
        return False
    # Do not start in the middle of an unpublished command addition.
    return source_ready()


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
    t = time.monotonic()
    with (dest/"plan.json").open("x", encoding="utf8") as f:
        json.dump(dict(jobs=jobs, script=sha(Path(__file__)), grid=sha(Path(grid.__file__)), training=stamp,
                       peers=QUEUES, wait_s=WAIT, anchor=LOCK, training_revision=train["revision"],
                       revision=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                                        text=True).strip()), f, indent=2)

    def log(event, job, **details):
        line = json.dumps(dict(time=time.time(), event=event, job=job["name"], **details), allow_nan=False)
        with (dest/"events.jsonl").open("a", encoding="utf8") as stream:
            print(line, file=stream)
        print(line, flush=True)

    def verify():
        if stamp != sha(OUT/SOURCE/"run.json") or any(
                sha(ROOT/"training"/k) != train["hashes"][k] for k in MODULES):
            raise ValueError("H7 shared control changed during evaluation")

    for job in jobs:
        try:
            if (OUT/job["name"]).exists():
                verify()
                log("checked", job, **check(job, train))
                continue
            deadline = time.monotonic()+WAIT
            while not (ready(job) and available()):
                if time.monotonic() >= deadline:
                    raise TimeoutError("no committed weights, clean source or evaluation slot")
                time.sleep(15)
            verify()
            with (dest/(job["name"]+".log")).open("xb") as stream:
                child = subprocess.Popen(job["cmd"], cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
                                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                log("started", job, pid=child.pid)
                rc = child.wait()
            if rc:
                raise RuntimeError(f"{job['name']} exit {rc}")
            verify()
            log("finished", job, **check(job, train))
        except Exception as exc:
            log("failed", job, error=str(exc))
            raise
    with (dest/"finished.json").open("x", encoding="utf8") as f:
        json.dump(dict(count=len(jobs), seconds=time.monotonic()-t), f)


if __name__ == "__main__":
    main()
