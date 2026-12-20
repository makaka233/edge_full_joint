"""Paired two-week controls and isolated changes, via training.deployment."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from datetime import datetime
import json
import os
from pathlib import Path
import platform
import runpy
import shutil
import subprocess
import threading
import time

import numpy as np

from training.environment import Environment, load_library, read_catalog

TOOLS = runpy.run_path("tests/verify_rebuild90.py")
DLL, ENGINE, SEEDS = (TOOLS[k] for k in ("DLL", "ENGINE", "SEEDS"))
digest, encode, snapshot = (TOOLS[k] for k in ("digest", "encode", "snapshot"))
REF = Path("runs/results/REBUILD90/r1")
FIRST = Path("runs/results/REBUILD97/r1")
RUN = FIRST.parent/"r2"
CUTS = (1, 12, 36, 60, 84, 108, 132, 156, 166, 167)
LIMIT = 2700
SECONDS = 9000


def prepare():
    assert digest(DLL.read_bytes()) == ENGINE
    dll = load_library(DLL)
    cat = read_catalog(dll)
    ref = digest((REF/"end.json").read_bytes())
    assert ref == "a45042c3f2a70409070d54f6ce19cb44c7a18cabbb3eac4c8ccd85d62ad1c81e"
    hashes = json.loads((REF/"end.json").read_bytes())["files"]
    design, matrices, controls = {}, {}, {}
    for seed in SEEDS:
        path = REF/f"{seed}-base.jsonl"
        assert digest(path.read_bytes()) == hashes[path.name]
        header, start, *old = map(json.loads, path.read_text().splitlines())
        assert len(old) == 3
        controls[seed] = old
        frame = np.array(start["frame"])
        b = TOOLS["layouts"](cat, frame)[0]["B"]
        assert b.tolist() == header["maps"]["B"]
        pair = [int(np.flatnonzero(b[i] & b[i+1] & b[i+2]).item()) for i in (8, 17)]
        x = b.copy()
        x[:, pair] = b[:, pair[::-1]]
        assert (b != x).sum() == 12 and np.array_equal(b.sum(1), x.sum(1))
        quota = frame[32:96].reshape(2, 32).T
        assert np.all(x.T @ cat.stages[:, 6:8] <= quota)
        design[seed] = dict(start=start, pair=pair, B=b.tolist(), X=x.tolist())
        matrices[seed] = dict(B=b, X=x)
    return dll, dict(design=design, reference=ref, engine=ENGINE, horizon=168, cuts=CUTS,
                     seeds=SEEDS, costs=cat.stages[:, 6:8].tolist()), matrices, controls


def visible(prev, pair, last):
    n = np.array(prev["arrivals"]).reshape(8, 32, 8).sum((0, 1))*900
    f = prev["frame"]
    load = [round(n[s])*sum(f[112+i:115+i]) for s, i in [(3, 8), (6, 17)]]
    diff = (load[0]-load[1])*(f[pair[0]]-f[pair[1]])
    return "B" if diff > 0 else "X" if diff < 0 else last


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["rebuild97"])
    parser.parse_args()
    if not __debug__:
        raise ValueError("enable assertions")
    previous = json.loads((FIRST/"manifest.json").read_bytes())
    assert previous["sha"] == "1543f1ca3f5fcc3735298b03cc1e1334cdfa3789"
    epoch = datetime.fromisoformat(previous["started"].replace("Z", "+00:00")).timestamp()
    before = time.monotonic()-(time.time()-epoch+15)
    git = shutil.which("git") or r"C:\tool\Git\Git\cmd\git.exe"
    sha = subprocess.check_output([git, "rev-parse", "HEAD"], text=True).strip()
    subprocess.run([git, "diff", "--quiet", "HEAD", "--", "simulation/native", "training",
                    "tests/verify_rebuild90.py", __file__, str(DLL), "research/REBUILD97/PROTOCOL.md"],
                   check=True)
    dll, meta, maps, controls = prepare()
    prior = (FIRST/"calls.jsonl").read_text().splitlines()
    assert len(prior) == 182 and json.loads(prior[-1])["call"] == 182
    assert json.loads(encode(meta["design"])) == previous["design"]
    meta.update(sha=sha, previous=previous["sha"], prior_calls=len(prior), seconds=SECONDS,
                limit=LIMIT, first_files={p.name: digest(p.read_bytes()) for p in FIRST.iterdir()},
                python=platform.python_version(), numpy=np.__version__,
                started=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    RUN.mkdir(parents=True, exist_ok=False)
    (RUN/"manifest.json").write_text(encode(meta))
    timer = threading.Timer(SECONDS-35-(time.monotonic()-before), lambda: os._exit(124))
    timer.daemon = True
    timer.start()
    calls, lock, stop = 0, threading.Lock(), threading.Event()
    checkpoints, exogenous, fixed = {}, {}, {}

    def reserve(seed, arm, j, action):
        nonlocal calls
        with lock:
            if stop.is_set():
                raise RuntimeError("stopped")
            assert calls+len(prior) < LIMIT and time.monotonic()-before < SECONDS-35
            if calls % 24 == 0:
                assert sum(p.stat().st_size for p in RUN.iterdir()) < 870_000_000
            calls += 1
            data = dict(call=calls, seed=seed, arm=arm, period=j, action=action)
            with (RUN/"calls.jsonl").open("a") as stream:
                stream.write(encode(data)+"\n")
            return data

    def measure(seed, arm, env, prev, j, action):
        record = reserve(seed, arm, j, action)
        m = maps[seed][action]
        done = env.step(m)
        t = snapshot(env)
        with (RUN/f"{seed}-{arm}.jsonl").open("a") as out:
            out.write(encode(dict(record, end=t))+"\n")
        assert bool(done) == t["report"]["done"]
        if arm == "B" and j <= 3:
            assert dict(t, map="B") == controls[seed][j-1]
        if not t["risk"]["reason"]:
            u = t["report"]
            if j <= 168:
                assert u["time"] == 7200*j
            else:
                assert u["arrived"] == prev["report"]["arrived"]
            if done:
                assert j >= 168 and not u["pending"] and u["age"] == 0
            elif j <= 168:
                np.testing.assert_array_equal(env.observe()[0][6144:6848].reshape(22, 32), m)
                np.testing.assert_allclose(900*sum(t["occupancy"]),
                                           t["risk"]["area"]-prev["risk"]["area"], rtol=1e-7, atol=.001)
                assert round(900*sum(t["arrivals"])) == u["arrived"]-prev["report"]["arrived"]
            a = t["audit"]
            stamp = (a["counts"], a["marks"], a["fingerprint"])
            with lock:
                assert exogenous.setdefault((seed, min(j, 168)), stamp) == stamp
                if j < 168:
                    assert fixed.setdefault((seed, j), t["frame"]) == t["frame"]
        return t

    def ended(t):
        return t["risk"]["reason"] or t["report"]["done"]

    def save(seed, env, t, j):
        path = RUN/f"{seed}-cut{j:03}.bin"
        env.save(path)
        assert snapshot(env) == t
        checkpoints[seed, j] = path

    def full(seed, arm, env, start, end):
        prev, last = states[seed, arm]
        for j in range(start, end+1):
            if ended(prev):
                break
            if j <= 168:
                last = (arm if arm in ("B", "X") else "B" if j == 1 else
                        visible(prev, meta["design"][seed]["pair"], last))
            prev = measure(seed, arm, env, prev, j, last)
            if j <= len(first_rows[seed, arm]):
                assert prev == first_rows[seed, arm][j-1]["end"]
                assert last == first_rows[seed, arm][j-1]["action"]
            if arm == "V" and j == 1:
                assert dict(prev, map="B") == controls[seed][0]
            if arm == "B" and j in CUTS and not ended(prev):
                save(seed, env, prev, j)
            if j % 12 == 0 or ended(prev):
                print(seed, arm, j, prev["risk"]["reason"], calls, round(time.monotonic()-before, 1), flush=True)
        states[seed, arm] = prev, last
        if not ended(prev) and end < 168 and (arm != "B" or end not in CUTS):
            env.save(RUN/f"{seed}-{arm}-save{end:03}.bin")

    def fork(seed, j, arm, rows):
        with Environment(dll, seed, 168, occupancy=True) as env:
            env.restore(checkpoints[seed, j])
            row = snapshot(env)
            assert row == rows[j-1]
            name = f"{arm}{j:03}"
            limit = j+1 if arm == "H" else (171 if j >= 166 else j+2)
            for p in range(j+1, limit+1):
                action = "X" if arm == "P" and (p == j+1 or j == 167) else "B"
                row = measure(seed, name, env, row, p, action)
                if arm == "H":
                    assert row == rows[p-1]
                if ended(row):
                    break
        print(seed, name, calls, round(time.monotonic()-before, 1), flush=True)

    def checked_task(args):
        fn, *args = args
        try:
            if not stop.is_set():
                fn(*args)
        except Exception:
            stop.set()
            raise

    with ExitStack() as stack, ThreadPoolExecutor(max_workers=12) as pool:
        def batch(jobs):
            list(pool.map(checked_task, jobs))

        envs, states, first_rows = {}, {}, {}

        def read(path):
            return [json.loads(line) for line in path.read_text().splitlines()]

        def anchors(s):
            return [v["end"] for v in read(RUN/f"{s}-B.jsonl")]

        for seed in SEEDS:
            for arm in "BXV":
                first_rows[seed, arm] = read(FIRST/f"{seed}-{arm}.jsonl")
                env = stack.enter_context(Environment(dll, seed, 168, occupancy=True))
                states[seed, arm] = meta["design"][seed]["start"], "B"
                assert snapshot(env) == states[seed, arm][0]
                envs[seed, arm] = env
            rows = first_rows[seed, "B"]
            for cut in (1, 12):
                checkpoints[seed, cut] = FIRST/f"{seed}-cut{cut:03}.bin"
            with (RUN/f"{seed}-B.jsonl").open("x") as stream:
                for r in rows[:12]:
                    stream.write(encode(r)+"\n")
            hold = read(FIRST/f"{seed}-H001.jsonl")
            assert hold[0]["end"] == rows[1]["end"]
            (RUN/f"{seed}-H001.jsonl").write_text(encode(hold[0])+"\n")
            env = envs[seed, "B"]
            env.restore(checkpoints[seed, 12])
            assert snapshot(env) == rows[11]["end"]
            states[seed, "B"] = rows[11]["end"], "B"
            for i, rec in enumerate(rows, 1):
                t = rec["end"]
                a = t["audit"]
                exogenous[seed, i] = a["counts"], a["marks"], a["fingerprint"]
                fixed[seed, i] = t["frame"]

        def elapsed():
            return time.monotonic()-before

        def forks(cuts):
            points = [(s, j, anchors(s)) for j in cuts for s in SEEDS
                      if (s, j) in checkpoints and len(anchors(s)) > j]
            batch([(fork, s, j, "H", rows) for s, j, rows in points if j != 1])
            batch([(fork, s, j, "P", rows) for s, j, rows in points])

        batch([(full, s, "B", envs[s, "B"], 13, 14) for s in SEEDS])
        forks([1, 12])
        batch([(full, s, arm, envs[s, arm], 1, 14) for s in SEEDS for arm in "XV"])
        left = 15
        for right in [26, 38, 50, 62, 74, 86, 98, 110, 122, 134, 146, 158, 171]:
            begin = elapsed()
            if calls+len(prior)+12*(right-left+1)+64 > LIMIT or SECONDS-begin < 150:
                break
            batch([(full, s, arm, envs[s, arm], left, right) for s in SEEDS for arm in "BXV"])
            forks([j for j in CUTS if left <= j <= right])
            left = right+1
            print("checked", right, calls, round(elapsed(), 2), flush=True)
            if SECONDS-elapsed() < (elapsed()-begin)*1.3+90:
                break
    end = dict(sha=sha, calls=calls+len(prior), seconds=time.monotonic()-before,
               files={p.name: digest(p.read_bytes()) for p in sorted(RUN.iterdir())})
    (RUN/"end.json").write_text(encode(end))
    timer.cancel()
    print("verified", calls, end["seconds"], flush=True)


if __name__ == "__main__":
    main()
