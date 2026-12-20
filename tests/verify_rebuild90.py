"""REBUILD90 physical controls, invoked through training.deployment. No policy."""
import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np

from training.environment import DoublePtr, Environment, checked, load_library, read_catalog

ROOT = Path("runs/results/REBUILD90")
DLL = Path("tests/fixtures/rebuild62/engine.dll")
ENGINE = "6e36c06b4cfe6f3526ca449078aacb1c033e13acba779da86e2db7129d10fe3f"
SEEDS = tuple(range(90000001, 90000005))
SCHEDULE = {"base": "BBB", "plus": "PPP", "stress": "SSS", "return": "SBB", "repeat": "B"}
LIMIT = 52


def digest(data):
    return hashlib.sha256(data).hexdigest()


def encode(obj):
    return json.dumps(obj, ensure_ascii=True, allow_nan=False, sort_keys=True, separators=(",", ":"))


def layouts(cat, frame):
    """Fixed quota slots, without demand, policy, feedback, or layout search."""
    cpu, ram, disk = frame[:32], frame[32:64], frame[64:96]
    def ranked(mask):
        return sorted(map(int, np.flatnonzero(mask)), key=lambda n: (-cpu[n], n))
    large = ranked(ram == 40)
    small_disk = ranked(disk <= 256)
    spare = ranked((ram == 24) & (disk == 640))
    extra, forced = spare[0], spare[-1]
    rest = ranked((ram <= 20) | np.isin(np.arange(32), spare[1:-1]))
    assert list(map(len, (large, small_disk, spare, rest))) == [7, 9, 4, 14]
    x = np.zeros((22, 32), np.uint8)
    index = [0, 3, 6, 9, 12, 15, 18, 20]
    order = [3, 6, 2, 5, 4, 1, 0, 7]  # zero-based service numbers
    for s, n, m in zip(order, large + small_disk[:1], reversed(small_disk[1:])):
        x[index[s], [n, m]] = 1
        if n in large:
            x[index[s]+1, n] = 1
        if 1 <= s <= 6:
            x[index[s]-1, [n, m]] = 1
    for n, s in zip(rest, [7, 0, 1, 4, 5, 2, 6, 3, 7, 3, 6, 2, 4, 5]):
        x[index[s]+1, n] = 1
    # Add the same staggered ingress positions in all three controls.
    for j, n in enumerate(rest):
        for a in (0, 2, 4):
            x[2+3*((j+a) % 6), n] = 1
    assert not x[:, [extra, forced]].any()
    p, s = x.copy(), x.copy()
    p[10, extra] = 1
    s[[10, 19]] = 0
    s[[10, 19], forced] = 1
    maps = {"B": x, "P": p, "S": s}
    for y in maps.values():
        assert y.any(axis=1).all()
        assert np.all(y.T @ cat.stages[:, 6:8] <= np.column_stack((ram, disk)))
    return maps, extra, forced


def audit(env):
    a = np.empty(277)
    checked(env.dll.rebuild25_audit(env.handle, a.ctypes.data_as(DoublePtr), a.size))
    return a


def snapshot(env):
    report, risk, stats = env.report(), env.risk(), audit(env)
    np.testing.assert_allclose(report.area, risk["area"], rtol=1e-8, atol=1e-6)
    assert report.pending == report.arrived-report.completed == risk["pending"]
    assert report.time == risk["time"]
    np.testing.assert_allclose(sum(stats[:4]), report.delay, rtol=1e-8, atol=1e-5)
    row = dict(report=asdict(report), risk=risk, audit=env.audit(), parts=stats[:4].tolist(),
               peak=int(stats[4]), busy=stats[5:141].tolist(), shared=stats[141:].tolist())
    assert sum(row["audit"]["counts"]) == row["audit"]["marks"] == report.arrived
    if not risk["reason"] and not report.done:
        obs, valid = env.observe()
        assert valid == min(24, int(report.time/900))
        frame = env.resources()
        row.update(frame=frame.tolist(), residual=obs[6848:7016].tolist(),
                   observation=digest(obs.tobytes()), arrivals=obs[:2048].tolist() if valid else [],
                   occupancy=obs[7016:9064].tolist() if valid else [])
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["rebuild90"])
    parser.add_argument("--run", required=True)
    args = parser.parse_args()
    if not __debug__ or not re.fullmatch(r"[a-z0-9_-]+", args.run):
        raise ValueError("assertions and simple run name required")
    run = ROOT / args.run
    git = shutil.which("git") or r"C:\tool\Git\Git\cmd\git.exe"
    sha = subprocess.check_output([git, "rev-parse", "HEAD"], text=True).strip()
    subprocess.run([git, "diff", "--quiet", "HEAD", "--", "training", "simulation/native",
                    str(DLL), "tests/verify_rebuild90.py"], check=True)
    assert digest(DLL.read_bytes()) == ENGINE
    dll = load_library(DLL)
    cat = read_catalog(dll)
    assert dll.rebuild60_version() == 600
    assert sorted(cat.links[:, 2]) == [2000]*64 + [4000]*32 + [8000]*8
    run.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    lock = threading.Lock()
    calls = 0
    meta = dict(sha=sha, engine=ENGINE, seeds=SEEDS, run=args.run, schedule=SCHEDULE,
                horizon=168, python=platform.python_version(), numpy=np.__version__,
                started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    (run/"manifest.json").write_text(encode(meta), encoding="utf8")
    def expiry():
        print("Administrative wall limit", flush=True)
        os._exit(124)
    timer = threading.Timer(1190, expiry)
    timer.daemon = True
    timer.start()

    def lane(seed, arm):
        nonlocal calls
        path = run / f"{seed}-{arm}.jsonl"
        rows = []
        with Environment(dll, seed, 168, occupancy=True) as env, path.open("x", encoding="utf8") as out:
            maps, extra, forced = layouts(cat, env.resources())
            header = dict(sha=sha, seed=seed, arm=arm, extra=extra, forced=forced,
                          maps={k: y.tolist() for k, y in maps.items()})
            out.write(encode(header)+"\n")
            row = snapshot(env)
            rows.append(row)
            out.write(encode(row)+"\n")
            for action in SCHEDULE[arm]:
                with lock:
                    if calls >= LIMIT or sum(f.stat().st_size for f in run.iterdir()) > 490_000_000:
                        raise RuntimeError("run budget reached")
                    calls += 1
                previous = row
                done = env.step(maps[action])
                row = snapshot(env)
                row["map"] = action
                rows.append(row)
                out.write(encode(row)+"\n")
                out.flush()
                assert not done
                if row["risk"]["reason"]:
                    break
                assert row["report"]["time"] == previous["report"]["time"]+7200
                observed = env.observe()[0][6144:6848].reshape(22, 32)
                np.testing.assert_array_equal(observed, maps[action])
                np.testing.assert_allclose(900*sum(row["occupancy"]),
                                           row["risk"]["area"]-previous["risk"]["area"],
                                           rtol=1e-7, atol=1e-5)
                assert round(900*sum(row["arrivals"])) == row["report"]["arrived"]-previous["report"]["arrived"]
        print(seed, arm, len(rows)-1, row["risk"], flush=True)
        return rows

    def group(seed):
        cases = {key: lane(seed, key) for key in ("base", "repeat", "plus", "stress", "return")}
        assert cases["repeat"] == cases["base"][:2]
        assert cases["stress"][:2] == cases["return"][:2]
        for arm, rows in cases.items():
            assert rows[0] == cases["base"][0]
            for a, b in zip(cases["base"][1:], rows[1:]):
                if a["report"]["time"] != b["report"]["time"]:
                    continue
                for key in ("counts", "marks", "fingerprint"):
                    assert a["audit"][key] == b["audit"][key]
                assert a.get("frame") == b.get("frame")
        return seed

    # Validate the first group before opening any other seed.
    group(SEEDS[0])
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(group, SEEDS[1:]))
    timer.cancel()
    end = dict(sha=sha, calls=calls, seconds=time.monotonic()-start,
               files={f.name: digest(f.read_bytes()) for f in sorted(run.iterdir())})
    (run/"end.json").write_text(encode(end), encoding="utf8")
    print("validated", calls, end["seconds"], flush=True)


if __name__ == "__main__":
    main()
