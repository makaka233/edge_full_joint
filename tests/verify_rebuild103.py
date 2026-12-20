"""One-shot replication of REBUILD94 role contrasts via the project main entry."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import os
import platform
import runpy
import shutil
import subprocess
import sys
import threading
import time

import numpy as np
from training.environment import Environment, load_library, read_catalog

OLD = runpy.run_path("tests/verify_rebuild94.py")
ROOT = Path("runs/results/REBUILD103/r1")
REF = Path("runs/results/REBUILD94/r1")
SEEDS = tuple(range(103790001, 103790009))
CODES = (7, 11, 15, 23, 19, 13, 21, 14, 22)
snapshot, digest, encode = (OLD[k] for k in ("snapshot", "digest", "encode"))


def validate(t, ref):
    r, risk = t["report"], t["risk"]
    if risk["reason"]:
        assert 0 < r["time"] <= 7200
        return
    assert not r["done"] and r["time"] == 7200
    assert round(900*sum(t["arrivals"])) == r["arrived"]
    np.testing.assert_allclose(900*sum(t["occupancy"]), risk["area"], rtol=1e-7, atol=.001)
    if ref:
        assert t["arrivals"] == ref["arrivals"] and t["frame"] == ref["frame"]
        assert all(t["audit"][k] == ref["audit"][k] for k in ("counts", "marks", "fingerprint"))


def main():
    if not __debug__ or sys.argv[1:] != ["rebuild103"]:
        raise ValueError("use python -B -m training.deployment rebuild103")
    start = time.monotonic()
    timer = threading.Timer(1150, lambda: os._exit(124))
    timer.daemon = True
    timer.start()
    git = shutil.which("git") or r"C:\tool\Git\Git\cmd\git.exe"
    sha = subprocess.check_output([git, "rev-parse", "HEAD"], text=True).strip()
    subprocess.run([git, "diff", "--quiet", "HEAD", "--", "simulation/native", "training",
                    "tests/verify_rebuild90.py", "tests/verify_rebuild94.py", __file__,
                    str(OLD["DLL"]), "research/REBUILD103/PROTOCOL.md"], check=True)
    assert digest(OLD["DLL"].read_bytes()) == OLD["ENGINE"]
    dll = load_library(OLD["DLL"])
    assert dll.rebuild60_version() == 600
    cat = read_catalog(dll)
    previous = (REF/"end.json").read_bytes()
    assert digest(previous) == "a013fef12574d940941c1995d4b329a0481a1431ee845acf579eef3abe967c19"
    ROOT.mkdir(parents=True, exist_ok=False)
    lock, stop = threading.Lock(), threading.Event()
    count = 0

    def save(path, data):
        raw = encode(data).encode("ascii")
        assert len(raw) < 8_000_000
        with lock:
            assert sum(p.stat().st_size for p in ROOT.iterdir())+len(raw) < 480_000_000
            path.write_bytes(raw)

    def design(seed):
        with Environment(dll, seed, 168, occupancy=True) as env:
            initial = snapshot(env)
        nodes, variants = OLD["build"](cat, np.array(initial["frame"]))
        return dict(nodes=nodes, start=initial, base=variants[7].tolist()), variants

    def measure(seed, code, cfg, variants, suffix=""):
        nonlocal count
        m = variants[code]
        path = ROOT/f"{seed}-{code:02}{suffix}.json"
        with Environment(dll, seed, 168, occupancy=True) as env:
            assert snapshot(env) == cfg["start"]
            with lock:
                if stop.is_set():
                    raise RuntimeError("stopped after another check failed")
                assert count < 76 and not path.exists()
                count += 1
                record = dict(call=count, sha=sha, seed=seed, code=code,
                              layout=digest(m.tobytes()), hosts=np.flatnonzero(m[10]).tolist())
            save(path, record)
            done = env.step(m)
            t = snapshot(env)
            save(path, dict(record, end=t))
            assert not done
            if not t["risk"]["reason"]:
                np.testing.assert_array_equal(env.observe()[0][6144:6848].reshape(22, 32), m)
            validate(t, None)
            print(record["call"], seed, code, suffix, t["risk"]["reason"],
                  round(time.monotonic()-start, 1), flush=True)
            return t

    old = 90000001
    cfg, variants = design(old)
    for code in (7, 15):
        file = REF/f"{old}-{code:02}.json"
        assert digest(file.read_bytes()) == json.loads(previous)["files"][file.name]
        assert measure(old, code, cfg, variants) == json.loads(file.read_bytes())["end"]

    designs, matrices = {}, {}
    for seed in SEEDS:
        designs[seed], matrices[seed] = design(seed)
    save(ROOT/"manifest.json", dict(sha=sha, engine=OLD["ENGINE"], reference=digest(previous),
         protocol=digest(Path("research/REBUILD103/PROTOCOL.md").read_bytes()),
         seeds=SEEDS, codes=CODES, design=designs, horizon=168, quota_cost=cat.stages[:, 6:8].tolist(),
         numpy=np.__version__, python=platform.python_version(), utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())))
    first = SEEDS[0]
    anchor = None
    for code in (7, 11):
        t = measure(first, code, designs[first], matrices[first])
        assert t == measure(first, code, designs[first], matrices[first], "-repeat")
        validate(t, anchor)
        if not t["risk"]["reason"] and anchor is None:
            anchor = t

    def group(seed):
        try:
            ref = anchor if seed == first else None
            for code in (CODES[2:] if seed == first else CODES):
                if stop.is_set():
                    return
                end = measure(seed, code, designs[seed], matrices[seed])
                validate(end, ref)
                if not end["risk"]["reason"] and ref is None:
                    ref = end
        except Exception:
            stop.set()
            raise

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(group, SEEDS))
    assert count == 76
    files = {p.name: digest(p.read_bytes()) for p in sorted(ROOT.iterdir())}
    assert len(files) == 77
    save(ROOT/"end.json", dict(sha=sha, seconds=time.monotonic()-start, calls=count, files=files))
    timer.cancel()


if __name__ == "__main__":
    main()
