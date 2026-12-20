"""Fixed-quota permutations. Run via training.deployment rebuild96 only."""
import argparse
import itertools
import json
import os
from pathlib import Path
import platform
import runpy
import shutil
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from training.environment import Environment, load_library, read_catalog

TOOLS = runpy.run_path("tests/verify_rebuild90.py")
DLL, ENGINE, SEEDS = (TOOLS[k] for k in ("DLL", "ENGINE", "SEEDS"))
digest, encode, snapshot = (TOOLS[k] for k in ("digest", "encode", "snapshot"))
REF = Path("runs/results/REBUILD94/r1")
RUN = Path("runs/results/REBUILD96/r1")
CLASSES = [(40, 640), (40, 384), (20, 448), (16, 384), (24, 640)]
REFERENCE = "a013fef12574d940941c1995d4b329a0481a1431ee845acf579eef3abe967c19"


def swap(p, pair):
    """Exchange two ORIGINAL columns regardless of their current destinations."""
    a, b = pair
    return [b if j == a else a if j == b else j for j in p]


def design(seed, cfg, cost):
    base = np.array(cfg["base"], np.uint8)
    quota = np.array(cfg["start"]["frame"][32:96]).reshape(2, 32).T
    groups = {}
    for h, q in enumerate(quota.tolist()):
        groups.setdefault(tuple(q), []).append(h)
    pairs = [next((a, b) for a, b in itertools.combinations(groups[c], 2)
                  if not np.array_equal(base[:, a], base[:, b])) for c in CLASSES]
    perms, axes, maps = {}, [], {}
    for mask in range(32):
        p = list(range(32))
        for j, pair in enumerate(pairs):
            if mask & (1 << j):
                p = swap(p, pair)
        perms[f"L{mask:02}"] = p
    rng = np.random.Generator(np.random.PCG64([96, seed]))
    for j in range(32):
        p = list(range(32))
        for _, hosts in sorted(groups.items()):
            for h, src in zip(hosts, rng.permutation(hosts).tolist()):
                p[h] = src
        axis = int(rng.integers(5))
        axes.append(axis)
        perms[f"R{j:02}"] = p
        perms[f"N{j:02}"] = swap(p, pairs[axis])
    for key, p in perms.items():
        assert sorted(p) == list(range(32)) and np.array_equal(quota[p], quota)
        m = np.ascontiguousarray(base[:, p])
        assert np.array_equal(m.sum(1), base.sum(1)) and m.any(1).all()
        assert np.all(m.T @ cost <= quota)
        maps[key] = m
    assert len({maps[f"L{i:02}"].tobytes() for i in range(32)}) == 32
    return dict(cfg, pairs=pairs, perms=perms, axes=axes), maps


def prepare():
    assert digest(DLL.read_bytes()) == ENGINE
    assert digest((REF/"end.json").read_bytes()) == REFERENCE
    hashes = json.loads((REF/"end.json").read_bytes())["files"]

    def read(name):
        content = (REF/name).read_bytes()
        assert digest(content) == hashes[name]
        return json.loads(content)

    old = read("manifest.json")
    dll = load_library(DLL)
    costs = read_catalog(dll).stages[:, 6:8]
    assert old["engine"] == ENGINE and costs.tolist() == old["quota_cost"]
    designs, maps, controls = {}, {}, {}
    for seed in SEEDS:
        cfg = old["design"][str(seed)]
        designs[seed], maps[seed] = design(seed, cfg, costs)
        controls[seed] = read(f"{seed}-07.json")["end"]
    return dll, dict(engine=ENGINE, horizon=168, reference=REFERENCE, seeds=SEEDS,
                     design=designs, quota_cost=costs.tolist()), maps, controls


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["rebuild96"])
    parser.parse_args()
    if not __debug__:
        raise ValueError("enable assertions")
    started = time.monotonic()
    git = shutil.which("git") or r"C:\tool\Git\Git\cmd\git.exe"
    sha = subprocess.check_output([git, "rev-parse", "HEAD"], text=True).strip()
    subprocess.run([git, "diff", "--quiet", "HEAD", "--", "simulation/native", "training",
                    "tests/verify_rebuild90.py", __file__, str(DLL), "research/REBUILD96/PROTOCOL.md"],
                   check=True)
    dll, meta, maps, controls = prepare()
    meta.update(sha=sha, python=platform.python_version(), numpy=np.__version__,
                started=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    RUN.mkdir(parents=True, exist_ok=False)
    (RUN/"manifest.json").write_text(encode(meta))
    calls = 0
    stop, lock = threading.Event(), threading.Lock()
    timer = threading.Timer(1150, lambda: os._exit(124))
    timer.daemon = True
    timer.start()

    def measure(seed, key):
        nonlocal calls
        path = RUN/f"{seed}-{key}.json"
        m, ref = maps[seed][key], controls[seed]
        with Environment(dll, seed, 168, occupancy=True) as env:
            assert snapshot(env) == meta["design"][seed]["start"]
            with lock:
                if stop.is_set():
                    return
                assert time.monotonic()-started < 1100 and calls < 384
                assert sum(p.stat().st_size for p in RUN.iterdir()) < 470_000_000
                calls += 1
                record = dict(seed=seed, key=key, sha=sha, call=calls, layout=digest(m.tobytes()))
                with path.open("x") as fp:
                    fp.write(encode(record))
            done = env.step(m)
            t = snapshot(env)
            path.write_text(encode(dict(record, end=t)))
            if key == "L00":
                assert t == ref
            if not t["risk"]["reason"]:
                assert not done and t["report"]["time"] == 7200
                assert t["arrivals"] == ref["arrivals"] and t["frame"] == ref["frame"]
                for k in ("fingerprint", "counts", "marks"):
                    assert t["audit"][k] == ref["audit"][k]
                np.testing.assert_array_equal(env.observe()[0][6144:6848].reshape(22, 32), m)
                np.testing.assert_allclose(900*sum(t["occupancy"]), t["risk"]["area"], rtol=1e-7)
                assert round(900*sum(t["arrivals"])) == t["report"]["arrived"]
            print(seed, key, t["risk"]["reason"], round(time.monotonic()-started, 2), flush=True)

    def group(seed, keys):
        try:
            for key in keys:
                if stop.is_set():
                    return
                measure(seed, key)
        except Exception:
            stop.set()
            raise

    def batch(pool, keys):
        list(pool.map(lambda seed: group(seed, keys), SEEDS))

    with ThreadPoolExecutor(max_workers=4) as pool:
        batch(pool, ["L00"])
        batch(pool, ["L01", "R00", "N00"])
        for j in range(1, 32):
            batch(pool, ([f"L{j+1:02}"] if j < 31 else []) + [f"R{j:02}", f"N{j:02}"])
    assert calls == 384
    end = dict(sha=sha, calls=calls, seconds=time.monotonic()-started,
               files={p.name: digest(p.read_bytes()) for p in sorted(RUN.iterdir())})
    (RUN/"end.json").write_text(encode(end))
    timer.cancel()
    print("verified", calls, end["seconds"], flush=True)


if __name__ == "__main__":
    main()
