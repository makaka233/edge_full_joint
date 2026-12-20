"""Paired first-period controls only. Invoke through training.deployment."""
import argparse
import ctypes as ct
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

from training.environment import Environment, DoublePtr, checked, load_library, read_catalog, read_routes

TOOLS = runpy.run_path("tests/verify_rebuild90.py")
SEEDS, digest, encode, snapshot = (TOOLS[k] for k in ("SEEDS", "digest", "encode", "snapshot"))
ROOT = Path("runs/results/REBUILD95")
RUN = ROOT/"r1"
DLL = ROOT/"engine.dll"
REF = Path("runs/results/REBUILD94/r1")
VERIFY = [1, 4, 7, 10, 13, 16, 19, 21]


def build(cfg, routes, costs):
    base = np.array(cfg["base"], np.uint8)
    nodes = dict(zip("ABCDE", cfg["nodes"]))
    quota = np.array(cfg["start"]["frame"][32:96]).reshape(2, 32).T
    assert base[10, nodes["A"]] and not base[:, cfg["nodes"][3:]].any()

    def links(i, side, full=False):
        src = np.flatnonzero(base[i-1])
        dst = [nodes[side]] + (np.flatnonzero(base[i]).tolist() if full else [])
        return set(map(int, np.nonzero(routes[src][:, dst])[2]))

    def common(pair, full=False):
        return sorted(links(pair[0], "D", full) & links(pair[1], "E", full))

    q = {p: len(common(p)) for p in itertools.permutations(VERIFY, 2)}
    rank = sorted(q, key=lambda p: (-q[p], p))
    first = next(p for p in rank if q[p] and not q[p[::-1]])
    second = next(p for p in rank if q[p] and p != first)
    control = min((p for p in rank if not q[p] and p != first[::-1]),
                  key=lambda p: (len(common(p, True)), p))
    pairs = [("chain", "9D", "10E"), ("chain", "9E", "10D"),
             ("chain", "9D", "10A"), ("chain", "9E", "10A")]
    for i, j in [(10, 19), (1, 21)]:
        for side in "DE":
            pairs.append(("cpu", f"{i}{side}", f"{j}{side}"))
    for label, (i, j) in zip(["link", "link", "apart", "apart"],
                             [first, second, first[::-1], control]):
        pairs.append((label, f"{i}D", f"{j}E"))

    maps = {"base": base}
    plan = []
    for label, a, b in pairs:
        row = dict(group=label, a=a, b=b)
        if label != "chain":
            i, j = int(a[:-1]), int(b[:-1])
            for full, key in [(False, "common"), (True, "full")]:
                row[key] = sorted(links(i, a[-1], full) & links(j, b[-1], full))
        plan.append(row)
        for key in [a, b, a+"-"+b]:
            m = base.copy()
            for name in key.split("-"):
                i, h = int(name[:-1]), nodes[name[-1]]
                assert m[i, h] == int(name == "10A")
                m[i, h] ^= 1
            assert m.any(axis=1).all() and np.all(m.T @ costs <= quota)
            maps[key] = m
    assert len({m.tobytes() for m in maps.values()}) == len(maps) <= 32
    return dict(cfg, pairs=plan, keys=sorted(maps)), maps


def prepare():
    ref = digest((REF/"end.json").read_bytes())
    assert ref == "a013fef12574d940941c1995d4b329a0481a1431ee845acf579eef3abe967c19"
    hashes = json.loads((REF/"end.json").read_text())["files"]

    def old(file):
        data = (REF/file).read_bytes()
        assert digest(data) == hashes[file]
        return json.loads(data)

    meta = old("manifest.json")
    assert meta["engine"] == TOOLS["ENGINE"]
    dll = load_library(DLL)
    dll.rebuild95_watch.argtypes = [ct.c_void_p, ct.c_int, ct.c_int]
    dll.rebuild95_read.argtypes = [ct.c_void_p, DoublePtr, ct.c_size_t]
    routes = read_routes(dll)
    costs = read_catalog(dll).stages[:, 6:8]
    assert costs.tolist() == meta["quota_cost"] and dll.rebuild60_version() == 600
    design, maps, controls = {}, {}, {}
    for seed in SEEDS:
        cfg = meta["design"][str(seed)]
        design[seed], maps[seed] = build(cfg, routes, costs)
        for key, code in [("base", "07"), ("10D", "15"), ("10E", "23"), ("10A", "06")]:
            prev = old(f"{seed}-{code}.json")
            assert np.flatnonzero(maps[seed][key][10]).tolist() == prev["hosts"]
            controls[seed, key] = prev["end"]
    return dll, dict(design=design, reference=ref, engine=digest(DLL.read_bytes()),
                     quota_cost=costs.tolist(), seeds=SEEDS, horizon=168), maps, controls


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["rebuild95"])
    parser.parse_args()
    if not __debug__:
        raise ValueError("enable assertions")
    before = time.monotonic()
    git = shutil.which("git") or r"C:\tool\Git\Git\cmd\git.exe"
    sha = subprocess.check_output([git, "rev-parse", "HEAD"], text=True).strip()
    subprocess.run([git, "diff", "--quiet", "HEAD", "--", "simulation/native", "training",
                    "tests/verify_rebuild90.py", __file__, "research/REBUILD95/PROTOCOL.md"], check=True)
    dll, meta, maps, controls = prepare()
    meta.update(sha=sha, python=platform.python_version(), numpy=np.__version__,
                started=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    RUN.mkdir(parents=True, exist_ok=False)
    (RUN/"manifest.json").write_text(encode(meta))
    calls = 0
    lock, stop = threading.Lock(), threading.Event()
    timer = threading.Timer(1150, lambda: os._exit(124))
    timer.daemon = True
    timer.start()

    def measure(seed, key):
        nonlocal calls
        cfg = meta["design"][seed]
        m = maps[seed][key]
        path = RUN/f"{seed}-{key}.json"
        ref = controls[seed, "base"]
        with Environment(dll, seed, 168, occupancy=True) as env:
            assert snapshot(env) == cfg["start"]
            watch = []
            if "-" in key:
                watch = [32*int(s[:-1])+cfg["nodes"]["ABCDE".index(s[-1])] for s in key.split("-")]
                checked(dll.rebuild95_watch(env.handle, *watch))
            with lock:
                if stop.is_set():
                    return
                assert calls < 128 and sum(p.stat().st_size for p in RUN.iterdir()) < 600_000_000
                assert time.monotonic()-before < 1100
                calls += 1
                record = dict(sha=sha, call=calls, seed=seed, key=key, watch=watch, layout=digest(m.tobytes()))
                with path.open("x") as stream:
                    stream.write(encode(record))
            done = env.step(m)
            t = snapshot(env)
            out = np.empty(976)
            checked(dll.rebuild95_read(env.handle, out.ctypes.data_as(DoublePtr), out.size))
            counts, overlap, residence = out[:704].reshape(22, 32), out[704:840], out[840:]
            path.write_text(encode(dict(record, end=t, dispatch=counts.tolist(),
                                        overlap=overlap.tolist(), residence=residence.tolist())))
            if (seed, key) in controls:
                assert t == controls[seed, key]
            assert np.isfinite(out).all() and out.min() >= 0 and not counts[m == 0].any()
            if not t["risk"]["reason"]:
                assert not done and t["report"]["time"] == 7200
                assert t["arrivals"] == ref["arrivals"] and t["frame"] == ref["frame"]
                for k in ("fingerprint", "counts", "marks"):
                    assert t["audit"][k] == ref["audit"][k]
                np.testing.assert_array_equal(env.observe()[0][6144:6848].reshape(22, 32), m)
                area = t["risk"]["area"]
                np.testing.assert_allclose(900*sum(t["occupancy"]), area, rtol=1e-7)
                assert round(900*sum(t["arrivals"])) == t["report"]["arrived"]
                assert (overlap <= np.array(t["shared"])+1e-6).all()
                assert (residence+1e-5 >= np.add(t["busy"], t["shared"])).all()
                wireless = area-residence.sum()
                assert t["parts"][0]-1e-4 <= wireless <= t["parts"][0]+t["report"]["age"]+1e-4
            print(seed, key, t["risk"]["reason"], round(time.monotonic()-before, 2), flush=True)

    def group(seed, keys):
        try:
            for key in keys:
                if stop.is_set():
                    return
                measure(seed, key)
        except Exception:
            stop.set()
            raise

    first = ["base", "10D"]
    group(SEEDS[0], first)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda seed: group(seed, first), SEEDS[1:]))
        list(pool.map(lambda seed: group(seed, ["10A", "10E"]), SEEDS))
        list(pool.map(lambda seed: group(seed, [k for k in maps[seed] if (seed, k) not in controls]), SEEDS))
    assert calls == sum(map(len, maps.values()))
    end = dict(sha=sha, calls=calls, seconds=time.monotonic()-before,
               files={p.name: digest(p.read_bytes()) for p in sorted(RUN.iterdir())})
    (RUN/"end.json").write_text(encode(end))
    timer.cancel()
    print("verified", calls, end["seconds"], flush=True)


if __name__ == "__main__":
    main()
