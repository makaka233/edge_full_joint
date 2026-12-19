"""REBUILD60 gate. Reuse the 51 layouts and previously recorded 58 paths only."""
from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
import hashlib
import json
from pathlib import Path
import subprocess
import time

import numpy as np

from training.environment import Environment, DoublePtr, checked, load_library
from verify_rebuild51 import prepare, audits, SEEDS, FIXED, HORIZON, digest, record

ROOT = Path("runs/results/REBUILD60")
OLD = ROOT.parent / "REBUILD58"
SOURCES = OLD / "first/train"
ENG_LIMIT = 64
SECONDS = 7200


def version():
    return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def library(path, expected):
    dll = load_library(path)
    if expected:
        assert dll.rebuild60_version() == expected
    else:
        assert hasattr(dll, "rebuild58_risk") and not hasattr(dll, "rebuild60_version")
    dll.rebuild30_audit.argtypes = [ct.c_void_p, DoublePtr, ct.c_size_t]
    dll.rebuild27_audit.argtypes = [ct.c_void_p, ct.POINTER(ct.c_uint64), ct.c_size_t]
    dll.rebuild25_compare.argtypes = [ct.c_void_p, ct.c_uint]
    return dll


def buffers():
    _, layouts = prepare()
    return {seed: {k: np.ascontiguousarray(m[k], np.uint8) for k in FIXED}
            for seed, m in layouts.items()}


def fingerprint(array):
    return hashlib.sha256(array.tobytes()).hexdigest()


def capture(env):
    row = audits(env)
    risk = env.risk()
    report = env.report()
    assert risk["time"] == report.time and risk["pending"] == report.pending
    np.testing.assert_allclose(risk["area"], report.area, rtol=1.e-7, atol=1.e-6)
    if report.done:
        assert not report.pending and not report.age
    row.update(risk=risk, area=report.area, pending=report.pending,
               exogenous=fingerprint(env.resources()))
    return row


def step(env, x, deadline):
    if time.time() >= deadline:
        raise TimeoutError("no more calls")
    was = env.report()
    start = time.perf_counter()
    env.step(x)
    wall = time.perf_counter()-start
    row = capture(env)
    assert row["time"] > was.time
    if not row["risk"]["reason"] and was.time < env.periods*7200:
        assert row["time"] == was.time+7200
        if not row["done"]:
            obs, _ = env.observe()
            np.testing.assert_allclose(obs[7016:9064].sum()*900, row["area"]-was.area,
                                       rtol=1e-8, atol=1e-6)
    row.update(wall=wall, delta=row["area"]-was.area)
    return row


def samples(lane, count):
    sequence = []
    for tick in range(1, count+1):
        item = read(SOURCES / f"slot-{tick:04}-{lane}.json")
        assert item["seed"] == 58000000+16*lane and item["period"] == tick
        assert item["actions"][-1] == 704
        x = np.zeros((22, 32), np.uint8)
        x.flat[item["actions"][:-1]] = 1
        assert x.sum() == item["replicas"]
        sequence.append(x)
    return 58000000+16*lane, sequence


def engineering():
    if not __debug__:
        raise RuntimeError("assertions required")
    folder = ROOT/"engineering"
    folder.mkdir()
    syn = (ROOT/"synthetic.txt").read_text().splitlines()
    assert syn[-1].split()[:2] == ["0", "0"]
    elapsed = sum(float(line.split()[-1]) for line in syn)
    earlier = sorted(ROOT.glob("engineering-*/start.json"))
    reserved = 0
    for item in earlier:
        elapsed += read(item.with_name("end.json"))["seconds"]
        reserved += len(list(item.parent.glob("*.charge")))
    assert reserved+35 <= ENG_LIMIT
    seed = SEEDS[0]
    layouts = buffers()[seed]
    cases = [(seed, [layouts["R0"], layouts["R1"]]), samples(0, 4),
             samples(4, 5), samples(6, 6)]
    fast = library(ROOT/"engine.dll", 600)
    ref = library(ROOT/"reference.dll", 601)
    old = library(OLD/"engine.dll", 0)
    hashes = {name: digest(ROOT/name) for name in ("engine.dll", "reference.dll")}
    state = folder/"gps.state"
    start = time.time()
    deadline = start+SECONDS-elapsed
    record(folder/"start.json", dict(start=start, prior=elapsed, commit=version(),
           binary=hashes, actions={s: list(map(fingerprint, seq)) for s, seq in cases}))

    def run(case):
        s, xs = case
        window = len(xs) if s == seed else HORIZON
        with Environment(fast, s, window, occupancy=True) as a, \
                Environment(ref, s, window, occupancy=True) as b, \
                (folder/f"{s}.jsonl").open("x") as out:
            boundary = None
            i = 0
            while True:
                rows = {}
                for key, env in ([("gps", a), ("linear", b)] if i%2 == 0
                                 else [("linear", b), ("gps", a)]):
                    if i < window:
                        (folder/f"{s}-{key}-{i}.charge").touch(exist_ok=False)
                    rows[key] = step(env, xs[min(i,len(xs)-1)], deadline)
                i += 1
                times = {k: row.pop("wall") for k,row in rows.items()}
                assert rows["gps"] == rows["linear"], (s, i, rows)
                row = rows["gps"]
                if not row["done"] and not row["risk"]["reason"]:
                    np.testing.assert_array_equal(a.observe()[0], b.observe()[0])
                print(json.dumps(dict(tick=i, seconds=times, **row),allow_nan=False),
                      file=out,flush=True)
                print(s,i,row["pending"],row["risk"]["reason"],times,flush=True)
                if s == seed and i == 1:
                    a.save(state)
                    boundary = capture(a)
                if row["risk"]["reason"] or row["done"] or (s!=seed and i>=len(xs)):
                    break
            if s == seed:
                assert row["done"] and not row["risk"]["reason"] and i>2
                for incompatible in (old,ref):
                    with Environment(incompatible,s,window,occupancy=True) as other:
                        try:
                            other.restore(state)
                        except RuntimeError:
                            pass
                        else:
                            raise AssertionError("wrong snapshot accepted")
                with Environment(fast,s,window,occupancy=True) as resumed:
                    resumed.restore(state)
                    assert capture(resumed)==boundary
                    (folder/"restore.charge").touch(exist_ok=False)
                    for _ in range(1,i):
                        step(resumed,xs[1],deadline)
                    assert capture(resumed)==capture(a)
            return i

    passed = False
    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            calls = list(pool.map(run,cases))
        passed = True
    finally:
        seconds = time.time()-start
        used = reserved+len(list(folder.glob("*.charge")))
        record(folder/"end.json",dict(seconds=seconds, total_seconds=seconds+elapsed,
               passed=passed, periods=used, binary=hashes))
    print("gate OK",calls,used,"scored calls",seconds,"seconds",flush=True)


if __name__ == "__main__":
    engineering()
