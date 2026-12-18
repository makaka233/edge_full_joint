"""REBUILD51 fixed protocol. Use the production Environment and fixed scheduler."""
import ctypes as ct
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from time import monotonic, time

import numpy as np

from training.environment import Environment, DoublePtr, checked, load_library, read_catalog, read_routes
from training.paired import fixed47, read
from training.trajectory import advance, advance_joint

ROOT = Path("runs/results/REBUILD51")
# Locked REBUILD29 template hashes, independent of ignored local run files.
HASHES = {
    "R0": "7747a80889a48c5441e53e7cc7627d03139b015ba0dec7d4fa4d53d4bcb96bae",
    "R1": "7e49a980648592f86b25513680f5454904e74d81cccd6ae73a967e0b58ecaa8d",
    "R2": "515d17018455ec25f063dfb714767f2c2432ac931263eab13e9127992608179b",
    "R3": "dcd0484560c11dab97e4fa452419503e9410bc5badc825aff70d94398c58a1e4",
    "R5": "38ae4aca49076986025b80a59f0da2d61a30756fc7a49a4cd0b6e5b0593ffde1",
}
DLL = ROOT/"engine.dll"
SEEDS = tuple(range(31000000, 31000128, 16))
FIXED = ("R0", "R1", "R2", "R3")
STRESS = "R5"
DYNAMIC = "dynamic"
HORIZON = 168
WALL = 9000
SCALE = 880200


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def record(path, data):
    with path.open("x", encoding="utf-8") as out:
        json.dump(data, out, allow_nan=False, indent=2)


def prepare():
    dll = load_library(DLL)
    assert dll.rebuild51_open_version() == 51 and not hasattr(dll, "rebuild47_capacity_version")
    dll.rebuild30_audit.argtypes = [ct.c_void_p, DoublePtr, ct.c_size_t]
    dll.rebuild27_audit.argtypes = [ct.c_void_p, ct.POINTER(ct.c_uint64), ct.c_size_t]
    cat = read_catalog(dll)
    assert sorted(cat.nodes[:, 0]) == [18]*12+[27]*20
    assert sorted(cat.links[:, 2]) == [2500]*64+[5000]*32+[10000]*8
    routes = read_routes(dll)
    assert np.all(routes.sum(axis=2) <= 6)
    # Recreate only the four deterministic REBUILD25 rotations and REBUILD29 R5.
    templates = {}
    a, b = (0, 1, 4, 6), (7, 2, 5, 3)
    for shift, key in enumerate(FIXED):
        x = np.zeros((22, 32), dtype=np.uint8)
        for r, j in np.ndindex(4, 4):
            stages = np.flatnonzero(cat.stages[:, 0] == (2*r+j+shift) % 8)
            x[stages[-2], 8*r+a[j]] = x[stages[-1], 8*r+b[j]] = 1
            if j == 3:
                x[stages[-1], 8*r+a[j]] = 1
            if len(stages) == 3:
                for pos in (a[j], b[j], b[(j+1) % 4]):
                    x[stages[0], 8*r+pos] = 1
        templates[key] = x
    x = templates[STRESS] = templates["R0"].copy()
    for node, old, new in ((28, 0, 6), (12, 12, 18)):
        x[old, node], x[new, node] = 0, 1
    assert {k: hashlib.sha256(x.tobytes()).hexdigest() for k, x in templates.items()} == HASHES
    layouts = {}
    for seed in SEEDS:
        with Environment(dll, seed, HORIZON, occupancy=True) as env:
            frame = env.resources()
            assert frame[32:64].sum() == 864 and frame[64:96].sum() == 13504
            layouts[seed] = {k: fixed47(x, cat, frame, extend=k in FIXED)
                             for k, x in templates.items()}
            assert len({x.tobytes() for x in layouts[seed].values()}) == 5
    return dll, layouts


def audits(env):
    r = env.report()
    a = env.audit()
    stream = (ct.c_uint64*68)()
    checked(env.dll.rebuild27_audit(env.handle, stream, 68))
    assert stream[:32] == stream[32:64]
    assert r.arrived == sum(stream[:32]) == a["marks"] == sum(a["counts"])
    assert r.arrived == r.completed+r.pending
    check = np.empty(5)
    checked(env.dll.rebuild30_audit(env.handle, check.ctypes.data_as(DoublePtr), 5))
    assert check[0] < 1e-4 and check[1] < 1e-8, check
    if r.time <= env.periods*7200:
        assert check[2] == r.pending
    diag = env.breakdown()
    np.testing.assert_allclose([sum(a["delay"]), sum(diag["parts"])], r.delay, rtol=1e-8)
    a["service_delay"] = a.pop("delay")
    return dict(**asdict(r), **a, **diag, resource=check.tolist(), sources=stream[64])


def action(layout):
    return {"decision": {"layout": layout}}


def smoke(dll, layouts, folder):
    seed = SEEDS[0]
    x, y = layouts[seed]["R0"], layouts[seed]["R1"]
    state = folder/"boundary.state"
    with Environment(dll, seed, 2, occupancy=True) as env:
        before = env.resources()
        first = action(x)
        advance_joint(env, first, SCALE, 2)
        assert env.report().pending > 0
        start = audits(env)
        env.save(state)
        obs = env.observe()[0]
        frame = env.resources()
        np.testing.assert_array_equal(frame[32:96], before[32:96])
        assert start["resource"][4] == 2
        last = action(y)
        advance_joint(env, last, SCALE, 2)
        final = audits(env)
        assert final["done"] and final["pending"] == 0 and final["time"] > 14400
        np.testing.assert_allclose((first["cost"]+last["cost"])*SCALE, final["delay"])
    with Environment(dll, seed, 2, occupancy=True) as env:
        env.restore(state)
        assert audits(env) == start
        np.testing.assert_array_equal(env.observe()[0], obs)
        np.testing.assert_array_equal(env.resources(), frame)
        advance(env, action(y), SCALE, 2)
        cutoff = audits(env)
        frozen = env.resources()
        try:
            env.step(x)
        except RuntimeError:
            pass
        else:
            raise AssertionError("layout change accepted in tail")
        assert audits(env) == cutoff
        while not env.report().done:
            advance(env, action(y), SCALE, 2)
        assert audits(env) == final
        np.testing.assert_array_equal(frozen, env.resources())
    # Deliberately incompatible metadata. No historical snapshot is edited.
    other = folder/"obsolete.state"
    other.with_suffix(".state.demand").write_bytes(
        state.with_suffix(".state.demand").read_bytes().replace(b"REBUILD51OPEN", b"REBUILD47CAP", 1))
    with Environment(dll, seed, 2, occupancy=True) as env:
        try:
            env.restore(other)
        except RuntimeError:
            pass
        else:
            raise AssertionError("old checkpoint accepted")
    return dict(scored=3, start=start, cutoff=cutoff, final=final, restored=True)


def path(seed, key):
    return ROOT/"paired-r1"/f"{seed}-{key}.jsonl"


def replay_plan(seed):
    histories = [[json.loads(line) for line in path(seed, k).read_text().splitlines()]
                 for k in FIXED]
    increments = []
    for rows in histories:
        assert rows[-1]["done"] and rows[-1]["tick"] >= HORIZON
        ends = rows[:HORIZON-1]+rows[-1:]
        increments.append(np.diff([0.]+[r["delay"]+r["age"] for r in ends]))
    return [FIXED[i] for i in np.argmin(increments, axis=0)]


def run_path(dll, matrices, seed, key, start):
    labels = replay_plan(seed) if key == DYNAMIC else [key]*HORIZON
    if key == DYNAMIC:
        record(path(seed, key).with_suffix(".plan.json"), labels)
    baseline = None
    if key != FIXED[0]:
        baseline = [json.loads(line) for line in path(seed, FIXED[0]).read_text().splitlines()]
    with Environment(dll, seed, HORIZON, occupancy=True) as env, path(seed, key).open("x") as log:
        tick = 0
        while not env.report().done:
            tick += 1
            label = labels[min(tick, HORIZON)-1]
            frame = env.resources()
            frame_sha = hashlib.sha256(frame.tobytes()).hexdigest()
            step = action(matrices[label])
            advance(env, step, SCALE, HORIZON)
            row = audits(env)
            assert row["resource"][4] == min(tick+1, HORIZON)
            if tick > HORIZON:
                assert step["tail"] and not step["arrivals"]
                np.testing.assert_array_equal(frame, env.resources())
            if baseline:
                peer = baseline[min(tick, HORIZON)-1]
                assert frame_sha == peer["frame_sha"]
                assert all(row[k] == peer[k] for k in ("arrived", "sources", "fingerprint", "counts"))
            row.update(tick=tick, layout=label, frame_sha=frame_sha, wall=step["simulation_s"])
            print(json.dumps(row, allow_nan=False), file=log, flush=True)
            if tick % 24 == 0 or row["done"]:
                print(f"{monotonic()-start:.1f}s {seed} {key} tick={tick} pending={row['pending']}",
                      flush=True)
        assert tick >= HORIZON and row["pending"] == 0 and row["completed"] == row["marks"]


def paired():
    start = monotonic()
    dll, layouts = prepare()
    folder = ROOT/"paired-r1"
    folder.mkdir()
    for seed, matrices in layouts.items():
        for key, matrix in matrices.items():
            matrix.tofile(folder/f"{seed}-{key}.bin")
    record(folder/"manifest.json", dict(commit=subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True).strip(), dll=digest(DLL), seeds=SEEDS,
        fixed=FIXED, pressure=STRESS, horizon=HORIZON, start=time(),
        hashes={p.name: digest(p) for p in sorted(folder.glob("*.bin"))}))
    def main_lane(seed):
        for label in (*FIXED, DYNAMIC):
            run_path(dll, layouts[seed], seed, label, start)

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(main_lane, SEEDS))
        print("All 40 main paths complete. Starting pressure controls.", flush=True)
        list(pool.map(lambda seed: run_path(dll, layouts[seed], seed, STRESS, start), SEEDS))


def launch():
    evidence = read(sorted(ROOT.glob("engineering*.json"))[-1])
    assert evidence["restored"] and digest(DLL) == evidence["dll"]
    budget = WALL-sum(read(p)["elapsed"] for p in ROOT.glob("engineering*.json"))
    assert budget > 0 and not (ROOT/"paired-r1").exists()
    start = monotonic()
    record(ROOT/"launch.json", dict(start=time(), seconds=budget))
    with (ROOT/"progress.log").open("x") as out:
        try:
            result = subprocess.run([sys.executable, "-B", "-u", __file__, "worker"],
                                    stdout=out, stderr=subprocess.STDOUT, timeout=budget)
            status = "finished" if result.returncode == 0 else "error"
        except subprocess.TimeoutExpired:
            status = "timeout"
    record(ROOT/"status.json", dict(status=status, elapsed=monotonic()-start))
    print(status, flush=True)
    if status == "error":
        raise SystemExit(1)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("checks require assertions")
    mode, = sys.argv[1:]
    if mode == "smoke":
        start = monotonic()
        folder = ROOT/f"engineering{len(list(ROOT.glob('engineering*.json')))+1:02d}"
        folder.mkdir()
        result = {"restored": False}
        try:
            subprocess.run([str(ROOT/"slots.exe")], check=True)
            result = smoke(*prepare(), folder)
        finally:
            record(folder.with_suffix(".json"), dict(**result, dll=digest(DLL), elapsed=monotonic()-start))
    elif mode == "run":
        launch()
    elif mode == "worker":
        paired()
    else:
        raise ValueError(mode)
