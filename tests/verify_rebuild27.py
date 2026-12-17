"""Matched, week-long demand comparison. No new layouts or policy draws."""
import ctypes as ct
import subprocess
from concurrent.futures import ThreadPoolExecutor
from time import monotonic

import numpy as np
import torch

import verify_rebuild25 as previous
from analyze_rebuild25 import read
from training.environment import DoublePtr, checked, load_library, read_catalog

BASE = previous.RESULTS / "REBUILD27"
ROOT = BASE / "paired-r1"
MODES = ("A", "B")
SEEDS, FIXED = previous.SEEDS, previous.FIXED
WEEK, FORK = previous.WEEK, previous.FORK


def snapshot(env, tick, tail):
    item = previous.observe(env, tick, tail)
    counters = np.empty(68, dtype=np.uint64)
    checked(env.dll.rebuild27_audit(env.handle, counters.ctypes.data_as(ct.POINTER(ct.c_uint64)), 68))
    offers, accepted = counters[:64].reshape(2, 4, 8)
    assert np.all(offers >= accepted)
    assert int(offers.sum()) == item["audit"]["marks"]
    np.testing.assert_array_equal(accepted.sum(axis=0), item["audit"]["counts"])
    item.update(offered=offers.tolist(), accepted=accepted.tolist(), sources=int(counters[64]),
                long_events=int(counters[65]), short_events=int(counters[66]), mode=int(counters[67]))
    return item


def prepare():
    prior = read(previous.ROOT/"manifest.json")
    assert read(previous.ROOT/"status.json")["complete"]
    assert prior["seeds"] == list(SEEDS)
    normal = load_library(BASE/"engine.dll")
    assert not hasattr(normal, "rebuild27_audit") and not hasattr(normal, "rebuild25_compare")
    cat = read_catalog(normal)
    check = previous.Feasibility(cat.nodes[:, 1:], cat.stages[:, 6:])
    matrices, libraries = {}, {}
    for k in FIXED:
        file = previous.ROOT/f"{k}.bin"
        assert prior["hashes"][k] == previous.digest(file)
        layout = np.fromfile(file, dtype=np.uint8).reshape(22, 32)
        check.validate(layout)
        matrices[k] = layout
    for i, mode in enumerate(MODES, 1):
        dll = load_library(BASE/f"audit{i}.dll")
        dll.rebuild25_compare.argtypes = [ct.c_void_p, ct.c_uint]
        dll.rebuild25_audit.argtypes = [ct.c_void_p, DoublePtr, ct.c_size_t]
        dll.rebuild27_audit.argtypes = [ct.c_void_p, ct.POINTER(ct.c_uint64), ct.c_size_t]
        other = previous.validate_catalog(dll)
        for key in ("nodes", "links", "stages"):
            np.testing.assert_array_equal(getattr(cat, key), getattr(other, key))
        with previous.Environment(dll, SEEDS[0], WEEK, occupancy=True) as env:
            buf = (ct.c_uint64*68)()
            checked(dll.rebuild27_audit(env.handle, buf, 68))
            assert buf[67] == i
            old = previous.ROOT/f"{SEEDS[0]}-{FIXED[0]}.state"
            assert old.is_file() and old.with_suffix(".state.demand").is_file()
            try:
                env.restore(old)
            except RuntimeError as exc:
                assert "simulation DLL error" in str(exc)
            else:
                raise AssertionError("accepted an old checkpoint")
        libraries[mode] = dll
    return matrices, libraries


def main():
    if not __debug__:
        raise RuntimeError("assertions must be enabled")
    torch.set_num_threads(1)
    matrices, libraries = prepare()
    ROOT.mkdir(exist_ok=False)
    for mode in MODES:
        (ROOT/mode).mkdir()
    for k, layout in matrices.items():
        layout.tofile(ROOT/f"{k}.bin")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    manifest = dict(commit=commit, seeds=SEEDS, modes=MODES, seconds=previous.LIMIT, budget=3840,
                    hashes={k: previous.digest(ROOT/f"{k}.bin") for k in FIXED},
                    dll={f.name: previous.digest(f) for f in BASE.glob("*.dll")},
                    baseline=previous.digest(previous.ROOT/"analysis.json"))
    previous.write(ROOT/"manifest.json", manifest)
    weeks = [(m, s, k, None) for s in SEEDS for k in FIXED for m in MODES]
    assert len(weeks)*WEEK + 24*(WEEK-FORK) == manifest["budget"]
    print("locked", commit, flush=True)
    start = monotonic()

    def run(job):
        m, s, k, origin = job
        return previous.execute(libraries[m], matrices, start, (s, k, None, origin),
                                root=ROOT/m, snapshot=snapshot)

    with ThreadPoolExecutor(max_workers=8) as pool:
        completed = list(pool.map(run, weeks))
        origins = {m: previous.prefix(ROOT/m) for m in MODES}
        print("prefix", origins, flush=True)
        if all(origins.values()):
            forks = [(m, s, k, origins[m][s]) for s in SEEDS for m in MODES
                     for k in FIXED if k != origins[m][s]]
            completed.extend(pool.map(run, forks))
    status = dict(complete=len(completed) == 56 and all(completed), settled=sum(completed),
                  elapsed=monotonic()-start)
    previous.write(ROOT/"status.json", status)
    print(status)


if __name__ == "__main__":
    main()
