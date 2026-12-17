"""One locked acceptance run. The trigger reads only completed opportunity bins."""
import ctypes as ct
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from time import monotonic

import numpy as np
import torch

import verify_rebuild25 as original
import verify_rebuild27 as paired
import verify_rebuild28 as previous
from analyze_rebuild25 import interval, read
from training.environment import DoublePtr, checked, load_library, read_catalog

BASE = original.RESULTS / "REBUILD29"
ROOT = BASE / "paired-r1"
SEEDS = tuple(31000000 + 16*i for i in range(8))
FIXED, WEEK = (*original.FIXED, "R4", "R5"), original.WEEK
FIRST, LAST, LIMIT = 12, 72, 4500
BUDGET = len(SEEDS)*len(FIXED)*(WEEK + WEEK-FIRST)
rows, write, digest = original.rows, original.write, original.digest


INDEX = [0, 3, 6, 9, 12, 15, 18, 20]


def change(history):
    """Conditional regional TV weighted by the two service shares' mean."""
    end, split, beginning = (np.asarray(history[j]["offered"], dtype=np.int64)
                             for j in (-1, -3, -9))
    def shares(x):
        mass = x.sum(axis=0)
        assert np.all(mass > 0)
        return mass/mass.sum(), x/mass
    p, q = shares(end-split)
    a, b = shares(split-beginning)
    return float(.25*np.sum((p+a)*np.abs(q-b)))


def event_log(env, item):
    records = []
    buf = (ct.c_double*76)()
    for i in range(item["long_events"] + item["short_events"]):
        checked(env.dll.rebuild29_event(env.handle, i, buf, len(buf)))
        records.append(list(buf))
    return records


def additional(base):
    # Zero-based stage and node IDs. Only exchange the two index assignments.
    for name, edits in (("R4", [(8, 6, 0), (24, 18, 12)]),
                        ("R5", [(28, 0, 6), (12, 12, 18)])):
        matrix = base.copy()
        for node, donor, recipient in edits:
            assert matrix[donor, node] and not matrix[recipient, node]
            matrix[donor, node], matrix[recipient, node] = 0, 1
        yield name, matrix


def prepare():
    assert BUDGET == 7488 and SEEDS == previous.SEEDS
    assert read(previous.ROOT/"status.json")["complete"]
    prior = read(previous.ROOT/"manifest.json")
    regular = load_library(BASE/"engine.dll")
    assert not hasattr(regular, "rebuild27_audit") and not hasattr(regular, "rebuild25_compare")
    dll = load_library(BASE/"audit.dll")
    assert not hasattr(regular, "rebuild29_event")
    dll.rebuild29_event.argtypes = [ct.c_void_p, ct.c_size_t, DoublePtr, ct.c_size_t]
    dll.rebuild25_compare.argtypes = [ct.c_void_p, ct.c_uint]
    dll.rebuild25_audit.argtypes = [ct.c_void_p, DoublePtr, ct.c_size_t]
    dll.rebuild27_audit.argtypes = [ct.c_void_p, ct.POINTER(ct.c_uint64), ct.c_size_t]
    cat = original.validate_catalog(dll)
    normal = read_catalog(regular)
    for key in ("nodes", "links", "stages"):
        np.testing.assert_array_equal(getattr(cat, key), getattr(normal, key))
    with original.Environment(dll, SEEDS[0], WEEK, occupancy=True) as env:
        buf = (ct.c_uint64*68)()
        checked(dll.rebuild27_audit(env.handle, buf, 68))
        assert buf[67] == 29
        old = previous.ROOT/f"{SEEDS[1]}-{FIXED[0]}.state"
        assert old.is_file() and old.with_suffix(".state.demand").is_file()
        try:
            env.restore(old)
        except RuntimeError as exc:
            assert "simulation DLL error" in str(exc)
        else:
            raise AssertionError("accepted REBUILD28 checkpoint")
    matrices = {}
    check = original.Feasibility(cat.nodes[:, 1:], cat.stages[:, 6:])
    for name in previous.FIXED:
        path = previous.ROOT/f"{name}.bin"
        assert digest(path) == prior["hashes"][name]
        layout = np.fromfile(path, np.uint8).reshape(22, 32)
        check.validate(layout)
        matrices[name] = layout
        assert np.all(layout[INDEX].sum(axis=1) == 2)
    for name, layout in additional(matrices["R0"]):
        check.validate(layout)
        assert sorted(layout[INDEX].sum(axis=1)) == [1, 1, 2, 2, 2, 2, 3, 3]
        matrices[name] = layout
    assert tuple(matrices) == FIXED
    return dll, matrices


def run(dll, matrices, start, seed, name, origin=None, fork=0):
    tag = original.filename(seed, name, origin=origin)
    history = []
    saved = 0
    if monotonic()-start >= LIMIT:
        return None
    with original.Environment(dll, seed, WEEK, occupancy=True) as env, (ROOT/f"{tag}.jsonl").open("x") as log:
        checked(dll.rebuild25_compare(env.handle, 0))
        if origin:
            source = ROOT/f"{seed}-{origin}"
            env.restore(source.with_suffix(".state"))
            assert paired.snapshot(env, fork, False) == rows(source.with_suffix(".jsonl"))[fork-1]
        for tick in range(fork+1, WEEK+2):
            if monotonic()-start >= LIMIT:
                return None
            prior = env.report()
            done = env.step(matrices[name])
            item = paired.snapshot(env, tick, tick > WEEK)
            print(json.dumps(item, allow_nan=False), file=log, flush=True)
            history.append(item)
            assert item["mode"] == 29
            if tick == WEEK:
                write(ROOT/f"{tag}.events.json", event_log(env, item))
            if done:
                assert tick >= WEEK
                print(f"{monotonic()-start:.1f}s {tag} settled tick={tick}", flush=True)
                return saved
            if tick <= WEEK:
                obs, bins = env.observe()
                assert bins == min(24, 8*tick)
                assert round(obs[:2048].sum()*900) == item["arrived"]-prior.arrived
                np.testing.assert_allclose(obs[7016:9064].sum()*900,
                                           item["delay"]+item["age"]-prior.area, rtol=1e-8)
                np.testing.assert_array_equal(obs[6144:6848], matrices[name].ravel())
                if not origin and not saved and FIRST <= tick <= LAST and change(history) >= .20:
                    saved = tick
                    env.save(ROOT/f"{tag}.state")
                    print(f"{tag} trigger hour={2*tick}", flush=True)
            if tick % 12 == 0:
                print(f"{monotonic()-start:.1f}s {tag} tick={tick}", flush=True)
    return None


def main():
    if not __debug__:
        raise RuntimeError("assertions must be enabled")
    torch.set_num_threads(1)
    dll, matrices = prepare()
    ROOT.mkdir(exist_ok=False)
    for name, layout in matrices.items():
        layout.tofile(ROOT/f"{name}.bin")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    manifest = dict(commit=commit, seeds=SEEDS, seconds=LIMIT, budget=BUDGET, threshold=.20,
                    first=FIRST, last=LAST, hashes={k: digest(ROOT/f"{k}.bin") for k in FIXED},
                    dll={f.name: digest(f) for f in BASE.glob("*.dll")},
                    baseline=digest(previous.ROOT/"analysis.json"))
    write(ROOT/"manifest.json", manifest)
    print("locked", commit, flush=True)
    start = monotonic()
    plan, forks = {}, []
    jobs = [(s, k) for s in SEEDS for k in FIXED]
    with ThreadPoolExecutor(max_workers=8) as pool:
        def execute(job):
            return run(dll, matrices, start, *job)

        fixed = dict(zip(jobs, pool.map(execute, jobs)))
        for s in SEEDS:
            triggers = {fixed[s, k] for k in FIXED}
            if None in triggers:
                continue
            assert len(triggers) == 1
            tick = triggers.pop()
            plan[s] = dict(tick=tick)
            if tick:
                scores = {k: interval(rows(ROOT/f"{s}-{k}.jsonl"), end=tick) for k in FIXED}
                origin = min(FIXED, key=scores.get)
                plan[s].update(origin=origin, scores=scores)
                forks.extend((s, k, origin, tick) for k in FIXED)
        write(ROOT/"prefix.json", plan)
        print("forks", plan, flush=True)
        forks.sort(key=lambda job: job[3])
        assert len(jobs)*WEEK+sum(WEEK-j[3] for j in forks) <= BUDGET
        results = list(fixed.values()) + list(pool.map(execute, forks))
    settled = sum(x is not None for x in results)
    status = dict(complete=len(plan) == len(SEEDS) and settled == len(results),
                  settled=settled, elapsed=monotonic()-start)
    write(ROOT/"status.json", status)
    print(status)


if __name__ == "__main__":
    main()
