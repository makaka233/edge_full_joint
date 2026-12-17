"""One REBUILD30 paired acceptance run. No policy inference or training."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import ctypes as ct
import json
import subprocess
from time import monotonic

import numpy as np
import torch

import verify_rebuild29 as prior
from verify_rebuild29 import original, paired, rows, write, digest, read, SEEDS, FIXED
from training.environment import Environment, DoublePtr, checked, load_library, read_catalog

BASE = original.RESULTS/"REBUILD30"
ROOT = BASE/"paired-r1"
DYNAMIC = ("once", "multi")
STEPS, LIMIT = 168, 7200
PATHS = len(SEEDS)*(len(FIXED)+len(DYNAMIC))
BUDGET = PATHS*STEPS
GROUPS = ((20, 128, 3), (24, 128, 6), (28, 128, 3), (16, 320, 4),
          (16, 384, 8), (16, 448, 4), (32, 384, 4))


def vector(env, name, n):
    out = np.empty(n)
    checked(getattr(env.dll, name)(env.handle, out.ctypes.data_as(DoublePtr), n))
    assert np.isfinite(out).all()
    return out


def resources(env):
    return vector(env, "rebuild30_resources", 157)


def map_layout(layout, cat, ram, ssd):
    """Permute whole columns, matching memory hosts by RAM and disk hosts by SSD."""
    needs = layout.T @ cat.stages[:, 6:]
    result = np.zeros_like(layout)
    source = cat.nodes[:, 1]
    for old, new, axis, limit in ((source == 24, ssd == 128, 0, ram),
                                  (source == 16, ram == 16, 1, ssd),
                                  (source == 32, ram == 32, 0, ram)):
        a, b = np.flatnonzero(old), np.flatnonzero(new)
        assert len(a) == len(b)
        left = a[np.argsort(needs[a, axis], kind="stable")]
        right = b[np.argsort(limit[b], kind="stable")]
        result[:, right] = layout[:, left]
    assert sorted(map(tuple, layout.T)) == sorted(map(tuple, result.T))
    return result


def prepare():
    assert PATHS == 64 and BUDGET == 10752
    assert read(prior.ROOT/"status.json")["complete"]
    old = read(prior.ROOT/"manifest.json")
    regular = load_library(BASE/"engine.dll")
    dll = load_library(BASE/"audit.dll")
    for name in ("rebuild25_audit", "rebuild30_resources", "rebuild30_audit"):
        assert not hasattr(regular, name)
        getattr(dll, name).argtypes = [ct.c_void_p, DoublePtr, ct.c_size_t]
    dll.rebuild25_compare.argtypes = [ct.c_void_p, ct.c_uint]
    dll.rebuild27_audit.argtypes = [ct.c_void_p, ct.POINTER(ct.c_uint64), ct.c_size_t]
    dll.rebuild29_event.argtypes = [ct.c_void_p, ct.c_size_t, DoublePtr, ct.c_size_t]
    cat, normal = original.validate_catalog(dll), read_catalog(regular)
    for field in ("nodes", "stages", "links"):
        np.testing.assert_array_equal(getattr(cat, field), getattr(normal, field))
    templates = {}
    for k in FIXED:
        f = prior.ROOT/f"{k}.bin"
        assert digest(f) == old["hashes"][k]
        templates[k] = np.fromfile(f, np.uint8).reshape(22, 32)
    archive = prior.ROOT/f"{SEEDS[1]}-R0.state"
    assert archive.exists() and archive.with_suffix(".state.demand").exists()
    with Environment(dll, SEEDS[1], prior.WEEK, occupancy=True) as env:
        try:
            env.restore(archive)
        except RuntimeError as exc:
            assert "simulation DLL error" in str(exc)
        else:
            raise AssertionError("accepted REBUILD29 checkpoint")

    layouts = {}
    for seed in SEEDS:
        with Environment(dll, seed, STEPS, occupancy=True) as env:
            caps = resources(env)
            assert np.allclose(caps[112:134].min(), caps[-1])
            ram, ssd = caps[32:64], caps[64:96]
            assert sorted(zip(ram, ssd)) == sorted((r, d) for r, d, n in GROUPS for _ in range(n))
            validate = original.Feasibility(np.stack([ram, ssd], axis=1), cat.stages[:, 6:])
            layouts[seed] = {}
            for k in FIXED:
                layout = map_layout(templates[k], cat, ram, ssd)
                validate.validate(layout)
                layouts[seed][k] = layout
            assert len({m.tobytes() for m in layouts[seed].values()}) == 6
    return dll, layouts


def segments(history):
    # Count the final tail once with the last scored period.
    ends = history[:STEPS-1]+[history[-1]]
    area = np.diff([e["delay"]+e["age"] for e in ends], prepend=0.)
    count = np.diff([e["arrived"] for e in ends], prepend=0)
    assert (count > 0).all() and (area > 0).all()
    return area, count


def schedules(fixed):
    """Retrospective diagnostics only. Minimize summed area / summed count
    on fixed bins. No switched trajectory participates in choosing either plan.
    """
    values = np.asarray([segments(fixed[k]) for k in FIXED])
    area, count = values[:, 0], values[:, 1]
    t = np.arange(STEPS)
    cumulative = np.cumsum(values, axis=2)
    # Evaluate all one-cut ratios analytically, including no switch.
    head = cumulative[:, None, :, :-1]
    tail = cumulative[None, :, :, -1:] - cumulative[None, :, :, :-1]
    costs = head + tail
    ratios = costs[:, :, 0]/costs[:, :, 1]
    a, b, split = np.unravel_index(np.argmin(ratios), ratios.shape)
    single = np.where(t <= split, a, b)
    single_cost = float(ratios[a, b, split])
    # Fractional minimization on separable fixed bins. At the minimizer,
    # sum_t min_k(area[k,t] - mean*count[k,t]) is zero.
    mean = single_cost
    for _ in range(64):
        choices = (area-mean*count).argmin(axis=0)
        new = float(area[choices, t].sum()/count[choices, t].sum())
        if abs(new-mean) <= 1e-12*max(1., mean):
            break
        mean = new
    else:
        raise ArithmeticError("fixed-bin ratio did not converge")
    assert new <= single_cost+1e-10
    return {name: dict(layouts=[FIXED[i] for i in ids], planned_ms=1000*cost,
                       switches=int(np.sum(np.diff(ids) != 0)))
            for name, ids, cost in (("once", single, single_cost), ("multi", choices, new))}


def snapshot(env, tick):
    item = paired.snapshot(env, tick, tick > STEPS)
    assert item["mode"] == 30
    item["resource_audit"] = vector(env, "rebuild30_audit", 5).tolist()
    return item


def run(dll, matrices, start, seed, label, plan):
    tag = f"{seed}-{label}"
    if monotonic()-start >= LIMIT:
        return False
    with ExitStack() as stack, (ROOT/f"{tag}.jsonl").open("x") as log:
        def fresh():
            return stack.enter_context(Environment(dll, seed, STEPS, occupancy=True))
        env = fresh()
        checked(dll.rebuild25_compare(env.handle, 0))
        for tick in range(1, STEPS+2):
            if monotonic()-start >= LIMIT:
                return False
            key = plan[min(tick, STEPS)-1]
            prev = env.report()
            params = resources(env)
            done = env.step(matrices[key])
            item = snapshot(env, tick)
            print(json.dumps(dict(**item, layout=key, params=params.tolist()), allow_nan=False),
                  file=log, flush=True)
            if tick == STEPS:
                write(ROOT/f"{tag}.events.json", prior.event_log(env, item))
            if done:
                assert tick >= STEPS
                print(f"{monotonic()-start:.1f}s {tag} settled tick={tick}", flush=True)
                return True
            if tick <= STEPS:
                obs, bins = env.observe()
                assert bins == min(24, 8*tick)
                assert round(obs[:2048].sum()*900) == item["arrived"]-prev.arrived
                np.testing.assert_allclose(obs[7016:9064].sum()*900,
                                           item["delay"]+item["age"]-prev.area, rtol=1e-8)
                np.testing.assert_array_equal(obs[6144:6848], matrices[key].ravel())
            if label == "R0" and tick == 12:
                # Continue the same budgeted path after restoring. No repeated step.
                state = ROOT/f"{tag}.state"
                env.save(state)
                restored = fresh()
                restored.restore(state)
                assert snapshot(restored, tick) == item
                np.testing.assert_array_equal(resources(restored), resources(env))
                np.testing.assert_array_equal(restored.observe()[0], obs)
                env = restored
            if tick % 24 == 0:
                print(f"{monotonic()-start:.1f}s {tag} tick={tick}", flush=True)
        return False


def main():
    if not __debug__:
        raise RuntimeError("assertions must be enabled")
    torch.set_num_threads(1)
    dll, matrices = prepare()
    ROOT.mkdir(exist_ok=False)
    for s, group in matrices.items():
        for name, layout in group.items():
            layout.tofile(ROOT/f"{s}-{name}.bin")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    manifest = dict(commit=commit, seeds=SEEDS, seconds=LIMIT, periods=STEPS, budget=BUDGET,
                    hashes={p.name: digest(p) for p in sorted(ROOT.glob("*.bin"))},
                    dll={p.name: digest(p) for p in BASE.glob("*.dll")},
                    prior=digest(prior.ROOT/"manifest.json"))
    write(ROOT/"manifest.json", manifest)
    print("locked", commit, flush=True)
    start, plans = monotonic(), {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        def execute(job):
            seed, label, path = job
            return run(dll, matrices[seed], start, seed, label, path)
        jobs = [(s, k, [k]*STEPS) for s in SEEDS for k in FIXED]
        fixed = list(pool.map(execute, jobs))
        extra = []
        if all(fixed):
            for s in SEEDS:
                plans[s] = schedules({k: rows(ROOT/f"{s}-{k}.jsonl") for k in FIXED})
            write(ROOT/"plans.json", plans)
            print("all diagnostic schedules locked", flush=True)
            # One job per seed per wave, no selection after replay.
            jobs = [(s, k, plans[s][k]["layouts"]) for k in DYNAMIC for s in SEEDS]
            extra = list(pool.map(execute, jobs))
    n = sum(fixed)+sum(extra)
    status = dict(complete=n == PATHS, settled=n, elapsed=monotonic()-start)
    write(ROOT/"status.json", status)
    print(status, flush=True)


if __name__ == "__main__":
    main()
