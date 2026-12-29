"""REBUILD192 static necessary CPU supply for the first severe deployment step.

python -B -m research.REBUILD192.assignment_floor --out assignment_0512

Eligibility is defined by the archived complete deployment X. A new arrival
in [l,r) completed by r must receive *all* its stage work in [l,r) under X.
Give these requests all CPU supply and ignore all release, network, startup
and older work. This can only increase the number that can finish by r.

For any S, a stage i can process at most sum_j Xij Cj / wij units of request
size. Stages of a business see the same arrivals, so take a maximum over
their deficits, then add across disjoint businesses. Also test nonnegative
node prices p. Each job must consume at least its size times the sum over
its stages of min_{eligible j} pj wij. Prices are explicit witnesses, never
optimized. For uniform S the exact node of every stage of a completed job
is fixed by its global ID and X. Charge each job once with all its stages
in a node set, then fit the smallest complete job costs first. Never sum
bounds for overlapping populations. All intervals end before redeployment,
including the pre-drain end of the final step. No conclusions about the
later targets of unfinished requests are needed.
"""
import argparse
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import subprocess
import time

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"
import numpy as np

from simulation.catalog192 import AP, B, BUS, FIRST, M, draw, key, provision
from .cap_bound import WORD, mix, uniform

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT/"runs/results/REBUILD192"
RUNS = {
    "h5_exposure": "05539e461b38fa91042119a2b5a045fb87699831ea5ef0b168dec783d0635247",
    "h6_joint": "cfa45a7bae5ecc536a6a742ff5f5954f60c78779e69710ab099e65a40966bbdd",
}
UPDATES, SEED, STEP = 512, 192941, 8
L, R = np.triu_indices(STEP)


def require(condition, message):
    if not condition:
        raise ArithmeticError(message)


def digest(data):
    return sha256(data).hexdigest()


def read(path, sources, lines=None):
    if lines is not None:
        with path.open("rb") as f:
            rows = [f.readline() for _ in range(lines)]
        require(all(r.endswith(b"\n") for r in rows), "incomplete prefix")
        data = b"".join(rows)
    else:
        data = path.read_bytes()
    label = path.relative_to(ROOT).as_posix()
    sources[label + (f":1-{lines}" if lines else "")] = digest(data)
    return data


def recover(split, index, history, cdf, step):
    """Only these eight absolute frames. Global IDs never restart at a step."""
    seed = np.uint64(key(split, index, "arrival"))
    lo = step*STEP
    first = int(history[:lo].sum())
    business, scales, frames = [], [], []
    require(len(history) >= lo+STEP and len(cdf) >= lo+STEP, "missing step")
    for t in range(STEP):
        f = lo+t
        h = history[f]
        n = int(h.sum())
        local = np.arange(n, dtype=np.uint64)
        stream = seed ^ mix(np.array([f+31], dtype=np.uint64))[0]
        # Even random words give the CDF mark. Odd words set arrival times.
        words = stream + (2*local + 2)*WORD
        marks = np.searchsorted(cdf[f], uniform(words)*cdf[f, -1], side="right")
        np.testing.assert_array_equal(np.bincount(marks, minlength=AP*B), h.ravel())
        scales.append(.5 + uniform(seed ^ mix(local + np.uint64(first+877))))
        business.append(marks % B)
        frames.append(np.full(n, t, dtype=np.int8))
        first += n
    size = np.concatenate(scales)
    require(np.all((size >= .5) & (size <= 1.5)), "request size support")
    return (np.arange(first-len(size), first, dtype=np.uint64), np.concatenate(business),
            size, np.concatenate(frames))


def windows(v):
    prefix = np.concatenate((np.zeros_like(v[:1]), np.cumsum(v, axis=0)))
    return prefix[R+1] - prefix[L]


def count_short(work, supply):
    """Fewest jobs that cannot fit. Upward slack protects integer boundaries."""
    ordered = np.sort(work)
    prefix = ordered.cumsum()
    return len(ordered)-int(np.searchsorted(prefix, supply*(1.+1e-9)+1e-7, side="right"))


def fixed_load(x, work, stream, arrivals):
    ids, business, size, frame = arrivals
    n = x.shape[1]
    # One sparse list of (request index, cost) for each CPU; a request can
    # occur more than once here, but only once in each counting inequality.
    entries = [[] for _ in range(n)]
    mass = np.zeros((STEP, M, n))
    for i in range(M):
        rows = np.flatnonzero(business == BUS[i])
        eligible = np.flatnonzero(x[i])
        u = uniform(np.uint64(stream) ^ mix(ids[rows]*np.uint64(M) + np.uint64(i)))
        nodes = eligible[(u*len(eligible)).astype(int)]
        # Cast *before* multiplying: frame can be int8 and n can exceed 32.
        bins = frame[rows].astype(int)*n + nodes
        mass[:, i, :] = np.bincount(bins, weights=size[rows], minlength=STEP*n).reshape(STEP, n)
        for j in eligible:
            group = rows[nodes == j]
            if len(group):
                entries[j].append((group, work[i, j]))
    return mass, entries


def bounds(x, work, supply, stream, arrivals):
    """All 36 intervals. Supply is eight per-CPU frame service integrals."""
    ids, business, size, frame = arrivals
    n = x.shape[1]
    require(x.shape == work.shape == (M, n) and x.any(1).all() and np.isin(x, (0, 1)).all(),
            "invalid fixed deployment")
    require(supply.shape == (STEP, n) and supply.min() > 0 and work.min() > 0, "resource units")
    cap = windows(supply)
    birth_mass = np.bincount(frame.astype(int)*B + business, weights=size,
                             minlength=STEP*B).reshape(STEP, B)
    need = windows(birth_mass)
    by_stage = need[:, BUS]
    # For every price ray, charge the cheapest eligible host independently
    # at each mandatory stage. Each stage's own price gives its unit bound.
    prices = np.vstack((x/work, np.ones(n)))
    unit_cost = np.where(x[None].astype(bool), prices[:, None]*work, np.inf).min(2)
    priced_business = np.add.reduceat(unit_cost, FIRST[:-1], axis=1)
    capacity = cap @ prices.T
    priced = need @ priced_business.T
    by_business = np.minimum.reduceat(capacity[:, :M], FIRST[:-1], axis=1)
    mass, entries = fixed_load(x, work, stream, arrivals)
    np.testing.assert_allclose(mass.sum(2), birth_mass[:, BUS], rtol=1e-10, atol=1e-8)
    assigned = windows(mass)*work
    load = assigned.sum(1)
    # At one stage a job has exactly one target, so deficits across CPUs
    # at that stage have disjoint victims. Businesses also have disjoint jobs.
    short = (assigned-cap[:, None, :]*(1.+1e-9))/(1.5*work)
    short = np.ceil(np.maximum(0., short-1e-6)).astype(np.int64).sum(2)
    fixed_stage = np.maximum.reduceat(short, FIRST[:-1], axis=1).sum(1)
    any_stage, any_price, fixed_pool = np.zeros((3, len(L)), dtype=np.int64)
    best_ray = np.full(len(L), -1)
    witness = np.zeros((len(L), n), dtype=bool)
    starts = np.searchsorted(frame, np.arange(STEP+1))
    # Cache only the few overloaded CPUs. A job's multiple local stages
    # accumulate in the same array cell, including at a co-located stage.
    costs = {}
    for k, (l, r) in enumerate(zip(L, R)):
        ix = slice(starts[l], starts[r+1])
        jobs, scales = business[ix], size[ix]
        for b in np.flatnonzero(need[k] > by_business[k]):
            any_stage[k] += count_short(scales[jobs == b], by_business[k, b])
        for ray in np.flatnonzero(priced[k] > capacity[k]):
            h = count_short(scales*priced_business[ray, jobs], capacity[k, ray])
            if h > any_price[k]:
                any_price[k], best_ray[k] = h, ray
        overloaded = np.flatnonzero(load[k] > cap[k])
        union = np.zeros(len(jobs)) if len(overloaded) > 1 else None
        for j in overloaded:
            if j not in costs:
                cost = np.zeros(len(size))
                for group, w in entries[j]:
                    cost[group] += size[group]*w
                costs[j] = cost
            v = costs[j][ix]
            np.testing.assert_allclose(v.sum(), load[k, j], rtol=1e-10, atol=1e-7)
            h = count_short(v[v > 0], cap[k, j])
            if h > fixed_pool[k]:
                fixed_pool[k] = h
                witness[k] = False
                witness[k, j] = True
            if union is not None:
                union += v
        if union is not None:
            h = count_short(union[union > 0], cap[k, overloaded].sum())
            if h > fixed_pool[k]:
                fixed_pool[k] = h
                witness[k] = False
                witness[k, overloaded] = True
    any_s = np.maximum(any_stage, any_price)
    fixed_s = np.maximum.reduce((any_s, fixed_stage, fixed_pool))
    require((fixed_s <= starts[R+1]-starts[L]).all(), "duplicate request count")
    return dict(start=L, end=R, arrivals=starts[R+1]-starts[L], x=x, work=work, supply=cap,
                demand_stage=by_stage, eligible_capacity=capacity[:, :M],
                assigned_frame_mi=mass*work, any_stage=any_stage, any_price=any_price,
                price_ray=best_ray, fixed_stage=fixed_stage, fixed_pool=fixed_pool,
                pool_nodes=witness, any_s=any_s, fixed_s=fixed_s,
                max_stage_ratio=(assigned/cap[:, None]).max(),
                max_eligible_ratio=(by_stage/capacity[:, :M]).max())


def inputs(sources):
    ledgers = {}
    for name, expected in RUNS.items():
        path = BASE/name
        run = read(path/"run.json", sources)
        require(digest(run) == expected, f"{name} run manifest")
        hashes = json.loads(run)["hashes"]
        files = ["simulation/catalog192.py", "simulation/world192.py",
                 "simulation/edge192/engine.cpp", "training/learn192.py"]
        files.append("training/ensemble192.py" if name == "h6_joint" else "training/field192.py")
        for src in files:
            p = ROOT/src
            require(digest(read(p, sources)) == hashes[p.name], f"source drift {src}")
        steps = [json.loads(s) for s in read(path/"updates.jsonl", sources, UPDATES).splitlines()]
        rows = [json.loads(s) for s in read(path/"episodes.jsonl", sources, UPDATES*4).splitlines()]
        for i, entry in enumerate(steps):
            group = rows[4*i:4*i+4]
            require(entry["update"] == i+1 and entry["peak"] == max(r["backlog"] for r in group),
                    "update alignment")
            for j, row in enumerate(group):
                ix = key("fit", SEED, ("estate", i+1, j//2))
                require((row["split"], row["seed"], row["update"], row["index"], row["arm"],
                         row["steps"]) == ("fit", SEED, i+1, ix, j%2, 12), "episode order")
                require((row["requests"], row["hash"]) ==
                        (group[j ^ 1]["requests"], group[j ^ 1]["hash"]), "arm pairing")
                require(any(entry["pair"][j//2]["severe"]) ==
                        (max(row["backlog"], group[j ^ 1]["backlog"]) > 10000), "period flag")
        ledgers[name] = rows
    for a, b in zip(*ledgers.values()):
        require(all(a[k] == b[k] for k in ("hash", "requests", "index", "arm")), "source mismatch")
    legacy = read(BASE/"load_floor_a/systems.jsonl", sources)
    report = json.loads(read(BASE/"load_floor_a/report.json", sources))
    require(digest(legacy) == report["systems_sha256"], "legacy control")
    prior = {r["index"]: r for line in legacy.splitlines() if (r := json.loads(line))["split"] == "fit"}
    return ledgers, prior


def audit(folder, name, r, s, cdf, caps, prior, sources, shared):
    u, ix, arm = r["update"], r["index"], r["arm"]
    file = BASE/name/f"e{u:05d}_{ix}_{arm}.npz"
    with np.load(io.BytesIO(read(file, sources)), allow_pickle=False) as z:
        history, f, offered, area = z["history"], z["frames"], z["offered"], z["exposure"]
        first = int(np.flatnonzero(f[:, 4] > 10000)[0])
        step, when = divmod(first, STEP)
        x = z["x"][step]
        require(history.sum() == z["hist"].sum() == f[:, 1].sum() == r["requests"] and
                r["nodes"] == s.n and f[:, 4].max() == r["backlog"] and f[-1, 23] == 0 and
                f[-1, 4] == r["drain"] and len(f) == len(history) == 96, "episode ledger")
    np.testing.assert_array_equal(history.sum((1, 2)), f[:, 0])
    np.testing.assert_array_equal(np.cumsum(f[:, 0]-f[:, 1]), f[:, 23])
    np.testing.assert_array_equal(f[:-1, 4], f[:-1, 23])
    np.testing.assert_array_equal(offered[:, 2], caps.reshape(12, STEP, -1).sum(1)*900.)
    np.testing.assert_allclose(area.sum(1), f[:, 3].reshape(12, STEP).sum(1), rtol=2e-8, atol=1e-7)
    np.testing.assert_allclose([f[-1, 20], area.sum()], r["total"], rtol=2e-8, atol=1e-7)
    h = digest(history.tobytes())
    require(shared.setdefault("history", h) == h, "different history on shared input")
    if step not in shared:
        shared[step] = recover("fit", ix, history, cdf, step)
    arrivals = shared[step]
    lo = STEP*step
    q = f[lo:lo+STEP, 4].astype(int)
    data = bounds(x, s.work, caps[lo:lo+STEP, :s.n]*900., key("fit", ix, ("S", 0)), arrivals)
    require(np.all(data["fixed_s"] <= q[R]), "bound exceeds physical backlog")
    floors = {k: [int(data[k][R == i].max()) for i in range(STEP)]
              for k in ("any_s", "fixed_s", "any_stage", "any_price", "fixed_stage", "fixed_pool")}
    legacy = name == "h5_exposure" and u <= 160 and step == 0
    if legacy:
        old = prior[ix]["arms"][str(arm)]
        np.testing.assert_array_equal(old["queue"], q)
        np.testing.assert_allclose(old["stage"], data["max_stage_ratio"], rtol=1e-10, atol=1e-9)
        require(old["deployment_sha"] == digest(x.tobytes()) and
                np.all(np.array(old["cpu_floor_by_frame"]) <= floors["fixed_s"]), "legacy regression")
    out = f"{name}_{u:04d}_{ix}_{arm}.npz"
    np.savez_compressed(folder/out, **data)
    return dict(run=name, update=u, index=ix, arm=arm, requests=r["requests"],
                arrival_hash=r["hash"], history_sha=h, first_frame=first,
                step=step, first_local=when, first_backlog=int(q[when]), backlog=q.tolist(),
                entered=int(f[lo-1, 4]) if lo else 0, births=len(arrivals[0]),
                first_id=int(history[:lo].sum()), legacy=legacy, source=file.name,
                detail=out, detail_sha=digest((folder/out).read_bytes()),
                max_stage_ratio=float(data["max_stage_ratio"]),
                max_eligible_ratio=float(data["max_eligible_ratio"]), **floors)


def summarize(rows):
    result = dict(arms=len(rows), systems=len({r["index"] for r in rows}),
                  selected_period_arrivals=sum(r["births"] for r in rows),
                  legacy_verified=sum(r["legacy"] for r in rows))
    for when in ("first", "step"):
        def amount(r, kind):
            return r[kind][r["first_local"]] if when == "first" else max(r[kind])
        any_s = [amount(r, "any_s") for r in rows]
        fixed_s = [amount(r, "fixed_s") for r in rows]
        result[when] = dict(any_positive=sum(x > 0 for x in any_s),
                            any_over=sum(x > 10000 for x in any_s),
                            fixed_positive=sum(x > 0 for x in fixed_s),
                            fixed_over=sum(x > 10000 for x in fixed_s),
                            additional_fixed=sum(x <= 10000 < y for x, y in zip(any_s, fixed_s)),
                            unresolved=sum(y <= 10000 for y in fixed_s),
                            max_any=max(any_s, default=0), max_fixed=max(fixed_s, default=0))
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    args = p.parse_args()
    if not args.out.isidentifier() or not args.out.startswith("assignment_"):
        p.error("use a new assignment_ directory")
    out = BASE / args.out
    if out.exists():
        raise FileExistsError(out)
    start = time.perf_counter()
    sources = {}
    ledgers, prior = inputs(sources)
    out.mkdir()
    rows = []
    with (out/"cases.jsonl").open("x", encoding="utf8") as target:
        for i in range(0, 4*UPDATES, 2):
            todo = [(name, r) for name, episodes in ledgers.items() for r in episodes[i:i+2]
                    if r["backlog"] > 10000]
            if not todo:
                continue
            s = provision(draw("fit", todo[0][1]["index"]))
            cdf, caps = s.exogenous(96)
            shared = {}
            for name, r in todo:
                row = audit(out, name, r, s, cdf, caps, prior, sources, shared)
                rows.append(row)
                print(json.dumps(row, allow_nan=False), file=target)
                if len(rows) % 100 == 0:
                    print(len(rows), round(time.perf_counter()-start, 2), flush=True)
    report = {}
    for name, original in ledgers.items():
        picked = [r for r in rows if r["run"] == name]
        require(len(picked) == sum(r["backlog"] > 10000 for r in original), "missing severe arm")
        report[name] = dict(episodes=len(original), systems=len(original)//2,
                            requests=sum(r["requests"] for r in original), severe=summarize(picked),
                            cold=summarize([r for r in picked if r["step"] == 0]),
                            hot=summarize([r for r in picked if r["step"] > 0]),
                            blocks=[summarize([r for r in picked if k < r["update"] <= k+128])
                                    for k in range(0, UPDATES, 128)])
    report.update(seconds=time.perf_counter()-start, sha256=digest(Path(__file__).read_bytes()),
                  helper_sha256=digest(Path(__file__).with_name("cap_bound.py").read_bytes()),
                  cases_sha256=digest((out/"cases.jsonl").read_bytes()),
                  checkout=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                  notes=[
        "Descriptive post-hoc audit of first 512 updates per run. Two arms per independent system.",
        "Only episodes whose frame-end backlog exceeded 10000 are opened. Only their first such step is reconstructed.",
        "All indices zero based. Intervals [start,end] use inclusive local frame indices of 900 s each.",
        "first means intervals ending at the first frame-end above 10000. step also includes later frame ends.",
        "All arrivals in each interval receive optimistic access to its entire CPU supply under the archived X.",
        "Any S omits older jobs, routing, admission and precedence. Prices are X_i/work_i plus all ones.",
        "Fixed S adds the global request/stage key and ordered placement map. No bound can prove serviceability.",
        "additional_fixed is a stronger certificate, not evidence an alternative S could have avoided failure.",
        "assigned_frame_mi is the cost if every new arrival finished before redeployment, not metered admissions.",
        "demand_stage and eligible_capacity are in normalized request-size units. supply and assigned_frame_mi are MI.",
        "CDF marks checked against every selected AP-business-frame count. Stored arrival hashes matched across arms.",
        "Final frame end is pre-drain. No arrivals, actors, simulators, solvers or training runs executed."])
    for filename, obj in (("summary", report), ("sources", sources)):
        with (out/(filename+".json")).open("x", encoding="utf8") as fh:
            json.dump(obj, fh, indent=2, allow_nan=False)
    print(out, report["seconds"], flush=True)


if __name__ == "__main__":
    main()
