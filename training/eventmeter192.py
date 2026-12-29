"""Isolated full-demand S accounting. No deployment learning or policy updates."""
import argparse
from hashlib import sha256
import io
import json
import math
import os
from pathlib import Path
import shutil
import time

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
from research.REBUILD192 import s_proof as proof
from simulation.catalog192 import BUS, M, draw, key, provision
from simulation.world192 import OUT, ROOT, STEP, Prefix
from training.run192 import start, write
from training.speed192 import equal, read, sha

require = proof.require
BASE = OUT/"h6_dev_36_1536"
LABEL = "h6_joint-1536-base"
META = "764ec96f32c0543c238d6b8776983ba6d7cd7b1493bc22ca9a0057da6a83a2b5"
WEIGHTS = "d64fec3378d159765a9cc7a411cccfd1c70b4677ca44ed0f482e60ec06f4fc1c"
ARCHIVES = {
    39: "605a4b459d66acb4804f74336626e46ae791eca70796090ce8ebefb72fc7373d",
    40: "297e7ca99793291d342e1eeaf1c87c3cdb4fddb720d259689f572a556a1f3bd0",
}
LIBRARY = "423c680b726b21f4022bd49fb7b6dcf48efacb9c16ff3f1ba68bf70f79f92d54"
MODES = ("uniform", "race0", "scored0", "race1", "scored1")
ROTATIONS = (0, 2, 4)


def isolated(folder, standard, info):
    """Copy a matching, immutable proof bundle or build only inside this fresh run."""
    before = dict(proof.inputs(), compiler=proof.ref.compiler(), version=info["version"],
                  standard=sha(standard))
    token = sha256(json.dumps(before, sort_keys=True).encode()).hexdigest()[:20]
    private = folder/"native"
    origin = None
    for path in sorted((OUT/"s_proof_a").glob(token+"_*/build.json")):
        meta = read(path)
        require(meta["inputs"] == before and meta["binary"] in ("audit.dll", "audit.so")
                and sha(path.parent/meta["binary"]) == meta["sha256"]
                and sha(path.parent/"engine.cpp") == before["generated"], "proof bundle changed")
        dest = private/(token+"_copy")
        dest.mkdir(parents=True)
        for name in ("build.json", "engine.cpp", meta["binary"]):
            shutil.copyfile(path.parent/name, dest/name)
        origin = path.relative_to(ROOT).as_posix()
        break
    engine = proof.independent(private)
    binary = Path(engine.load()._name)
    build = read(binary.parent/"build.json")
    require(binary.is_relative_to(private) and build["inputs"] == before and
            sha(binary) == build["sha256"] and sha(standard) == LIBRARY, "isolated build")
    return engine, binary, dict(origin=origin, binary=binary.relative_to(folder).as_posix(), build=build)


def inventory(x, history):
    """All stages of each arrival must be executed once, including decisions during drain."""
    x, history = np.asarray(x), np.asarray(history)
    require(x.ndim == 2 and x.shape[0] == M and np.isin(x, (0, 1)).all()
            and history.shape == (STEP, 32, 8) and history.dtype.kind in "iu" and (history >= 0).all(),
            "invalid workload")
    sizes = x.sum(1, dtype=np.int64)
    counts = history.sum((0, 1), dtype=np.int64)[BUS]
    free = sizes > 1
    require(sizes.min() > 0 and counts[free].sum() > 0, "missing stage or no free decisions")
    return dict(requests=int(history.sum()), events=int(counts.sum()), forced=int(counts[~free].sum()),
                free=int(counts[free].sum()), scored_candidates=int(counts[free]@sizes[free]),
                max_candidates=int(sizes[counts > 0].max()), copies=int(sizes.sum()),
                copies_per_stage=sizes, events_per_stage=counts,
                zero_logp=-float(counts@np.log(sizes)))


def legal(s, x, path):
    size = M*s.n
    require(path.ndim == 1 and path.dtype.kind in "iu" and path[-1] == size
            and len(path) == int(x.sum())+1 and np.array_equal(np.sort(path[:-1]), np.flatnonzero(x)),
            "X versus original path")
    with Prefix(s, np.zeros_like(x)) as prefix:
        prev = -1
        for j in path:
            require(prefix.choices(prev)[j], "illegal archived transition")
            prev = int(j)


def source(ix):
    raw = (BASE/f"{ix}_{LABEL}_0.npz").read_bytes()
    require(sha256(raw).hexdigest() == ARCHIVES[ix], "changed H6 development archive")
    with np.load(io.BytesIO(raw), allow_pickle=False) as a:
        x = a["x"][0].copy()
        ids = a["paths"][:a["count"][0]].copy()
        history = a["history"][:STEP].copy()
        frames = a["frames"][:STEP].copy()
    s = provision(draw("dev", ix))
    legal(s, x, ids)
    # Use the exact horizon of the archived external generator, then stop arrivals after 2 h.
    tape = tuple(v[:STEP].copy() for v in s.exogenous(336*STEP))
    net_key = key("audit", ix, ("eventmeter", "random-S"))
    net = np.random.default_rng(net_key).normal(0., .25, 64)
    stream = key("dev", ix, ("S", proof.STREAM))
    fingerprints = [proof.philox(stream, 0, arm, 0, 0) for arm in (0, 1)]
    require(fingerprints[0] != fingerprints[1] and s.n <= 65536, "arm addresses")
    info = dict(archive=ARCHIVES[ix], uniform_key=key("dev", ix, ("S", 0)), net_key=net_key,
                stream=stream, domain=proof.STREAM, example_blocks=fingerprints,
                inventory=inventory(x, history))
    return (s, tape, x, net), info, ids, history, frames


def initial_frames(uniform, archive):
    # The archived final frame continues into another decision. The meter settles it.
    equal({"frames":uniform[:-1]}, {"frames":archive[:-1]}, "H6 initial deployment")
    equal({"pre":uniform[-1, [0, 4, 18]]}, {"pre":archive[-1, [0, 4, 18]]}, "H6 cutoff")


def validate(result, inv, history, x):
    row, a = result["row"], result["ledger"]
    equal(a, dict(history=history), "incoming requests")
    require(row["requests"] == inv["requests"] and row["decisions"] == inv["events"] and
            row["free"] == inv["free"] and not a["pins"][-1].any() and not a["residual"][-1].any()
            and a["frames"][-1, 23] == 0 and np.all(a["x"] == x) and a["hist"].sum() == inv["requests"],
            "deployment, stage count or settlement")
    np.testing.assert_array_equal(a["pairs"][:, :, 0].sum(1), inv["events_per_stage"])
    require(not a["pairs"][:, :, 0][x == 0].any(), "execution outside deployed set")
    np.testing.assert_allclose([a["frames"][:, 2].sum(), a["frames"][:, 3].sum(),
                                a["exposure"].sum(), a["frames"][-1, 21], a["frames"][-1, 22]],
                               row["total"], rtol=2.e-8, atol=1.e-7)
    stats = result["score"]
    if stats is None:
        return
    require(all(stats[k] == inv[k] for k in ("events", "free", "scored_candidates", "max_candidates"))
            and stats["trace_rows"] == 0 and not result["trace"].size
            and 0 <= stats["drain_free"] <= min(inv["free"], stats["drain_events"])
            and stats["drain_events"] <= min(inv["events"], np.bincount(BUS).max()*row["drain"])
            and 0 < stats["fixed_bytes"] <= 4096
            and 0 < stats["candidate_bytes"] <= 2*int(inv["copies_per_stage"].max())*16*8,
            "score inventory, drain or retained trace")
    require(stats["max_probability_error"] < 1.e-12 and stats["min_selected_logp"] <= 0.
            and stats["sum_logp"] <= 0. and math.exp(-stats["max_gap"])/inv["max_candidates"] > 0.
            and np.isfinite(stats["gradient"]).all() and np.isfinite(stats["score"]).all(),
            "non-finite or invalid categorical score")


def static_check(net, work, x, counts, stats):
    """Independent grouped calculation when logits depend only on stage and node."""
    w = net.reshape(8, 8)
    require(not w[:, [0, 2, 3, 4, 5]].any(), "non-static control")
    feat = work/500.
    h = np.tanh(feat[..., None]*w[:, 1]+w[:, 6])
    logits = np.where(x, h@w[:, 7], -np.inf)
    logp = logits-np.logaddexp.reduce(logits, axis=1, keepdims=True)
    lp = float(np.sum(counts[x != 0]*logp[x != 0]))
    coeff = counts - counts.sum(1, keepdims=True)*np.exp(logp)
    dz = coeff[..., None]*(1-h*h)*w[:, 7]
    expected = np.stack(((dz*feat[..., None]).sum((0, 1)), dz.sum((0, 1)),
                         (coeff[..., None]*h).sum((0, 1))), axis=1)
    actual = stats["score"].reshape(8, 8)[:, [1, 6, 7]]
    require(np.isfinite(lp) and np.isfinite(expected).all(), "static probability")
    np.testing.assert_allclose(stats["sum_logp"], lp, rtol=2.e-10, atol=1.e-8)
    np.testing.assert_allclose(actual, expected, rtol=1.e-8, atol=1.e-7)
    return dict(logp=lp, abs_logp_error=abs(lp-stats["sum_logp"]),
                max_score_error=float(np.abs(actual-expected).max()), audited_parameters=24)


def run_one(engine, data, mode, block=STEP):
    require(mode in MODES, "unknown mode")
    if mode == "uniform":
        physical, row, stats, trace, timer = proof.ref.measure(engine, data, mode, block=block)
        return dict(ledger=physical, row=row, score=stats, trace=trace, timer=timer, ties=None)
    return proof.measure(engine, data, mode[:-1], int(mode[-1]), block=block, capture=False)


def match(race, scored):
    require(set(race["ledger"]) == set(scored["ledger"]), "physical fields")
    proof.same(race, scored)
    require(race["ties"] == scored["ties"], "changed ties")


def split_check(whole, parts):
    """Repeatedly installing the identical matrix may not reset score, drain or request keys."""
    a, b = whole["ledger"], parts["ledger"]
    equal(parts["score"], whole["score"], "stream score under segmentation")
    equal(b, {k:a[k] for k in ("history", "frames", "hist")}, "segmented physical stream")
    for field in ("pins", "cached", "digest", "residual"):
        equal({field:b[field][-1]}, {field:a[field][-1]}, "final physical state")
    for field in ("resources", "pairs"):
        np.testing.assert_allclose(b[field], a[field], rtol=1.e-9, atol=1.e-7)
    np.testing.assert_allclose(b["exposure"].sum(0), a["exposure"].sum(0), rtol=1.e-9, atol=1.e-7)
    require(whole["ties"] == parts["ties"], "segmentation tie count")


def rates(records):
    """Cumulative denominators across repeated deterministic passes. Keep negative deltas."""
    require(len(records) % len(MODES) == 0, "incomplete timing panel")
    table = {}
    for mode in MODES:
        selected = [r for r in records if r["mode"] == mode]
        require(selected and len(selected) == len(records)//len(MODES), "incomplete timing panel")
        z = {field:sum(r[field] for r in selected) for field in
             ("wall_ns", "cpu_ns", "requests", "events", "free", "scored_candidates")}
        table[mode] = dict(**z, wall_ns_per_request=z["wall_ns"]/z["requests"],
                           wall_ns_per_stage=z["wall_ns"]/z["events"], repeats=len(selected))
    for arm in range(2):
        a, b = table[f"race{arm}"], table[f"scored{arm}"]
        require(all(a[k] == b[k] == table["uniform"][k] for k in ("requests", "events", "free"))
                and a["scored_candidates"] == b["scored_candidates"] > 0
                and not table["uniform"]["scored_candidates"], "workload mismatch")
        delta = b["wall_ns"]-a["wall_ns"]
        table[f"extra{arm}"] = dict(wall_ns=delta, cpu_ns=b["cpu_ns"]-a["cpu_ns"],
            wall_ns_per_free=delta/a["free"], wall_ns_per_candidate=delta/a["scored_candidates"])
    return table


def case(engine, ix, folder):
    data, info, path, history, frames = source(ix)
    s, tape, x, net = data
    inv = info["inventory"]
    first = {}
    records = []
    for r, offset in enumerate(ROTATIONS):
        for order, mode in enumerate(MODES[offset:]+MODES[:offset]):
            before = proof.ref.memory()
            result = run_one(engine, data, mode)
            after = proof.ref.memory()
            validate(result, inv, history, x)
            if mode not in first:
                first[mode] = result
            else:
                match(first[mode], result)
                if mode.startswith("scored"):
                    equal(first[mode]["score"], result["score"], "repeated score")
            records.append(dict(ix=ix, rotation=r, order=order, mode=mode,
                                wall_ns=result["timer"]["wall_ns"], cpu_ns=result["timer"]["cpu_ns"],
                                requests=inv["requests"], events=inv["events"], free=inv["free"],
                                scored_candidates=0 if mode == "uniform" else inv["scored_candidates"],
                                process_before=before, process_after=after))
    initial_frames(first["uniform"]["ledger"]["frames"], frames)
    require(len({p["row"]["hash"] for p in first.values()}) == 1, "changed external stream")
    arrays = dict(cdf=tape[0], capacity=tape[1], X=x, path=path, network=net, work=s.work)
    for arm in range(2):
        race, scored = first[f"race{arm}"], first[f"scored{arm}"]
        match(race, scored)
        split = run_one(engine, data, f"scored{arm}", block=1)
        validate(split, inv, history, x)
        split_check(scored, split)
        arrays[f"split{arm}_exposure"] = split["ledger"]["exposure"]
    delta = first["race0"]["ledger"]["pairs"][:, :, 0]-first["race1"]["ledger"]["pairs"][:, :, 0]
    changed = int(np.abs(delta).sum()/2)
    require(changed > 0, "arms lack a distinguishable effect on routed counts")
    for mode, result in first.items():
        arrays.update({mode+"_"+k:v for k,v in result["ledger"].items()})

    # Untimed controls. Aggregate node counts supply exact grouped log likelihood when
    # logits have no dependence on queue state, request size, current rate or position.
    static = net.copy()
    static.reshape(8, 8)[:, [0, 2, 3, 4, 5]] = 0.
    checks = {}
    for name, theta in (("zero", np.zeros_like(net)), ("static", static)):
        result = run_one(engine, (s, tape, x, theta), "scored0")
        validate(result, inv, history, x)
        require(result["row"]["hash"] == first["uniform"]["row"]["hash"], "control arrivals")
        score = result["score"]
        counts = result["ledger"]["pairs"][:, :, 0]
        verified = static_check(theta, s.work, x, counts, score)
        if name == "zero":
            np.testing.assert_allclose(score["sum_logp"], inv["zero_logp"], rtol=2.e-10, atol=1.e-8)
            require(not score["score"].any() and not score["gradient"].any(), "zero network score")
        arrays[name+"_network"] = theta
        arrays[name+"_counts"] = counts
        checks[name] = dict(row=result["row"], score=score, verification=verified)
    with (folder/f"{ix}.npz").open("xb") as f:
        np.savez_compressed(f, **arrays)
    metrics = {}
    for mode, result in first.items():
        stats = result["score"]
        metrics[mode] = dict(row=result["row"], score=stats, ties=result["ties"],
                             seconds_after_cutoff=result["row"]["elapsed_physical"]-900.*STEP,
                             score_bytes=None if stats is None else stats["fixed_bytes"]+stats["candidate_bytes"])
    report = dict(system=ix, **info, results=metrics, controls=checks, timings=records,
                  minimum_changed_events=changed, rates=rates(records),
                  hypothetical_free_score_bytes=inv["free"]*64*8,
                  max_trace_rows=0, split_frames=STEP)
    write(folder/f"{ix}.json", report)
    print(ix, inv["requests"], inv["events"], inv["free"], inv["scored_candidates"], changed, flush=True)
    return report


def scripts():
    modules = [Path(__file__), Path(proof.__file__), Path(proof.ref.__file__),
               ROOT/"research/REBUILD192/s_entropy.py", ROOT/"training/deployment.py",
               ROOT/"tests/test_eventmeter192.py", ROOT/"research/REBUILD192/EVENTMETER.md",
               BASE/"run.json", BASE/"sources.json"]
    return {p.relative_to(ROOT).as_posix():sha(p) for p in modules}


def main(argv):
    cli = argparse.ArgumentParser(allow_abbrev=False)
    cli.add_argument("--run", required=True)
    args = cli.parse_args(argv)
    require(args.run.isidentifier() and args.run.startswith("eventmeter_"), "fresh eventmeter run")
    started = time.perf_counter()
    with proof.single_core() as affinity:
        require(sha(BASE/"run.json") == META and read(BASE/"sources.json") == {LABEL:WEIGHTS},
                "not the frozen H6 dev panel")
        standard, info = proof.ref.original()
        require(sha(standard) == LIBRARY, "wrong production binary")
        folder = start(args)
        meta = read(BASE/"run.json")
        run = read(folder/"run.json")
        require(meta["dll"] == run["dll"] and
                all(run["hashes"].get(k) == v for k, v in meta["hashes"].items()), "source drift")
        snapshot = scripts()
        engine, binary, provenance = isolated(folder, standard, info)
        write(folder/"sources.json", dict(native=provenance, affinity=affinity, h6=meta["revision"],
                                          scripts=snapshot, archives=ARCHIVES, standard=LIBRARY))
        ready = time.perf_counter()
        rows = [case(engine, ix, folder) for ix in ARCHIVES]
        require(snapshot == scripts() and sha(binary) == provenance["build"]["sha256"]
                and sha(standard) == LIBRARY and all(provenance["build"]["inputs"][k] == v
                    for k, v in proof.inputs().items()), "changed source or binary")
        timing = [t for r in rows for t in r["timings"]]
        result = dict(systems=list(ARCHIVES), independent={k:sum(r["inventory"][k] for r in rows)
                      for k in ("requests", "events", "forced", "free", "scored_candidates")},
                      timed_passes=len(timing), untimed_passes=4*len(rows), rates=rates(timing),
                      setup_s=ready-started, measured_and_checked_s=time.perf_counter()-ready,
                      process=proof.ref.memory(),
                      archive_sha256={p.name:sha(p) for p in folder.iterdir() if p.is_file()},
                      limits=["Two selected H6 initial deployments only. No training or random network panel.",
                              "Race and scored use identical random words within each arm. Uniform paths may differ.",
                              "No per-event tape. Score memory excludes race scratch, queues and the rest of the process.",
                              "Grouped likelihood checks use zero and static controls. Dynamic decisions are not replayed individually."])
        write(folder/"summary.json", result)
