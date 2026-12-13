"""Finite city integration gate. Only reachable through the existing env-d entry."""
import json
import os
from pathlib import Path
import subprocess
import time
import traceback

import numpy as np
import torch

from ..configuration import audit, digest
from ..paths import PROJECT, RESULTS
from .city_value import tape
from .environment_b import dump
from .environment_b_build import compile_probe
from .environment_b_pair import H, require
from .prototype_build import certify
from .urban_demand import UrbanDemand
from .urban_dst_native import Engine, bind_live, weights
from .urban_dst_policy import CUT, DAY, KEYS, N, Policy, counts_of, restore_cut, save_cut, sha
from .urban_dst_probes import probes
from .urban_dst_review import review_run
from .urban_graph_audit import identity
from .urban_profile import city_profile

ROUND = "URBAN_DST_LOOP_20261213"


def _identity():
    meta = identity()
    del meta["new_physical_gs"], meta["optimizer_steps"]
    files = list(Path(__file__).parent.glob("urban_dst_*.py"))
    files += [Path(__file__).with_name(n+".py") for n in (
        "city_value", "urban_demand", "urban_profile", "prototype_city",
        "environment_b_design", "prototype_build", "environment_b_build")]
    files += [PROJECT/"edge_d/urban_temporal.py", PROJECT/"edge_s/native7200.py",
              PROJECT/"research"/ROUND/"PROTOCOL.md"]
    return dict(meta, experiment=ROUND, keys=KEYS, day=DAY, planned=N, restore_from=CUT,
                modules={f.relative_to(PROJECT).as_posix(): digest(f) for f in files})


def causality(city):
    """An isolated interface fixture. Replace the suffix outside the observation boundary."""
    hw = city["hardware"]
    demand = UrbanDemand(city, KEYS["demand"])
    seen = demand.requests(DAY*12)
    other = UrbanDemand(city, KEYS["placebo"])
    future = [demand.requests(DAY*12+1), other.requests(DAY*12+1)]
    require(sha(future[0]) != sha(future[1]), "Unchanged intervention")
    checks = []
    for suffix in future:
        stream = np.concatenate((seen, suffix))
        prefix = stream[stream["seconds"] < (DAY*12+1)*H]
        p = Policy()
        p.act(hw, 0)
        p.counts = counts_of(prefix)[None]
        p.util = np.zeros((1, 168))  # deliberately synthetic fixture, never passed to training
        checks.append(p.act(hw, 1))
    require(checks[0] == checks[1], "Future affected policy")
    return dict(status="PASS", prefix_sha=sha(seen), alternate_futures=list(map(sha, future)),
                synthetic_utilization=True, common_decision=checks[0])


def _window(out, policy, engine, data, hw, t):
    rows, offsets, rates, _ = data
    final = t == N-1
    lo, hi = offsets[t:t+2]
    state, old = engine.observe()
    if t:
        np.testing.assert_array_equal(old, policy.installed[-1])
        np.testing.assert_array_equal(state, policy.states[-1])
    decision = policy.act(hw, t)
    dump(out/f"decision_{t}.json", decision)
    engine.install(policy.installed[-1], weights(policy.s), t, policy.s.version,
                   epsilon=.2, seed=0 if t else KEYS["s_native"])
    engine.rates(rates[t])
    # Requests are exposed to the engine only after deployment. No prefilled future events.
    engine.advance(rows[lo:hi], (t+1)*H)
    work, cap = engine.verify()
    after, mask = engine.observe()
    np.testing.assert_array_equal(mask, policy.installed[-1])
    util = (after[:, 4]-state[:, 4])/(after[:, 0]*H)
    require(np.all((util >= -1e-9) & (util <= 1+1e-9)), "Utilization bounds")
    policy.states.append(after)
    policy.counts = np.concatenate([policy.counts, counts_of(rows[lo:hi])[None]])
    policy.util = np.vstack([policy.util, util])
    active = engine.active()
    require(active == np.count_nonzero(engine.ends[:hi] == 0), "Physical active mismatch")
    policy.learn_s(engine, t, out)
    receipt = policy.receipts[-1]
    receipt.update(active=active, work_error=work, capacity_error=cap, resources=sha(after))
    stop = hi
    if final:
        stop = len(rows)
        engine.advance(rows[hi:], N*H+1.50001)
        receipt["tail_errors"] = list(engine.verify())
        _, tail = engine.drain_samples24()
        receipt["tail_excluded"] = tail
        np.save(out/"tail_samples.npy", engine.drained, allow_pickle=False)
    payment = policy.book.pay(t, rows["t"][:stop], engine.ends[:stop], decision["holding"],
                              decision["switch"], final)
    require(payment["pending"]+payment["tail_pending"] == engine.active(), "Payment count mismatch")
    policy.payments.append(payment)
    dump(out/f"step_{t}.json", dict(payment=payment, s=receipt))
    print(out.name, t+1, decision["command"], "offered/installed", decision["proposed"],
          decision["replicas"], "active", active, "paid", payment["reward"], flush=True)
    if t == N-2:
        policy.update(hw)
        dump(out/"update.json", policy.batch)


def _close(out, policy, engine):
    cohorts = policy.book.cohorts()
    scores = []
    for t, row in enumerate(cohorts):
        n, done, expired, pending, penalty = engine.score(t)
        require((n, done, expired, pending) == (row["arrived"], row["completed"], row["timeouts"], 0)
                and abs(1000*penalty-row["penalized_ms"]) <= 1e-5, "C++ score mismatch")
        scores.append([n, done, expired, pending, penalty])
    for k in ("ends", "nodes", "ticks"):
        np.save(out/(k+".npy"), getattr(engine, k), allow_pickle=False)
    np.savez(out/"matrices.npz", candidate=policy.candidates, installed=policy.installed,
             mean=policy.means, latent=policy.latents, counts=policy.counts, utilization=policy.util,
             resources=policy.states)
    counters = engine.stage_counters()
    dispatched = engine.lib.fast_decisions(engine.handle)
    require(dispatched == np.count_nonzero(engine.nodes)
            == counters["observed"]+engine.lib.fast_pending_stages(engine.handle), "Stage conservation")
    for name, obj in (("decisions", policy.decisions), ("cohorts", cohorts),
                      ("payments", policy.payments), ("scheduler", policy.receipts)):
        dump(out/(name+".json"), obj)
    closes = dict(native_scores=scores, identity=policy.identity(), counters=counters,
                  dispatches_with_tail=dispatched, resources=sha(engine.observe()[0]),
                  active=engine.active())
    dump(out/"close.json", closes)
    return closes


def _same(out, again):
    """Require identical post-cut optimizers, RNGs, parameters, samples and every event receipt."""
    files = ["decisions.json", "cohorts.json", "scheduler.json", "payments.json", "update.json",
             "close.json", "nodes.npy", "ends.npy", "ticks.npy", "tail_samples.npy"]
    files.extend(f"samples_{t}.npy" for t in range(CUT, N))
    for name in files:
        require(digest(out/name) == digest(again/name), "Replay mismatch: "+name)
    with np.load(out/"matrices.npz", allow_pickle=False) as a, np.load(
            again/"matrices.npz", allow_pickle=False) as b:
        require(a.files == b.files, "Missing matrix evidence")
        for name in a.files:
            np.testing.assert_array_equal(a[name], b[name])
        hashes = {name: sha(a[name]) for name in a.files}
    return dict(files={name: digest(out/name) for name in files}, arrays=hashes, status="PASS")


def _exercise(out, lib, city):
    hw = city["hardware"]
    data = tape(city, DAY, KEYS["demand"], N, out, demand=UrbanDemand)
    rows, offsets, _, stamp = data
    folder = out/"cut8"
    again = out/"resumed"
    again.mkdir()
    p = Policy()
    dump(out/"initial.json", p.identity())
    with Engine(lib, len(rows)) as e:
        for t in range(N):
            _window(out, p, e, data, hw, t)
            if t+1 == CUT:
                seal = save_cut(folder, p, e, int(offsets[CUT]), stamp)
                dump(out/"cut.json", seal)
        _close(out, p, e)
    del p
    check = review_run(out)
    dump(out/"primary.json", check)
    require(sha(rows) == stamp, "Mutated requests")
    with Engine(lib, len(rows)) as e:
        restored = restore_cut(folder, e, stamp, seal)
        for t in range(CUT, N):
            _window(again, restored, e, data, hw, t)
        _close(again, restored, e)
    replay = _same(out, again)
    dump(out/"replay.json", replay)
    return dict(primary=check, replay=replay["status"], physical_gs=N+N-CUT,
                replay_target_requests=int(offsets[N]-offsets[CUT]),
                replay_inputs_including_tail=int(len(rows)-offsets[CUT]),
                replay_active_at_cut=restored.receipts[CUT-1]["active"])


def execute(out, mode, review=None):
    start = time.perf_counter()
    require(out.is_relative_to((RESULTS/ROUND).resolve()) and out != (RESULTS/ROUND).resolve(),
            "Use a fresh run directory under runs/results/"+ROUND)
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    try:
        dump(out/"identity.json", _identity())
        if review is not None:
            root = review.resolve()
            check = review_run(root)
            require(check == json.loads((root/"primary.json").read_text())
                    and _same(root, root/"resumed") == json.loads((root/"replay.json").read_text()),
                    "Inconsistent sealed results")
            from .urban_dst_evidence import evidence
            evidence(root, out)
            dump(out/"verified.json", check)
            print("REVIEW PASS", check["arrived"], check["reward"])
            return
        require(mode in ("preflight", "probe", "run"), "Choose a registered mode")
        cfg = audit()
        require(cfg["status"] == "PASS", "Formal sources changed")
        city = city_profile()
        dump(out/"city.json", city)
        dump(out/"causality.json", causality(city))
        print("CAUSALITY PASS", flush=True)
        if mode == "preflight":
            return
        for name in ("GLOBAL", "LOCAL"):
            os.environ["ZIG_"+name+"_CACHE_DIR"] = str(out.parent/("zig_"+name.lower()))
        build = out/"build"
        hw = city["hardware"]
        lib, delay = compile_probe(build, hw, cfg["effective_configuration"],
                                   transfer=True, prototype=True, urban_loop=True)
        certify(lib, delay, hw, build)
        bind_live(lib)
        dump(out/"boundary.json", probes(lib, hw, weights(Policy().s)))
        print("BOUNDARY PASS", flush=True)
        if mode == "probe":
            return
        result = _exercise(out, lib, city)
        dump(out/"receipt.json", dict(**result, seconds=time.perf_counter()-start))
        print("PASS", result["physical_gs"], result["primary"]["arrived"], flush=True)
    except Exception:
        dump(out/"failure.json", dict(traceback=traceback.format_exc(), seconds=time.perf_counter()-start))
        raise
