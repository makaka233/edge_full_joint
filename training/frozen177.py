"""Paired frozen-policy measurement in the live REBUILD177 simulator."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import time

import numpy as np
import torch

from agents.actor177 import Actor177
from training.bridge177 import ROOT, Stream, build


def _run(name):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name) or name.endswith("."):
        raise ValueError("invalid run name")
    path = ROOT / name
    if path.resolve().parent != ROOT.resolve():
        raise ValueError("run must be a direct child of REBUILD177")
    return path


def _write(path, value):
    with path.open("x", encoding="utf8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)


def _seed(seed, i):
    return int(np.random.SeedSequence([177, seed, i]).generate_state(1)[0])


def _trial(directory, dll, actor, variant, seed, periods, deadline):
    start = time.perf_counter()
    name = f"{variant}_{seed}"
    journal = directory / (name + ".jsonl")
    trial = dict(variant=variant, seed=seed, log=journal.name, complete=False,
                 periods=0, request_s=0., cpu_s=0., wire_s=0., access_s=0.,
                 tail_s=0., peak_pending=0, peak_assigned=0, arrived=0,
                 peak_cpu_busy=0., peak_wire_busy=0., max_boundary_cost_s=0.)
    if start >= deadline:
        return dict(trial, seconds=0., reason="budget_before_start", log=None)
    with Stream(dll, seed, periods) as env, journal.open("x", encoding="utf8") as events:
        for i in range(periods):
            tick = time.perf_counter()
            if tick >= deadline:
                break
            s = env.observe()
            draw = _seed(seed, i)
            with torch.no_grad():
                action = actor.path(s, draw, pairs=0)
            x = action["x"][0]
            r = env.step(x)
            if bool(r["done"]) != (i == periods-1):
                raise RuntimeError("frozen trajectory stopped on the wrong boundary")
            # Includes work in transit, counted once at its destination CPU.
            # The last nominal boundary precedes the scored cohort's settlement.
            assigned = (s["carry"][:, :32, 0] + s["carry"][:, :32, 2]
                        + r["od"].sum(1) - r["completed_stage"])
            if (assigned < 0).any() or assigned.sum() > r["boundary_pending"]:
                raise RuntimeError("invalid assignment inventory")
            d = r["dwell"]
            busy = r["served"].sum(0) / 7200.
            frame = directory / f"{name}_{i:04d}.npz"
            with frame.open("xb") as f:
                np.savez_compressed(
                    f, x=x, ids=action["ids"][0], order=action["order"],
                    logp=action["lp"][0].numpy(), entropy=action["entropy"][0].numpy(),
                    legal_count=action["legal_count"][0], carry_before=s["carry"],
                    assigned_end=assigned, draw=draw,
                    fingerprint=np.asarray(env.fingerprint(), np.uint64),
                    **{key: r[key] for key in ("dwell", "boundary_dwell", "served",
                                                "feedback", "completed_stage", "od")})
            record = dict(
                index=i, trace=frame.name, draw=draw, replicas=int(x.sum()),
                logp=float(action["lp"][0].double().sum()), fingerprint=env.fingerprint()[0],
                arrived=int(r["arrived"]), completed=int(r["completed"]),
                pending=int(r["pending"]), boundary_pending=int(r["boundary_pending"]),
                max_assigned=int(assigned.max()), stage_unfinished=assigned.sum(1).astype(int).tolist(),
                cpu_busy=float(busy[:32].max()), wire_busy=float(busy[32:].max()),
                request_s=float(r["cost"]), cpu_s=float(d[:704].sum()),
                wire_s=float(d[704:2992].sum()), access_s=float(d[2992:].sum()),
                tail_s=float(r["tail"]), seconds=time.perf_counter()-tick,
                settled=bool(r["done"]))
            events.write(json.dumps(record, allow_nan=False)+"\n")
            events.flush()
            for field in ("request_s", "cpu_s", "wire_s", "access_s", "tail_s"):
                trial[field] += record[field]
            trial.update(periods=i+1, arrived=record["arrived"], completed=record["completed"],
                         fingerprint=record["fingerprint"], pending=record["pending"],
                         boundary_pending=record["boundary_pending"])
            for field, key in (("pending", "boundary_pending"), ("assigned", "max_assigned"),
                               ("cpu_busy", "cpu_busy"), ("wire_busy", "wire_busy")):
                trial["peak_"+field] = max(trial["peak_"+field], record[key])
            trial["max_boundary_cost_s"] = max(trial["max_boundary_cost_s"],
                                                record["request_s"]-record["tail_s"])
            if r["done"]:
                if not r["arrived"] or r["completed"] != r["arrived"] or r["pending"]:
                    raise RuntimeError("incomplete cohort")
                trial.update(complete=True, mean_s=trial["request_s"]/trial["arrived"])
    if not trial["complete"]:
        trial["reason"] = "budget_at_boundary"
    trial["seconds"] = time.perf_counter()-start
    return trial


def _binomial_upper(k, n):
    # One Clopper-Pearson endpoint via inversion of P(X <= k), alpha=0.05.
    if k == n:
        return 1.
    lo, hi = 0., 1.
    for _ in range(54):
        p = (lo + hi) * .5
        cdf = sum(math.comb(n, j)*p**j*(1-p)**(n-j) for j in range(k+1))
        if cdf > .025:
            lo = p
        else:
            hi = p
    return hi


def summarize(episodes):
    # No pooled comparison when only a subset of the scheduled seeds finished.
    complete = bool(episodes) and all(e["complete"] for e in episodes)
    summary = dict(complete=complete, episodes=episodes, aggregate={}, paired=None)
    if not complete:
        return summary
    sides = {}
    for e in episodes:
        sides.setdefault(e["variant"], {})[e["seed"]] = e
    for variant, series in sides.items():
        totals = {key: sum(e[key] for e in series.values())
                  for key in ("arrived", "request_s", "tail_s", "cpu_s", "wire_s", "access_s")}
        totals["mean_s"] = totals["request_s"]/totals["arrived"]
        totals["peak_pending"] = max(e["peak_pending"] for e in series.values())
        summary["aggregate"][variant] = totals
    if len(sides) == 2:
        if sides["trained"].keys() != sides["initial"].keys():
            raise RuntimeError("unmatched seeds")
        deltas = []
        for seed, initial in sides["initial"].items():
            trained = sides["trained"][seed]
            if any(initial[k] != trained[k] for k in ("fingerprint", "arrived", "periods")):
                raise RuntimeError("different scored request streams")
            deltas.append(dict(seed=seed, initial_s=initial["mean_s"],
                               trained_s=trained["mean_s"],
                               delta_s=trained["mean_s"]-initial["mean_s"]))
        wins = sum(d["delta_s"] < 0 for d in deltas)
        losses = sum(d["delta_s"] > 0 for d in deltas)
        n = wins + losses
        interval = [1.-_binomial_upper(losses, n), _binomial_upper(wins, n)] if n else None
        summary["paired"] = dict(
            scenarios=deltas, wins=wins, losses=losses, ties=len(deltas)-n,
            win_probability_95=interval,
            scope="Exact binomial interval conditional on non-ties and independent scenarios. "
                  "One training seed, no estimate of between-training variability.")
    return summary


def evaluate(args):
    start = time.perf_counter()
    seeds = list(map(int, args.seeds))
    if (not seeds or len(set(seeds)) != len(seeds) or min(seeds) < 0 or
            args.periods < 1 or args.threads < 1 or args.workers < 1 or
            not math.isfinite(args.seconds) or args.seconds <= 0 or args.step < 0):
        raise ValueError("invalid frozen evaluation configuration")
    directory, source = _run(args.run), _run(args.source)
    names = {"initial": "init.pt", "trained": f"step_{args.step:04d}.pt"}
    variants = list(names) if args.variant == "both" else [args.variant]
    files = {v: source/names[v] for v in variants}
    for path in files.values():
        if not path.is_file() or path.resolve().parent != source.resolve():
            raise FileNotFoundError(path)
    directory.mkdir(parents=True, exist_ok=False)
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    torch.set_num_threads(args.threads)
    dll = build()
    actors, checkpoints = {}, {}
    for v, path in files.items():
        actor = Actor177()
        actor.load_state_dict(torch.load(path, map_location="cpu", weights_only=False)["actor"])
        actors[v] = actor.eval().requires_grad_(False)
        checkpoints[v] = dict(file=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    _write(directory/"run.json", dict(
        commit=sha, source=args.source, step=args.step, checkpoints=checkpoints,
        native=Path(dll).name, seeds=seeds, periods=args.periods,
        workers=args.workers, threads=args.threads, seconds=args.seconds,
        seed_formula="numpy.SeedSequence([177, scene_seed, zero_based_index]).generate_state(1)[0]"))
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(_trial, directory, dll, actors[v], v, seed, args.periods,
                            start + args.seconds) for seed in seeds for v in variants]
        episodes = [job.result() for job in jobs]
    result = summarize(episodes)
    result["seconds"] = time.perf_counter() - start
    result["overrun_s"] = max(result["seconds"] - args.seconds, 0.)
    _write(directory/"summary.json", result)
    print(json.dumps({k: v for k, v in result.items() if k != "episodes"}, allow_nan=False),
          flush=True)
    return result
