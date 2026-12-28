"""Frozen REBUILD180 evaluations with paired requests and natural settlement."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import math
from pathlib import Path
import re
import struct
import subprocess
from time import monotonic

import numpy as np
import torch

from simulation.agentd175_env import build_engine
from training.assess178 import _check_action, _draw
from training.flow179 import World


def _directory(root, name):
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name):
        raise ValueError("Expected a run name without path separators")
    path = root / name
    if name.endswith(".") or path.resolve().parent != root.resolve():
        raise ValueError("Invalid run location")
    return path


def _publish(path, data):
    # Readers must never mistake a truncated JSON document for a final result.
    tmp = path.with_suffix(".tmp")
    with tmp.open("x", encoding="utf8") as out:
        json.dump(data, out, allow_nan=False, indent=2)
    tmp.rename(path)


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _frozen(path, reference, temp):
    if reference:
        from training.assess178 import _policy
        net = _policy(path)
        if not net.route:
            raise ValueError("Expected REBUILD178-B")
        if temp is not None:
            n = round((1 - temp) * 90)
            if not 0 <= n <= 72 or not math.isclose(1 - n / 90, temp):
                raise ValueError("Requested temperature cannot be represented by 178-B")
            net.anneal.fill_(n)
        effective = 1. - .8 * min(int(net.anneal) / 72., 1.)
    else:
        from agents.policy180 import load_actor
        net = load_actor(path)
        if temp is not None:
            net.set_temperature(temp)
        effective = float(net.temperature)
    if not math.isfinite(effective) or effective <= 0:
        raise ValueError("Invalid checkpoint temperature")
    return net.eval().requires_grad_(False), effective


@torch.no_grad()
def _flow(directory, dll, model, step, seed, periods, ablate):
    started = monotonic()
    actor, temperature = model
    log = directory / f"step_{step:04d}_seed_{seed}.jsonl"
    digest = hashlib.sha256()
    total = dict(request_s=0., cpu_s=0., wire_s=0., access_s=0., tail_s=0., inference_s=0.)
    previous = None
    peak = severe = replicas = 0
    with World(dll, seed, periods) as env, log.open("x", encoding="utf8") as out:
        for j in range(periods):
            state = env.observe()
            if ablate == "history":
                # The native observation is newest-first. Keep the newest bin and its mask.
                state["history"][1:] = 0
                state["valid"][1:] = False
            draw = _draw(seed, j)
            t0 = monotonic()
            action = actor.draw(state, draw, None if ablate == "memory" else previous)
            inference_s = monotonic() - t0
            _check_action(action)
            x = action["x"]
            previous = y = env.step(x)
            if bool(y["done"]) != (j == periods - 1):
                raise RuntimeError("Unexpected settlement boundary")
            arrived, completed = int(y["arrived"]), int(y["completed"])
            fp = int(env.fingerprint()[0])
            digest.update(struct.pack("<QQQQ", j, draw, arrived, fp))
            area = y["dwell"]
            pending = int(y["boundary_pending"])
            peak = max(peak, pending)
            severe += int(pending > 10000)
            replicas += int(x.sum())
            row = dict(index=j, draw=draw, input_hash=fp, arrived=arrived, completed=completed,
                       boundary_pending=pending, pending=int(y["pending"]), settled=bool(y["done"]),
                       request_s=float(y["cost"]), tail_s=float(y["tail"]), cpu_s=float(area[:704].sum()),
                       wire_s=float(area[704:2992].sum()), access_s=float(area[2992:].sum()),
                       inference_s=inference_s, replicas=int(x.sum()), copies=x.sum(1).tolist(),
                       x_hex=np.packbits(x, bitorder="big").tobytes().hex(),
                       logz=float(action["logz"]), conditional_logp=float(np.sum(action["logp"])))
            for key in total:
                total[key] += row[key]
            out.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
            out.flush()
    if arrived <= 0 or arrived != completed or y["pending"] or not y["done"]:
        raise RuntimeError("Incomplete cohort")
    for actual in (y["delay"], total["cpu_s"] + total["wire_s"] + total["access_s"]):
        if not math.isclose(total["request_s"], actual, rel_tol=2e-8, abs_tol=1e-5):
            raise RuntimeError("Inconsistent settled request-seconds")
    return dict(step=step, seed=seed, periods=periods, log=log.name, log_sha256=_digest(log),
                temperature=temperature, arrived=arrived, completed=completed, pending=0,
                mean_s=total["request_s"] / arrived, peak_pending=peak, pending_10k=severe,
                mean_replicas=replicas / periods, input_digest=digest.hexdigest(), complete=True,
                seconds=monotonic() - started, **total)


def evaluate(args):
    from training.run180 import ROOT
    start = monotonic()
    steps, seeds = list(args.steps), list(args.seeds)
    if (not steps or not seeds or len(set(steps)) != len(steps) or len(set(seeds)) != len(seeds)
            or min(steps + seeds) < 0 or max(seeds) >= 2**64 or not 0 < args.periods < 2**31
            or args.workers < 1 or args.ablate not in ("none", "history", "memory")
            or (args.temp is not None and (not math.isfinite(args.temp) or args.temp <= 0))):
        raise ValueError("Invalid evaluation settings")
    reference = args.source == "178003"
    source = ROOT.parent / "REBUILD178" / "F_178003_b" if reference else _directory(ROOT, args.source)
    directory = _directory(ROOT, args.run)
    if directory.exists():
        raise FileExistsError(directory)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    weights, models = {}, {}
    for step in steps:
        path = source / f"step_{step:04d}.pt"
        if path.resolve().parent != source.resolve():
            raise ValueError("Invalid checkpoint location")
        weights[str(step)] = _digest(path)
        models[step] = _frozen(path, reference, args.temp)
    # Keep the exact native binary used in the frozen experiment when a later
    # simulator version is developed in the same checkout.
    frozen = ROOT / 'agentd179_6f073c000eb4315d.dll'
    if frozen.is_file():
        if _digest(frozen) != '307c89395f6bff83073a2c714a6b7cbca1975c0f82b0f7b2dbbc0ff6b8a3d630':
            raise RuntimeError('Frozen simulator checksum mismatch')
        dll = frozen
    else:
        dll = build_engine(output_dir=ROOT, study179=True)
    directory.mkdir(exist_ok=False)
    git = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[1],
                                  text=True).strip()
    params = dict(run=args.run, source=args.source, ablate=args.ablate, temp=args.temp,
                  periods=args.periods, steps=steps, seeds=seeds, workers=args.workers,
                  commit=git, weights=weights, dll_sha256=_digest(dll))
    _publish(directory / "run.json", dict(
        **params, draw="SeedSequence([178, seed, period]).generate_state(1)[0]",
        x_hex="np.unpackbits(np.frombuffer(bytes.fromhex(x_hex), dtype=np.uint8)).reshape(22,32)",
        input_digest_format="SHA256 of consecutive little-endian uint64 index,draw,arrived,input_hash"))
    flows, signatures = [], {}
    with (directory / "flows.jsonl").open("x", encoding="utf8") as log, \
            ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(_flow, directory, dll, models[step], step, seed, args.periods, args.ablate)
                   for seed in seeds for step in steps]
        for future in as_completed(futures):
            row = future.result()
            if signatures.setdefault(row["seed"], row["input_digest"]) != row["input_digest"]:
                raise RuntimeError("Unequal external request streams")
            flows.append(row)
            log.write(json.dumps(row, allow_nan=False) + "\n")
            log.flush()
            print(json.dumps(row, allow_nan=False), flush=True)
    flows.sort(key=lambda f: (f["step"], f["seed"]))
    aggregate = {}
    for step in steps:
        panel = [row for row in flows if row["step"] == step]
        if sorted(row["seed"] for row in panel) != sorted(seeds):
            raise RuntimeError("Incomplete scenario panel")
        totals = {k: sum(row[k] for row in panel) for k in (
            "arrived", "completed", "request_s", "cpu_s", "wire_s", "access_s", "tail_s", "pending_10k")}
        aggregate[str(step)] = dict(**totals, mean_s=totals["request_s"] / totals["arrived"],
                                    peak_pending=max(row["peak_pending"] for row in panel))
    summary = dict(**params, complete=True, seconds=monotonic() - start, flows=flows, aggregate=aggregate)
    _publish(directory / "summary.json", summary)
    return summary
