"""Frozen REBUILD188 panels with matched exogenous inputs and finite settlement."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import math
import re
from pathlib import Path
from time import monotonic, sleep

import numpy as np
import torch

from agents.policy188 import load
from training.assess178 import _check_action
from training.eval180 import _directory, _digest, _publish
from training.flow179 import quantiles
from simulation.catalog187 import table187
from training.flow187 import World, digest
from training.run188 import ROOT
from training.run178 import uniform_seed


def _state_hash(s):
    h = hashlib.sha256()
    for key in ("nodes", "stages", "alpha", "beta", "factor", "kernel", "hardware", "workers"):
        h.update(np.ascontiguousarray(s[key]).tobytes())
    return h.hexdigest()


def _decision(actor, state, previous, draw):
    started = monotonic()
    a = actor.draw(state, draw, previous)
    inference = monotonic() - started
    _check_action(a)
    start = monotonic()
    b = actor.draw(state, draw, previous, record=a)
    _check_action(b)
    for key in ("x", "actions", "z", "choices"):
        if not np.array_equal(a[key], b[key]):
            raise RuntimeError(f"frozen replay changed {key}")
    error = max(abs(float(a["logz"] - b["logz"])),
                float(np.max(np.abs(a["logp"] - b["logp"]))))
    if not math.isfinite(error) or error > 1.e-7:
        raise RuntimeError(f"frozen log probability replay error {error}")
    return a["x"], dict(inference_s=inference, replay_s=monotonic()-start,
                        replay=error, forced=bool(a["forced"]), logz=float(a["logz"]),
                        conditional_logp=float(np.sum(a["logp"])))


def _links(state, y):
    # Occupation comes from the ordinary 7200s interval. Residence includes
    # sharing slowdowns, so the worst congestion need not be on the busiest link.
    allocated = y["served"][:, 32:]
    residence = y["boundary_dwell"][704:2992].reshape(22, 104)
    info = {}
    for key, matrix in (("busy", allocated), ("dwell", residence)):
        total = matrix.sum(0)
        edge = int(total.argmax())
        shares = matrix[:, edge]
        info[key] = dict(link=edge, endpoints=state["links"][edge, :2].astype(int).tolist(),
                         seconds=float(total[edge]), stage=int(shares.argmax()) if total[edge] else None,
                         stage_s=shares.tolist())
    return info


@torch.no_grad()
def flow(folder, dll, actor, mode, seed, periods, fixed, table=None):
    started = monotonic()
    name = f"m{mode}_s{seed}.jsonl"
    inputs = hashlib.sha256()
    previous = locked = None
    total = np.zeros(3)
    stage_copies = np.zeros(22, dtype=np.int64)
    node_copies = np.zeros(32, dtype=np.int64)
    peak = severe = forced = decisions = 0
    delay = tail = inference = replay_time = max_error = 0.
    with World(dll, seed, periods, mode=mode, table=table) as env, (folder/name).open("x", encoding="utf8") as out:
        for j in range(periods):
            s = env.observe()
            frame = _state_hash(s)
            draw = uniform_seed(188, seed, j, 3)
            reused = locked is not None
            policy = {}
            if not reused:
                x, policy = _decision(actor, s, previous, draw)
                decisions += 1
                forced += int(policy["forced"])
                inference += policy["inference_s"]
                replay_time += policy["replay_s"]
                max_error = max(max_error, policy["replay"])
                if fixed and j == 3:
                    locked = x.copy()
            else:
                x = locked
            # World checks binary coverage, RAM, SSD, executed x, settlement
            # and the resource ledger. The audit never substitutes a matrix.
            previous = y = env.step(x)
            arrived, completed = int(y["arrived"]), int(y["completed"])
            pending = int(y["boundary_pending"])
            peak = max(peak, pending)
            severe += int(pending > 10000)
            fp = int(env.fingerprint()[0])
            inputs.update((f"{seed} {mode} {j} {draw} {fp} {arrived} {frame} "
                           f"{env.network_digest} {env.factor_digest}\n").encode())
            a = y["dwell"]
            cpu = a[:704].reshape(22, 32)
            wire = a[704:2992].reshape(22, 104)
            parts = np.array([cpu.sum(), wire.sum(), a[2992:].sum()])
            total += parts
            delay += float(y["cost"])
            tail += float(y["tail"])
            copies = x.sum(1, dtype=np.int64)
            hosts = x.sum(0, dtype=np.int64)
            stage_copies += copies
            node_copies += hosts
            row = dict(index=j, seed=seed, mode=mode, draw=draw, reused=reused,
                       arrived=arrived, completed=completed, pending=pending,
                       remaining=int(y["pending"]), done=bool(y["done"]), fingerprint=fp,
                       frame=frame, network=env.network_digest, factor=env.factor_digest,
                       cpu_capacity=float(s["nodes"][:, 0].sum()),
                       contract=s['contract'].tolist(),supply=y['supply'].tolist(),
                       throttled_s=y['throttled_s'].tolist(),rate_changes=y['rate_changes'].tolist(),
                       workers=s["workers"].tolist(), stage_kernel=s["kernel"].tolist(),
                       # Historical field names now denote extra residence due
                       # to sharing, including continuous nonzero service.
                       cpu_wait_s=float(y["queue"][:,:32].sum()),
                       wire_wait_s=float(y["queue"][:,32:].sum()), host_model=s["hardware"].tolist(),
                       selected_factor_sum=float((s["factor"]*x).sum()),
                       x_hex=np.packbits(x, bitorder="big").tobytes().hex(),
                       copies=copies.tolist(), node_copies=hosts.tolist(),
                       request_s=float(y["cost"]), parts=parts.tolist(), tail_s=float(y["tail"]),
                       cumulative_delay_s=float(y["delay"]), outstanding_age_s=float(y["age"]),
                       stage_cpu_s=cpu.sum(1).tolist(), stage_wire_s=wire.sum(1).tolist(),
                       node_cpu_s=cpu.sum(0).tolist(), links=_links(s, y), **policy)
            out.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
            out.flush()
        m = env.metrics()
        n = int(m["arrived"])
        if (not m["done"] or m["t"] != periods or m["pending"] or not n or n != m["completed"]
                or not all(math.isclose(z, m["delay"], rel_tol=2.e-8, abs_tol=1.e-5)
                           for z in (delay, total.sum()))):
            raise RuntimeError("incomplete settlement or inconsistent cost")
        q = env.latencies()
        hist = q.pop("histogram")
        if q["count"] != n:
            raise RuntimeError("latency population mismatch")
        summary = dict(mode=mode, seed=seed, periods=periods, n=n, completed=n,
                       request_s=float(m["delay"]), mean_s=float(m["delay"])/n, tail_s=tail,
                       peak=peak, severe=severe, parts=total.tolist(), mean_k=float(stage_copies.sum())/periods,
                       mean_stage_copies=(stage_copies/periods).tolist(),
                       mean_node_copies=(node_copies/periods).tolist(), inputs=inputs.hexdigest(),
                       network=env.network_digest, factor=env.factor_digest, path=name,
                       decisions=decisions, forced=forced, active=decisions-forced,
                       inference_s=inference, replay_s=replay_time, replay=max_error,
                       seconds=monotonic()-started, **q)
    return summary, hist


def _aggregate(group, histogram):
    n = sum(f["n"] for f in group)
    q = quantiles(histogram)
    if q["count"] != n:
        raise RuntimeError("pooled latency population mismatch")
    total = math.fsum(f["request_s"] for f in group)
    parts = np.array([f["parts"] for f in group]).sum(0)
    decisions = sum(f["decisions"] for f in group)
    forced = sum(f["forced"] for f in group)
    return dict(n=n, request_s=total, mean_s=total/n, peak=max(f["peak"] for f in group),
                severe=sum(f["severe"] for f in group), parts_ms=(1000*parts/n).tolist(),
                mean_k=float(np.mean([f["mean_k"] for f in group])),
                decisions=decisions, forced=forced, active=decisions-forced,
                replay=max(f["replay"] for f in group),
                inference_s=sum(f["inference_s"] for f in group),
                tail_s=math.fsum(f["tail_s"] for f in group), **q)


def _published_weight(source, step, original):
    if step == 0:
        return original["initial_sha256"]
    # An online watcher can discover an atomically published .pt just
    # before its SHA is appended to the ledger. Never load an unverified file.
    until = monotonic()+30.
    ledger = source/"updates.jsonl"
    while True:
        if ledger.exists():
            with ledger.open("rb") as f:
                for i, line in enumerate(f, 1):
                    if i == step and line.endswith(b"\n"):
                        row = json.loads(line)
                        if row["step"] != step or row["checkpoint"] != f"step_{step:04d}.pt":
                            raise ValueError("inconsistent checkpoint ledger")
                        return row["checkpoint_sha256"]
        if monotonic() > until:
            raise ValueError("missing checkpoint declaration")
        sleep(.2)


def evaluate(args, folder, dll, original):
    from training.run188 import provenance
    source = _directory(ROOT, args.source)
    path = source / f"step_{args.step:04d}.pt"
    if path.resolve().parent != source.resolve():
        raise ValueError("invalid checkpoint path")
    if not path.is_file():
        raise FileNotFoundError(path)
    weight = _published_weight(source, args.step, original)
    if _digest(path) != weight:
        raise ValueError("checkpoint checksum mismatch")
    meta = provenance(dll)
    for key in ("dll", "dll_sha256", "manifest_sha256", "native", "table_sha256"):
        if meta[key] != original[key]:
            raise ValueError("different training runtime: "+key)
    for name in ("agents/policy188.py", "agents/reach178.py",
                 "training/flow187.py", "simulation/catalog184.py", "simulation/catalog185.py", "simulation/catalog187.py", "simulation/edge184/operators.json"):
        if meta["sources"][name] != original["sources"][name]:
            raise ValueError("different training source: "+name)
    table = table187()
    if digest(table) != original["table_sha256"]:
        raise ValueError("operator table drift")
    actor = load(path, ablate=args.ablate)
    if actor.variant != original["config"]["variant"] or float(actor.temperature) != 1.:
        raise ValueError("checkpoint variant or temperature changed")
    if args.temp is not None and args.temp!=1.:
        raise ValueError('no temperature schedule')
    if _digest(path) != weight:
        raise RuntimeError("checkpoint changed while loading")
    report = dict(**meta, config=vars(args), weight=weight, training_version=original["version"],
                  temperature=float(actor.temperature), variant=actor.variant)
    folder.mkdir()
    _publish(folder/"run.json", report)
    t0 = monotonic()
    rows = []
    histograms = {mode: Counter() for mode in args.modes}
    with (folder/"flows.jsonl").open("x", encoding="utf8") as out, \
            ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(flow, folder, dll, actor, mode, seed, args.periods, args.fixed, table)
                for seed in args.seeds for mode in args.modes]
        for job in as_completed(jobs):
            result, histogram = job.result()
            histograms[result["mode"]].update(histogram)
            result["sha256"] = _digest(folder/result["path"])
            rows.append(result)
            out.write(json.dumps(result, allow_nan=False) + "\n")
            out.flush()
            print(result["mode"], result["seed"], result["mean_s"], result["severe"], flush=True)
    rows.sort(key=lambda r: (r["seed"], r["mode"]))
    if any(len({r["n"] for r in rows if r["seed"] == s}) != 1 for s in args.seeds):
        raise RuntimeError("exogenous counts differ across modes")
    aggregate = {str(mode): _aggregate([r for r in rows if r["mode"] == mode], histograms[mode])
                 for mode in args.modes}
    summary = dict(**report, complete=True, flows=rows, aggregate=aggregate, seconds=monotonic()-t0)
    _publish(folder/"summary.json", summary)
    print(aggregate, flush=True)
    return summary


def main(entry):
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["evaluate188"])
    p.add_argument("--run", required=True)
    p.add_argument("--source", required=True)
    p.add_argument("--step", required=True, type=int)
    p.add_argument("--seeds", type=int, nargs="+",
                   help="default: 188811-813 for 12 periods, 188921-923 otherwise")
    p.add_argument("--modes", type=int, nargs="+", choices=[14])
    p.add_argument("--periods", type=int, default=168)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--temp", type=float)
    p.add_argument("--ablate", choices=["none","graph","prefix","history","uniform"], default="none")
    p.add_argument("--fixed", action="store_true", help="hold fourth placement as a diagnostic control")
    args = p.parse_args(entry)
    if args.seeds is None:
        from training.run188 import DEV_SEEDS, MAIN_SEEDS
        args.seeds = list(DEV_SEEDS if args.periods == 12 else MAIN_SEEDS)
    if (args.step < 0 or args.periods < 1 or args.workers < 1 or min(args.seeds) < 0 or max(args.seeds) >= 2**64
            or len(set(args.seeds)) != len(args.seeds) or (args.modes is not None and len(set(args.modes)) != len(args.modes))
            or (args.fixed and args.periods < 5)
            or (args.temp is not None and (not math.isfinite(args.temp) or args.temp <= 0))):
        p.error("invalid or duplicate evaluation settings")
    folder = _directory(ROOT, args.run)
    if folder.exists():
        raise FileExistsError(folder)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    original = json.loads((_directory(ROOT, args.source)/"run.json").read_text("utf8"))
    cfg = original["config"]
    if args.modes is None:
        args.modes=[cfg["mode"]]
    if (cfg["run"] != args.source or cfg["command"] not in ("train188", "verify188")
            or args.modes != [cfg["mode"]] or args.step > cfg["updates"] or original["init"] != "random"):
        raise ValueError("invalid REBUILD188 source or step")
    dll = ROOT/original["dll"]
    if (dll.resolve().parent != ROOT.resolve()
            or not re.fullmatch(r"agentd187_[0-9a-f]{16}\.(dll|so|dylib)", original["dll"])
            or not dll.is_file() or _digest(dll) != original["dll_sha256"]):
        raise ValueError("use the exact simulator from the training run")
    return evaluate(args, folder, dll, original)

