"""REBUILD35 group-boundary optimizations and crash-safe per-period replay records."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import replace
from time import perf_counter

import numpy as np
import torch

from agents.deployment.inference import load_weights
from agents.deployment.prefix import PrefixAgentD
from .environment import read_routes
from .path_update import optimizers, update_group
from .rollout import atomic, cohort, manifest
from .trajectory import step_all


def validate_seeds(cfg, groups):
    seeds = [lane for mode, count in (("train", groups), ("eval", 1))
             for g in range(count) for lane in cohort(cfg, mode, g)]
    used = set()
    for lane in seeds:
        s = lane.seed
        starts = [*range(s, s+8), s ^ 0x3a75b923c866a107, lane.policy_seed]
        starts.extend(((s ^ 0x923132c487b21a5d) + t*0x9e3779b97f4a7c15) % (1 << 64)
                      for t in range(cfg["window_periods"]))
        for key in starts:
            if key in used:
                raise ValueError("overlapping seed streams")
            used.add(key)
    return len(used)


def restore_steps(folder, lanes, tick):
    if lanes:
        for t in range(tick-len(lanes[0].history)+1, tick+1):
            chunk = torch.load(folder/f"actions-{t:05}.pt", weights_only=False)
            for lane in lanes:
                step = chunk[lane.seed]
                if step["report"] != lane.history[len(lane.steps)]["report"]:
                    raise ValueError("archive / checkpoint mismatch")
                lane.steps.append(step)


def run_prefix(args, cfg, dll, catalog, fixed=None):
    train = args.command == "train"
    mode = "train" if train else "eval"
    groups = (args.groups or cfg["train_groups"]) if train else 1
    periods = cfg["window_periods"]
    if (not cfg["joint"] or cfg["steps_per_env"] != periods or periods != 168 or
            cfg["lanes"] != 8 or cfg["cost_scale"] != 147873600 or groups < 1 or
            (train and fixed is not None) or cfg["seed_stride"] != 16):
        raise ValueError("invalid REBUILD35 protocol")
    validate_seeds(cfg, groups)
    folder = args.root/args.name
    checkpoint = folder/"checkpoint.pt"
    resume = args.resume or args.verify
    if folder.exists() != resume:
        raise ValueError("fresh run name or explicit resume required")
    info = manifest(cfg, args.weights, folder)
    info.update(mode=mode, fixed=fixed is not None)
    torch.manual_seed(cfg["model_seed"])
    stream = np.random.default_rng(cfg["shuffle_seed"])
    model = PrefixAgentD(catalog, read_routes(dll))
    if args.weights:
        load_weights(model, args.weights)
    opts = optimizers(model, cfg) if train else ()
    lanes, tick, group = [], 0, 0
    if resume:
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if saved["manifest"] != info:
            raise ValueError("incompatible run")
        model.load_state_dict(saved["model"])
        for opt, data in zip(opts, saved["optimizers"], strict=True):
            opt.load_state_dict(data)
        torch.set_rng_state(saved["torch_rng"])
        stream.bit_generator.state = saved["shuffle"]
        lanes, tick, group = saved["lanes"], saved["tick"], saved["group"]
        restore_steps(folder, lanes, tick)
        if group > groups or (group == groups and lanes):
            raise ValueError("requested group count precedes checkpoint")
    else:
        folder.mkdir(parents=True)
        atomic(folder/"manifest.json", info)
        if train:
            atomic(folder/"policy-000.pt", model.state_dict())

    def save():
        # Store bulky observations once. Only the final atomic checkpoint commits a tick.
        atomic(checkpoint, dict(manifest=info, model=model.state_dict(),
                                optimizers=[opt.state_dict() for opt in opts],
                                torch_rng=torch.get_rng_state(), shuffle=stream.bit_generator.state,
                                lanes=[replace(l, steps=[]) for l in lanes], tick=tick, group=group))

    if not resume:
        save()
    with ThreadPoolExecutor(max_workers=cfg["lanes"]) as pool:
        while group < groups:
            expected = cohort(cfg, mode, group)
            if not lanes:
                if args.verify:
                    return
                lanes = expected
            if [(l.seed, l.policy_seed) for l in lanes] != [(l.seed, l.policy_seed) for l in expected]:
                raise RuntimeError("seed mismatch")
            start = perf_counter()
            with ExitStack() as stack:
                envs = [l.open(stack, dll, cfg, folder) for l in lanes]
                if args.verify:
                    return
                while tick < periods*(group+1):
                    print(f"{args.name} group={group+1} tick={tick+1}", flush=True)
                    step_all(pool, lanes, envs, model, catalog, cfg, fixed=fixed)
                    tick += 1
                    atomic(folder/f"actions-{tick:05}.pt", {l.seed: l.steps[-1] for l in lanes})
                    for l, env in zip(lanes, envs):
                        l.save(env, folder, tick % 2, True)
                    save()
                    if tick >= args.until_boundary:
                        return
            if not all(l.report.done and l.report.pending == 0 and l.report.arrived > 0
                       and l.report.arrived == l.report.completed and len(l.steps) == periods
                       for l in lanes):
                raise RuntimeError("settlement incomplete")
            elapsed = perf_counter()-start
            stats = update_group(model, opts, lanes, cfg, stream) if train else {}
            rows = [l.result() for l in lanes]
            group += 1
            if train:
                atomic(folder/f"policy-{4*group:03}.pt", model.state_dict())
            result = dict(group=group, trajectories=rows, training=stats,
                          collect_s_this_invocation=elapsed, update_s=perf_counter()-start-elapsed,
                          mean_ms=1000*sum(l.report.delay for l in lanes)/sum(l.report.arrived for l in lanes))
            atomic(folder/f"group-{group:03}.json", result)
            lanes = []
            save()
            print(f"{args.name} settled group={group} mean_ms={result['mean_ms']:.4f}", flush=True)
            if train and 4*group >= args.until_update:
                break
    atomic(folder/"results.json", dict(groups_done=group, groups_requested=groups,
                                       updates=group*4 if train else 0, periods=tick*cfg["lanes"]))
