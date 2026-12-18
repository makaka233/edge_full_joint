"""Continuous prefix deployment with whole-group or synchronous segment updates."""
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
from .prefix_a2c import update_segment
from .rollout import atomic, cohort, manifest
from .trajectory import step_all


def validate_seeds(cfg, groups, *, used=None):
    seeds = [lane for mode, count in (("train", groups), ("eval", 1))
             for g in range(count) for lane in cohort(cfg, mode, g)]
    if used is None:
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


def run_prefix(args, cfg, dll, catalog, fixed=None, *, on_commit=None):
    train = args.command == "train"
    mode = "train" if train else "eval"
    groups = (args.groups or cfg["train_groups"]) if train else 1
    periods = cfg["window_periods"]
    branch = cfg.get("branch47", False)
    matching = cfg.get("matching48", False)
    sync = cfg.get("prefix_a2c", False) or branch or matching
    segmented = train and sync
    size = cfg["steps_per_env"]
    if (not cfg["joint"] or size != (4 if sync else periods) or periods != 168 or
            cfg["lanes"] != 8 or cfg["cost_scale"] != 147873600 or groups < 1 or
            (train and fixed is not None) or cfg["seed_stride"] != 16):
        raise ValueError("invalid prefix protocol")
    if matching and (branch or cfg["trace_decay"] != .75 or cfg["critic_lr"] <= 0
                     or "predictor_lr" in cfg or fixed is not None):
        raise ValueError("invalid REBUILD48 training configuration")
    if (matching or branch) and (cfg.get("prefix_a2c") or cfg["block_size"] != 4 or "gae_lambda" in cfg
                   or not hasattr(dll, "rebuild47_capacity_version") or dll.rebuild47_capacity_version() != 47):
        raise ValueError("wrong branch configuration or capacity DLL")
    if sync and (cfg["gamma"] != 1 or (not (matching or branch) and cfg["gae_lambda"] != .5)
                 or cfg["reference_segments"] != (3 if matching else 42)
                 or cfg["block_size"] < 1 or groups > cfg["train_groups"] or cfg.get("prefix_ppo")
                 or (train and args.weights is not None)):
        raise ValueError("invalid synchronous deployment protocol")
    validate_seeds(cfg, groups)
    folder = args.root/args.name
    checkpoint = folder/"checkpoint.pt"
    resume = args.resume or args.verify
    if folder.exists() != resume:
        raise ValueError("fresh run name or explicit resume required")
    info = manifest(cfg, args.weights, folder)
    info.update(mode=mode, fixed=fixed is not None)
    torch.manual_seed(cfg["model_seed"])
    stream = None if sync else np.random.default_rng(cfg["shuffle_seed"])
    predictor = critic = traces = None
    if matching:
        from agents.deployment.matching import MatchingActor, StateCritic
        from .matching_update import empty_traces, restore_traces, update_matching
        routes = read_routes(dll)
        model = MatchingActor(catalog, routes)
        if train:
            critic = StateCritic(catalog, routes)
            traces = empty_traces(model)
    elif branch:
        from agents.deployment.branch import BranchAgentD, BranchPredictor
        from .branch_update import update_branch
        model = BranchAgentD(catalog, read_routes(dll))
        if train:
            predictor = BranchPredictor()
    else:
        if hasattr(dll, "rebuild47_capacity_version"):
            raise ValueError("new capacity requires REBUILD47 config")
        model = PrefixAgentD(catalog, read_routes(dll), stage_rows=sync)
    if args.weights:
        load_weights(model, args.weights)
    if critic is not None:
        opts = (torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"]),
                torch.optim.Adam(critic.parameters(), lr=cfg["critic_lr"]))
    elif predictor is not None:
        opts = (torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"]),
                torch.optim.Adam(predictor.parameters(), lr=cfg["predictor_lr"]))
    else:
        opts = optimizers(model, cfg) if train else ()
    lanes, tick, group = [], 0, 0
    history, updates = [], 0
    if resume:
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if saved["manifest"] != info:
            raise ValueError("incompatible run")
        model.load_state_dict(saved["model"])
        if critic is not None:
            critic.load_state_dict(saved["critic"])
            restore_traces(traces, saved, model)
        if predictor is not None:
            predictor.load_state_dict(saved["predictor"])
        for opt, data in zip(opts, saved["optimizers"], strict=True):
            opt.load_state_dict(data)
        torch.set_rng_state(saved["torch_rng"])
        if stream is not None:
            stream.bit_generator.state = saved["shuffle"]
        lanes, tick, group = saved["lanes"], saved["tick"], saved["group"]
        if segmented:
            history, updates = saved["references"], saved["updates"]
            if (len(history) != min(updates, cfg["reference_segments"])
                    or not 0 <= tick-size*updates <= size):
                raise ValueError("invalid segment checkpoint")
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
        extra = {} if critic is None else dict(critic=critic.state_dict(), traces=traces,
                                               trace_order=[k for k, _ in model.named_parameters()])
        atomic(checkpoint, dict(manifest=info, model=model.state_dict(),
                                **extra,
                                **({"predictor": predictor.state_dict()} if predictor is not None else {}),
                                optimizers=[opt.state_dict() for opt in opts],
                                torch_rng=torch.get_rng_state(),
                                shuffle=stream.bit_generator.state if stream is not None else None,
                                references=history, updates=updates,
                                lanes=[replace(l, steps=[]) for l in lanes], tick=tick, group=group))
        if on_commit is not None:
            on_commit(tick, group, updates)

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
                while True:
                    # A completed segment is saved before and after its update. Restoring
                    # the first checkpoint reuses the same actions, never another step.
                    if tick == periods*(group+1) and not all(
                            l.report.done and l.report.pending == 0 and l.report.arrived > 0
                            and l.report.arrived == l.report.completed and len(l.steps) == periods
                            for l in lanes):
                        raise RuntimeError("settlement incomplete before update")
                    if segmented and tick == size*(updates+1):
                        if matching:
                            metrics = update_matching(model, critic, opts, lanes, cfg, history,
                                                      traces, updates+1, catalog)
                        elif branch:
                            metrics = update_branch(model, predictor, opts, lanes, cfg,
                                                    history, updates+1, catalog)
                        else:
                            metrics = update_segment(model, opts, lanes, cfg, history, updates+1)
                        updates += 1
                        atomic(folder/f"update-{updates:03}.json", metrics)
                        atomic(folder/f"policy-{updates:03}.pt", model.state_dict())
                        save()
                    if tick == periods*(group+1):
                        break
                    if tick >= args.until_boundary or (segmented and updates >= args.until_update):
                        return
                    print(f"{args.name} group={group+1} tick={tick+1}", flush=True)
                    step_all(pool, lanes, envs, model, catalog, cfg, fixed=fixed)
                    tick += 1
                    if segmented:
                        for lane in lanes:
                            lane.steps[-1]["policy_version"] = updates
                            lane.history[-1]["policy_version"] = updates
                    atomic(folder/f"actions-{tick:05}.pt", {l.seed: l.steps[-1] for l in lanes})
                    for l, env in zip(lanes, envs):
                        l.save(env, folder, tick % 2, True)
                    save()
                    if not segmented and tick >= args.until_boundary:
                        return
            elapsed = perf_counter()-start
            if segmented:
                stats = dict(first_update=group*(periods//size)+1, last_update=updates)
            else:
                stats = update_group(model, opts, lanes, cfg, stream) if train else {}
            rows = [l.result() for l in lanes]
            group += 1
            if train and not segmented:
                atomic(folder/f"policy-{4*group:03}.pt", model.state_dict())
            result = dict(group=group, trajectories=rows, training=stats,
                          collect_s_this_invocation=elapsed, update_s=perf_counter()-start-elapsed,
                          mean_ms=1000*sum(l.report.delay for l in lanes)/sum(l.report.arrived for l in lanes))
            if segmented:
                result["elapsed_s_this_invocation"] = result.pop("collect_s_this_invocation")
            if matching:
                result["performance_reward_s"] = -result["mean_ms"] / 1000
                result.pop("update_s")
            atomic(folder/f"group-{group:03}.json", result)
            lanes = []
            save()
            print(f"{args.name} settled group={group} mean_ms={result['mean_ms']:.4f}", flush=True)
            if train and (updates if segmented else 4*group) >= args.until_update:
                break
    atomic(folder/"results.json", dict(groups_done=group, groups_requested=groups,
                                       updates=updates if segmented else (group*4 if train else 0),
                                       periods=tick*cfg["lanes"]))
