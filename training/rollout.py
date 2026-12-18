"""Continuous Agent-D training, paired evaluation and inference."""
import argparse
import hashlib
import json
import platform
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from agents.deployment.feasibility import Feasibility
from agents.deployment.inference import Deployer, load_weights
from agents.deployment.joint import JointAgentD
from agents.deployment.model import AgentD
from training.a2c import update
from training.environment import load_library, read_catalog, read_routes
from training.joint_update import pooled_reference, update_joint
from training.trajectory import Lane, step_all

ROOT = Path("runs/results/REBUILD06")
DLL = ROOT / "engine.dll"
CONFIG = Path("configs/rebuild06.json")
FEEDBACK_ROOT = ROOT.parent / "REBUILD07"
CENTER_ROOT = ROOT.parent / "REBUILD08"
RATIO_ROOT = ROOT.parent / "REBUILD10"
JOINT_ROOT = ROOT.parent / "REBUILD32"
PREFIX_ROOT = ROOT.parent / "REBUILD35"
SYNC_ROOT = ROOT.parent / "REBUILD39"


def atomic(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    if path.suffix == ".json":
        tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    else:
        torch.save(obj, tmp)
    tmp.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def manifest(cfg, weights, folder):
    source = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if folder.exists():
        source = json.loads((folder / "manifest.json").read_text("utf-8"))["source_commit"]
    subprocess.run(["git", "diff", "--quiet", source, "--", "training", "agents/deployment",
                    "simulation/native", "configs"], check=True)
    return dict(source_commit=source, config=cfg, torch=str(torch.__version__),
                numpy=np.__version__, python=platform.python_version(),
                dll_sha256=digest(folder.parent / "engine.dll"),
                weights_sha256=digest(weights) if weights else None)


def cohort(cfg, mode, group):
    offset = group * cfg["lanes"]
    stride = cfg.get("seed_stride", 1)
    return [Lane(cfg[f"{mode}_demand_start"] + stride*i, cfg[f"{mode}_policy_start"] + stride*i)
            for i in range(offset, offset + cfg["lanes"])]


def results(state, cfg, mode):
    rows = list(state["finished"]) + [lane.result() for lane in state["lanes"]]
    complete = len(state["finished"]) == cfg[f"{mode}_groups"] * cfg["lanes"]
    count = sum(row["report"]["arrived"] for row in rows)
    delay = sum(row["report"]["delay"] for row in rows)
    mean = None
    if mode == "eval" and complete and count and all(row["report"]["done"] for row in rows):
        mean = 1000 * delay / count
    return dict(complete=complete, updates=state["updates"], boundaries=state["tick"],
                regular_steps=sum(not s["tail"] for row in rows for s in row["steps"]),
                mean_ms=mean, trajectories=rows)


def finish_segment(state, folder, cfg, model, optimizer, regular):
    lanes = state["lanes"]
    # Preserve the actual actions and their observations before releasing the batch.
    atomic(folder / f"actions-{state['tick']:04}.pt",
           {lane.seed: lane.steps for lane in lanes})
    if optimizer is not None:
        segments = [(lane.steps, lane.boundary) for lane in lanes]
        start = perf_counter()
        batch_cfg = dict(cfg, regular_decisions=regular * len(lanes))
        if cfg.get("joint"):
            metrics = update_joint(model, optimizer, lanes, batch_cfg, state.get("reference"))
        else:
            metrics = update(model, optimizer, segments, batch_cfg)
        metrics.update(seconds=perf_counter() - start, seeds=[lane.seed for lane in lanes],
                       lengths=[len(lane.steps) for lane in lanes])
        state["updates"].append(metrics)
        index = len(state["updates"])
        atomic(folder / f"policy-{index:03}.pt", model.state_dict())
        print(f"update={index} grad={metrics['gradient_norm']:.4f} "
              f"critic={metrics['critic_loss']:.5g}", flush=True)
    for lane in lanes:
        lane.steps.clear()
    if all(lane.report.done for lane in lanes):
        if cfg.get("joint") and optimizer is not None:
            state["reference"] = pooled_reference(lanes)
            state["updates"][-1]["next_reference"] = state["reference"]
        state["finished"].extend(lane.result() for lane in lanes)
        state["lanes"] = []
        state["group"] += 1
        state["offset"] = 0
    else:
        state["offset"] += regular


def run(args, cfg, dll, catalog):
    mode = "eval" if args.command == "evaluate" else "train"
    folder = args.root / args.name
    deadline = perf_counter() + args.seconds
    resume = args.resume or args.verify
    if folder.exists() != resume:
        raise ValueError("use a fresh run name, or --resume/--verify with an existing run")
    info = manifest(cfg, args.weights, folder)
    torch.manual_seed(cfg["model_seed"])
    joint = cfg.get("joint", False)
    if joint:
        model = JointAgentD(catalog, read_routes(dll))
    else:
        model = AgentD(catalog, feedback=cfg.get("feedback", False), center=cfg.get("center", False),
                       occupancy=cfg.get("ratio_mc", False))
    if args.weights:
        load_weights(model, args.weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"]) if mode == "train" else None
    check = catalog if joint else Feasibility(catalog.nodes[:, 1:], catalog.stages[:, 6:])
    checkpoint = folder / "checkpoint.pt"
    if resume:
        # Private trusted run files contain RNG and trajectory objects.
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if state["manifest"] != info:
            raise ValueError("source, config, software, DLL or evaluation weights changed")
        model.load_state_dict(state["model"])
        if optimizer:
            optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["torch_rng"])
    else:
        folder.mkdir(parents=True)
        atomic(folder / "manifest.json", info)
        atomic(folder / "policy-000.pt", model.state_dict())
        state = dict(manifest=info, model=model.state_dict(), torch_rng=torch.get_rng_state(),
                     optimizer=optimizer.state_dict() if optimizer else None,
                     tick=0, offset=0, group=0, lanes=[], finished=[], updates=[])
        atomic(checkpoint, state)

    def stop():
        return (state.get("unsettled", False) or perf_counter() >= deadline or state["tick"] >= args.until_boundary
                or len(state["updates"]) >= args.until_update)

    with ThreadPoolExecutor(max_workers=cfg["lanes"]) as pool:
        while state["group"] < cfg[f"{mode}_groups"]:
            if not state["lanes"]:
                if args.verify or stop():
                    break
                state["lanes"] = cohort(cfg, mode, state["group"])
            lanes = state["lanes"]
            with ExitStack() as stack:
                envs = [lane.open(stack, dll, cfg, folder) for lane in lanes]
                if args.verify:
                    break
                while state["lanes"] and not stop():
                    state["tick"] += 1
                    print(f"group={state['group']} boundary={state['tick']}", flush=True)
                    step_all(pool, lanes, envs, model, check, cfg, state.get("reference"))
                    for lane, env in zip(lanes, envs):
                        lane.save(env, folder, state["tick"] % 2, joint)

                    remaining = cfg["window_periods"] - state["offset"]
                    regular = min(remaining, cfg["steps_per_env"])
                    if joint and mode == "train" and state["group"] == 0:
                        regular = remaining
                    if joint and any(not l.report.done and l.report.time >= 7200*cfg["window_periods"]
                                     for l in lanes):
                        state["unsettled"] = True
                    # Do not truncate the last segment at the end of arrivals.
                    if not state.get("unsettled") and (all(lane.report.done for lane in lanes) or
                            (regular < remaining and len(lanes[0].steps) == regular)):
                        finish_segment(state, folder, cfg, model, optimizer, regular)
                    state.update(model=model.state_dict(), torch_rng=torch.get_rng_state(),
                                 optimizer=optimizer.state_dict() if optimizer else None)
                    atomic(checkpoint, state)
                    if not joint or not state["lanes"] or not lanes[0].steps:
                        atomic(folder / "results.json", results(state, cfg, mode))
            if stop():
                break
    report = results(state, cfg, mode)
    if not args.verify:
        atomic(folder / "results.json", report)
    print(f"{args.name} complete={report['complete']} steps={report['regular_steps']} "
          f"updates={len(state['updates'])} mean_ms={report['mean_ms']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("train", "evaluate", "deploy"):
        p = sub.add_parser(command)
        p.add_argument("name", help="unique run name in the selected round")
        p.add_argument("--config", type=Path, default=CONFIG,
                       help="use configs/rebuild10.json for finite-source ratio training")
        if command != "train":
            p.add_argument("--weights", type=Path, required=True)
        if command == "deploy":
            p.add_argument("--seed", type=int, required=True)
            p.add_argument("--observation", type=Path, required=True, help="NPZ containing raw and valid")
            continue
        p.add_argument("--seconds", type=float, required=False, default=1800)
        p.add_argument("--until-boundary", type=int, default=float("inf"))
        if command == "train":
            p.add_argument("--groups", type=int, help="total prefix training groups including pilot")
            p.add_argument("--until-update", type=int, default=float("inf"))
            p.set_defaults(weights=None)
        else:
            p.set_defaults(until_update=float("inf"))
        restart = p.add_mutually_exclusive_group()
        restart.add_argument("--resume", action="store_true")
        restart.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", args.name):
        parser.error("invalid run name")
    torch.set_num_threads(1)
    cfg = json.loads(args.config.read_text("utf-8"))
    args.root = FEEDBACK_ROOT if cfg.get("feedback", False) else ROOT
    if cfg.get("center", False):
        if not cfg.get("feedback", False):
            parser.error("centered policy requires stage feedback")
        args.root = CENTER_ROOT
    if cfg.get("matching48"):
        args.root = ROOT.parent / "REBUILD48"
    elif cfg.get("branch47"):
        args.root = ROOT.parent / "REBUILD47"
    elif cfg.get("prefix_a2c"):
        if cfg.get("prefix_ppo") or not cfg.get("joint"):
            parser.error("incompatible prefix configuration")
        args.root = SYNC_ROOT
    elif cfg.get("prefix_ppo"):
        args.root = PREFIX_ROOT
    elif cfg.get("joint"):
        if (cfg.get("ratio_mc") or cfg.get("peer_baseline") or cfg["block_size"] < 1
                or not cfg.get("feedback") or not cfg.get("center")
                or cfg["cost_scale"] != cfg["window_periods"]*7200*122.25):
            parser.error("invalid joint configuration")
        args.root = JOINT_ROOT
    elif cfg.get("ratio_mc", False):
        if (cfg.get("peer_baseline") or cfg["window_periods"] != cfg["steps_per_env"]
                or not cfg.get("center")):
            parser.error("ratio training requires a full window, centered policy and no peer baseline")
        args.root = RATIO_ROOT
    dll = load_library(args.root / "engine.dll")
    catalog = read_catalog(dll)
    if args.command == "deploy":
        routes = read_routes(dll) if cfg.get("joint") else None
        policy = Deployer(catalog, args.weights, args.seed, routes=routes)
        from agents.deployment.prefix import PrefixAgentD
        matched = cfg.get("matching48", False)
        branch = cfg.get("branch47", False) or matched
        is_prefix = branch or cfg.get("prefix_ppo", False) or cfg.get("prefix_a2c", False)
        if (isinstance(policy.model, PrefixAgentD) != is_prefix
                or branch != hasattr(dll, "rebuild47_capacity_version")
                or matched != hasattr(policy.model, "capacity48")
                or (is_prefix and policy.model.branch != branch)
                or (is_prefix and not branch and policy.model.stage_rows != cfg.get("prefix_a2c", False))):
            parser.error("model and deployment configuration disagree")
        if not policy.live and ((policy.model.feedback_cpu is not None) != cfg.get("feedback", False)
                or (policy.model.mean_logit is not None) != cfg.get("center", False)
                or policy.model.occupancy != cfg.get("ratio_mc", False)):
            parser.error("select the configuration matching the policy weights")
        with np.load(args.observation, allow_pickle=False) as obs:
            layout = policy.act((obs["raw"], int(obs["valid"].item())),
                                obs["frame"] if policy.live else None)
        with (args.root / (args.name + ".npy")).open("xb") as out:
            np.save(out, layout)
        return
    if (cfg["lanes"] < 2 or min(cfg["train_groups"], cfg["eval_groups"],
                               cfg["steps_per_env"], cfg["window_periods"]) < 1
            or min(cfg["cost_scale"], cfg["max_grad_norm"], cfg["learning_rate"]) <= 0):
        parser.error("invalid configuration")
    if cfg.get("prefix_ppo") or cfg.get("prefix_a2c") or cfg.get("branch47") or cfg.get("matching48"):
        from training.prefix_run import run_prefix
        run_prefix(args, cfg, dll, catalog)
    else:
        run(args, cfg, dll, catalog)
