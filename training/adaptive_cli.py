"""Opt-in REBUILD125 train, resume, evaluate and one-action inference."""
import argparse
import json
from pathlib import Path

import numpy as np

from training.adaptive_run import ROOT, Run, quality
from training.agent_d_cli import label, positive, disjoint
from training.agent_d_run import Simulation, setup, save_json, sha, version
from training.environment import Environment


def command_line(argv):
    parser = argparse.ArgumentParser(prog="python -m training.deployment agent-d125")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("train", "resume", "evaluate", "infer"):
        sub = commands.add_parser(name)
        sub.add_argument("--run", required=True, type=label)
        if name in ("train", "resume"):
            sub.add_argument("--batches", required=True, type=positive)
        else:
            sub.add_argument("--working", action="store_true", help="use current weights instead of retained model")
        if name == "train":
            sub.add_argument("--config", type=Path, default=Path("configs/agent_d125.json"))
            sub.add_argument("--actor-from", type=label,
                             help="use the retained actor from a shorter run, with fresh optimizers and value network")
        if name == "evaluate":
            sub.add_argument("--output", type=label, required=True)
            sub.add_argument("--first", type=positive, required=True)
            sub.add_argument("--count", type=positive, required=True)
            sub.add_argument("--horizon", type=positive)
        if name == "infer":
            sub.add_argument("--sample", type=positive, required=True)
            source = sub.add_mutually_exclusive_group(required=True)
            source.add_argument("--scenario", type=positive)
            source.add_argument("--input", type=Path, help="npz with obs, valid, frame and period")
    return parser.parse_args(argv)


def restore(sim, folder, working=False):
    info = json.loads((folder/"latest.json").read_text())
    path = folder/info["file"]
    if path.parent != folder or sha(path) != info["sha"]:
        raise ValueError("checkpoint hash mismatch")
    work = Run.load(sim, path)
    if work.best != info["best"]:
        raise ValueError("invalid development reference")
    if working:
        return work, path
    path = folder/f"policy-{work.best:03d}.pt"
    return Run.load(sim, path), path


def used(run):
    path = run.folder/"transfer.json"
    previous = json.loads(path.read_bytes())["ranges"] if path.exists() else []
    return previous+[[run.cfg["train_first"], run.step*run.cfg["batch"]], [run.dev[0], len(run.dev)]]


def transfer(sim, run, name):
    previous, _ = restore(sim, ROOT/name, working=True)
    if run.cfg["horizon"] <= previous.cfg["horizon"]:
        raise ValueError("transfer requires a longer horizon")
    ranges = used(previous)
    disjoint(run.dev[0], len(run.dev), ranges)
    retained, path = restore(sim, ROOT/name)
    run.agent.actor.load_state_dict(retained.agent.actor.state_dict())
    return dict(ranges=ranges, source=name, checkpoint=sha(path), batch=retained.step)


def main(argv):
    args = command_line(argv)
    folder = ROOT/args.run
    sim = Simulation(setup())
    if args.command in ("train", "resume"):
        origin = None
        if args.command == "train":
            if folder.exists():
                raise FileExistsError(folder)
            cfg = json.loads(args.config.read_text(encoding="utf8"))
            # The common simulator schema includes the legacy step length.
            # Policy step sizes here are defined in AdaptiveAgent.
            if "step_length" in cfg:
                raise ValueError("use configs/agent_d125.json schema")
            run = Run(sim, folder, dict(cfg, step_length=.01))
            if args.actor_from:
                origin = transfer(sim, run, args.actor_from)
        else:
            run, _ = restore(sim, folder, working=True)
        start = run.cfg["train_first"]+run.step*run.cfg["batch"]
        disjoint(start, args.batches*run.cfg["batch"], used(run)+(origin["ranges"] if origin else []))
        if args.command == "train":
            run.start()
            if origin:
                save_json(folder/"transfer.json", origin)
        for _ in range(args.batches):
            run.train()
        print(json.dumps(dict(working_batch=run.step, development_batch=run.best)))
        return
    run, path = restore(sim, folder, args.working)
    if args.command == "infer":
        rng = np.random.default_rng(args.sample)
        if args.input:
            with np.load(args.input, allow_pickle=False) as data:
                act = run.agent.act(data["obs"], int(data["valid"]), data["frame"],
                                    int(data["period"]), rng)
        else:
            with Environment(sim.dll, args.scenario, 168, occupancy=True) as env:
                act = run.agent.act(*env.observe(), env.resources(), 0, rng)
                env.validate_layout(act.action)
        print(json.dumps(dict(batch=run.step, matrix=act.action.tolist(), log_probability=act.logp)))
        return
    if args.horizon is not None:
        if args.horizon > 168:
            raise ValueError("horizon must be between 1 and 168")
        run.cfg["horizon"] = args.horizon
    last, _ = restore(sim, folder, working=True)
    disjoint(args.first, args.count, used(last))
    dest = ROOT/args.output
    dest.mkdir(parents=True, exist_ok=False)
    rows = sim.draw(run.agent, list(range(args.first, args.first+args.count)), stream=125)[0]
    total = sum(r["n"] for r in rows if not r["f"])
    summary = dict(quality(rows), horizon=run.cfg["horizon"], count=args.count,
                   all_settled=all(r["status"] == "settled" for r in rows),
                   observed_seconds=sum(r["area"] for r in rows if not r["f"])/total if total else None)
    save_json(dest/"evaluation.json", dict(source=version(), checkpoint=sha(path), rows=rows, summary=summary))
    print(json.dumps(summary))
