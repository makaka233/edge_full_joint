"""User commands for the integrated Agent-D implementation."""
import argparse
import json
from pathlib import Path
import re

import numpy as np

from training.agent_d_run import (CONFIG, ROOT, Simulation, Trainer, sha,
                                  setup, save_json, version)
from training.environment import Environment


def label(s):
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", s):
        raise argparse.ArgumentTypeError("use a simple run name")
    return s


def positive(s):
    if int(s) < 1:
        raise argparse.ArgumentTypeError("positive integer required")
    return int(s)


def used(trainer):
    """Training/development ranges inherited from earlier horizons."""
    path = trainer.folder/"transfer.json"
    ranges = json.loads(path.read_text())["ranges"] if path.exists() else []
    cfg = trainer.cfg
    return ranges+[[cfg["train_first"], trainer.number*cfg["batch"]],
                   [cfg["dev_first"], cfg["dev_size"]]]


def disjoint(start, count, ranges):
    if any(max(start, lo) < min(start+count, lo+n) for lo, n in ranges):
        raise ValueError("scenario overlap with training or development")


def transfer(sim, trainer, path):
    previous = Trainer.load(sim, path)
    if previous.cfg["horizon"] >= trainer.cfg["horizon"]:
        raise ValueError("actor transfer requires a longer horizon")
    ranges = used(previous)
    disjoint(trainer.dev[0], len(trainer.dev), ranges)
    trainer.agent.actor.load_state_dict(previous.agent.actor.state_dict())
    return dict(checkpoint=sha(path), ranges=ranges, horizon=previous.cfg["horizon"])


def main(argv):
    p = argparse.ArgumentParser(prog="python -m training.deployment agent-d")
    modes = p.add_subparsers(dest="mode", required=True)
    for name in ("train", "resume", "evaluate", "infer"):
        q = modes.add_parser(name)
        if name != "infer":
            q.add_argument("--run", type=label, required=True)
        if name in ("train", "resume"):
            q.add_argument("--batches", type=positive, required=True)
        if name == "train":
            q.add_argument("--config", type=Path, default=CONFIG)
            q.add_argument("--actor-from", type=Path, help="start a longer horizon with a shorter-horizon actor only")
        if name in ("evaluate", "infer"):
            q.add_argument("--checkpoint", type=Path, required=True)
        if name == "evaluate":
            q.add_argument("--first", type=positive, required=True)
            q.add_argument("--count", type=positive, required=True)
            q.add_argument("--horizon", type=positive)
        if name == "infer":
            q.add_argument("--sample", type=positive, required=True)
            src = q.add_mutually_exclusive_group(required=True)
            src.add_argument("--input", type=Path, help="npz containing obs, valid, frame, period")
            src.add_argument("--scenario", type=positive, help="initial observation only")
    args = p.parse_args(argv)
    sim = Simulation(setup())
    if args.mode in ("train", "resume"):
        folder = ROOT/args.run
        origin = None
        if args.mode == "train":
            trainer = Trainer(sim, folder, json.loads(args.config.read_text(encoding="utf8")))
            origin = transfer(sim, trainer, args.actor_from) if args.actor_from else None
        else:
            latest = json.loads((folder/"latest.json").read_text())
            path = folder/latest["file"]
            if path.parent != folder or sha(path) != latest["digest"]:
                raise ValueError("checkpoint manifest mismatch")
            trainer = Trainer.load(sim, path)
        n = trainer.cfg["batch"]
        disjoint(trainer.cfg["train_first"]+trainer.number*n, args.batches*n,
                 used(trainer)+(origin["ranges"] if origin else []))
        if args.mode == "train":
            trainer.begin()
            if origin:
                save_json(folder/"transfer.json", origin)
        for _ in range(args.batches):
            trainer.step()
        return
    trainer = Trainer.load(sim, args.checkpoint)
    if args.mode == "infer":
        rng = np.random.default_rng(args.sample)
        if args.input:
            with np.load(args.input, allow_pickle=False) as d:
                act = trainer.agent.act(d["obs"], int(d["valid"]), d["frame"], int(d["period"]), rng)
        else:
            with Environment(sim.dll, args.scenario, 168, occupancy=True) as env:
                act = trainer.agent.act(*env.observe(), env.resources(), 0, rng)
                env.validate_layout(act.action)
        print(json.dumps(dict(matrix=act.action.tolist(), log_probability=act.logp)))
        return
    cfg = trainer.cfg
    if args.horizon is not None:
        if args.horizon > 168:
            p.error("maximum horizon is 168")
        cfg["horizon"] = args.horizon
    seeds = list(range(args.first, args.first+args.count))
    disjoint(args.first, args.count, used(trainer))
    folder = ROOT/args.run
    folder.mkdir(parents=True, exist_ok=False)
    rows = sim.draw(trainer.agent, seeds)[0]
    completed = [r for r in rows if not r["f"]]
    total = sum(r["n"] for r in completed)
    mean = sum(r["area"] for r in completed)/total if total else None
    summary = dict(episodes=len(rows), failures=len(rows)-len(completed),
                   measured_seconds_per_arrival=mean, horizon=cfg["horizon"],
                   all_settled=all(r["status"] == "settled" for r in rows))
    save_json(folder/"evaluation.json", dict(source=version(), checkpoint=sha(args.checkpoint),
                                             summary=summary, rows=rows))
    print(json.dumps(summary))
