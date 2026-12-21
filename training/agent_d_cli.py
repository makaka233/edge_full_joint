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
        if name in ("evaluate", "infer"):
            q.add_argument("--checkpoint", type=Path, required=True)
        if name == "evaluate":
            q.add_argument("--first", type=positive, required=True)
            q.add_argument("--count", type=positive, required=True)
            q.add_argument("--horizon", type=positive, choices=None)
        if name == "infer":
            q.add_argument("--sample", type=positive, required=True)
            src = q.add_mutually_exclusive_group(required=True)
            src.add_argument("--input", type=Path, help="npz containing obs, valid, frame, period")
            src.add_argument("--scenario", type=positive, help="initial observation only")
    args = p.parse_args(argv)
    sim = Simulation(setup())
    if args.mode in ("train", "resume"):
        folder = ROOT/args.run
        if args.mode == "train":
            trainer = Trainer(sim, folder, json.loads(args.config.read_text(encoding="utf8")))
            trainer.begin()
        else:
            latest = json.loads((folder/"latest.json").read_text())
            path = folder/latest["file"]
            if path.parent != folder or sha(path) != latest["digest"]:
                raise ValueError("checkpoint manifest mismatch")
            trainer = Trainer.load(sim, path)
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
    seen = range(cfg["train_first"], cfg["train_first"]+trainer.number*cfg["batch"])
    if any(k in seen or k in trainer.dev for k in seeds):
        p.error("evaluation scenario overlaps development or training")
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
