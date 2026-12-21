"""Request one deployment matrix from an externally scheduled REBUILD128 model."""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from agents.deployment.hierarchy import CAP
from training.agent_d_cli import label, positive
from training.agent_d_run import Simulation, setup, sha
from training.environment import Environment
from training.placement_run import ROOT, Training, read


def visible(path):
    with np.load(path, allow_pickle=False) as d:
        obs, frame = (d[k].astype(np.float64, copy=False) for k in ("obs", "frame"))
        valid, period = (d[k].item() for k in ("valid", "period"))
    if (obs.shape != (13160,) or frame.shape != (157,)
            or not np.isfinite(obs).all() or not np.isfinite(frame).all()
            or type(valid) is not int or type(period) is not int
            or not 0 <= period < 168 or valid != min(24, 8*period)):
        raise ValueError("invalid visible observation")
    if Counter(map(tuple, frame[32:96].reshape(2, 32).T)) != CAP:
        raise ValueError("unexpected resource quotas")
    return obs, valid, frame, period


def checkpoint(folder, step):
    if step is not None:
        if step < 0:
            raise ValueError("negative checkpoint number")
        return folder/f"policy-{step:03d}.pt"
    latest = read(folder/"latest.json")
    path = folder/latest["file"]
    if path.parent != folder or sha(path) != latest["sha"]:
        raise ValueError("invalid checkpoint manifest")
    return path


def main(argv):
    parser = argparse.ArgumentParser(prog="python -m training.deployment agent-d128")
    p = parser.add_subparsers(required=True).add_parser("infer")
    p.add_argument("--run", type=label, required=True)
    p.add_argument("--step", type=int, help="batch number, default latest")
    p.add_argument("--sample", type=positive, required=True)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--input", type=Path, help="NPZ with obs, valid, frame, period")
    src.add_argument("--scenario", type=positive, help="initial observation only")
    args = parser.parse_args(argv)
    sim = Simulation(setup())
    run = Training.load(sim, checkpoint(ROOT/args.run, args.step))
    rng = np.random.default_rng(args.sample)
    if args.input:
        act = run.agent.act(*visible(args.input), rng)
    else:
        with Environment(sim.dll, args.scenario, 168, occupancy=True) as env:
            act = run.agent.act(*env.observe(), env.resources(), 0, rng)
            env.validate_layout(act.action)
    print(json.dumps(dict(matrix=act.action.tolist(), log_probability=act.logp)))
