"""Entry point. Training always creates new models and a new run directory."""
import argparse
from contextlib import ExitStack
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import secrets
import subprocess
import time

import numpy as np
import torch

from agents.deployment.actor import AgentD
from agents.deployment.distribution import sample
from training.environment import CURRENT_ENGINE, Environment, load_library, read_catalog, read_routes
from training.learning import update
from training.rollout import Streams, assess, observe, rollout, screen, pairing, progress_between

ROOT = Path("runs/results/REBUILD148")
CONFIG = Path("configs/deployment.json")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def identity():
    paths = [CONFIG, *sorted(Path("training").glob("*.py")),
             *sorted(Path("agents/deployment").glob("*.py"))]
    return dict(commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                source={p.as_posix():sha(p) for p in paths}, engine=sha(CURRENT_ENGINE),
                torch=str(torch.__version__), numpy=np.__version__)


def fingerprint(model):
    return hashlib.sha256(b"".join(p.detach().numpy().tobytes() for p in model.parameters())).hexdigest()


def write(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, allow_nan=False), encoding="utf8")
    for i in range(10):
        try:
            temp.replace(path)
            return
        except PermissionError:
            if i == 9:
                raise
            time.sleep(.1)


def setup(cfg):
    if not __debug__ or sha(CURRENT_ENGINE) != cfg["engine_sha256"]:
        raise RuntimeError("check assertions and simulation engine")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    dll = load_library()
    return dll, read_catalog(dll), read_routes(dll)


@torch.no_grad()
def check_initial(cfg, devices):
    """Exercise the native cold-start boundary without calling step or training."""
    dll, catalog, routes = devices
    seeds = cfg["development_seeds"]
    with ExitStack() as stack:
        envs = [stack.enter_context(Environment(dll, s, 168, occupancy=True)) for s in seeds]
        states = [observe(env) for env in envs]
        if any(s.valid != 0 for s in states):
            raise ValueError("initial history should be empty")
        for seed in cfg["seeds"]:
            model = AgentD(catalog, routes, seed).eval()
            actions, decision = sample(model, states, [[14802, s, 0] for s in seeds])
            if not (torch.isfinite(decision.value).all() and torch.isfinite(decision.logp).all()):
                raise ArithmeticError("invalid initial policy output")
            for env, action in zip(envs, actions, strict=True):
                env.validate_layout(action.action)
        if any(env.report().time != 0 for env in envs):
            raise RuntimeError("preflight advanced the simulation")
    return dict(scenes=len(seeds), layouts=len(seeds)*len(cfg["seeds"]), simulation_seconds=0)


class Run:
    def __init__(self, folder, cfg, devices, pool):
        self.path, self.cfg, self.pool = folder, cfg, pool
        self.dll, self.cat, self.routes = devices
        folder.mkdir(parents=True, exist_ok=False)
        self.start = time.monotonic()
        self.meta = dict(version=identity(), config=cfg, pid=os.getpid(), started=time.time(),
                         state="running", calls=0, initial={}, final={}, assessment={})
        self.save()

    def save(self):
        self.meta["elapsed"] = round(time.monotonic()-self.start, 2)
        write(self.path/"status.json", self.meta)

    def reserve(self, n):
        if (self.meta["calls"]+n > self.cfg["max_calls"] or
                time.monotonic()-self.start >= self.cfg["max_seconds"]):
            raise TimeoutError("run budget reached")
        self.meta["calls"] += n
        self.save()

    def log(self, tag, metrics, **data):
        write(self.path/(tag+".json"), dict(metrics=metrics, **data))
        with (self.path/"metrics.jsonl").open("a", encoding="utf8") as f:
            print(json.dumps(metrics, allow_nan=False), file=f)
        self.meta.update(last=metrics, current=None)
        self.save()
        print(json.dumps(metrics), flush=True)

    def evaluate(self, model, seed, k, holdout=False):
        c = self.cfg
        kind = "holdout" if holdout else "dev"
        seeds = c["test_seeds"] if holdout else c["development_seeds"]
        tag = f"{seed}-{kind}-{k:04}"
        self.meta.update(current=tag)
        rows = rollout(self.dll, self.pool, model.eval(), seeds, 168 if holdout else c["horizon"],
                       14803 if holdout else 14802, self.reserve)
        if k:
            first = json.loads((self.path/f"{seed}-{kind}-0000.json").read_bytes())["rows"]
            pairing([(r["seed"], r["steps"]) for r in rows+first])
        metrics = dict(seed=seed, kind=kind, update=k, **screen(rows))
        if k and not holdout:
            prior = max([0]+[point for point in c["checkpoints"] if point < k])
            earlier = json.loads((self.path/f"{seed}-dev-{prior:04}.json").read_bytes())["rows"]
            metrics.update(previous=prior, change=progress_between(earlier, rows))
        self.log(tag, metrics, rows=rows)
        return rows

    def execute(self):
        c = self.cfg
        arms = {}
        if (len(c["seeds"]) != 2 or len(set(c["seeds"])) != 2 or len(c["test_seeds"]) != 8
                or len(c["development_seeds"]) != 8 or not 0 < c["horizon"] < 168
                or len(set(c["test_seeds"]+c["development_seeds"])) != 16
                or min(c["test_seeds"]+c["development_seeds"]) <= c["train_start"]+c["max_calls"]+c["lanes"]):
            raise ValueError("check seed separation")
        with ExitStack() as stack:
            for seed in c["seeds"]:
                model = AgentD(self.cat, self.routes, seed)
                self.meta["initial"][seed] = fingerprint(model)
                opt = torch.optim.Adam(model.parameters(), lr=c["learning_rate"])
                assert not opt.state
                streams = stack.enter_context(Streams(self.dll, self.pool, c, self.reserve))
                arms[seed] = model, opt, streams
                self.evaluate(model, seed, 0)
            assert len(set(self.meta["initial"].values())) == len(arms)
            for k in range(1, c["updates"]+1):
                for seed, (model, opt, streams) in arms.items():
                    tag = f"{seed}-train-{k:04}"
                    self.meta.update(current=tag)
                    model.train()
                    records = [streams.collect(model) for _ in range(c["steps"])]
                    metrics = update(model, opt, records, streams.states(), c)
                    metrics.update(seed=seed, kind="train", update=k)
                    self.log(tag, metrics, transitions=[data for _, data in records])
                    del records
                    if k in c["checkpoints"]:
                        self.evaluate(model, seed, k)
                    if k == c["updates"]:
                        self.meta["final"][seed] = fingerprint(model)
                        torch.save(model.state_dict(), self.path/f"{seed}.pt")
                        self.save()
        for seed, (model, _, _) in arms.items():
            initial = AgentD(self.cat, self.routes, seed)
            assert fingerprint(initial) == self.meta["initial"][seed]
            a = self.evaluate(initial, seed, 0, True)
            b = self.evaluate(model, seed, c["updates"], True)
            assert fingerprint(model) == self.meta["final"][seed]
            self.meta["assessment"][seed] = assess(a, b, c["test_seeds"])
            self.save()
        self.meta["state"] = "done"
        self.save()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["check", "train", "status", "predict", "rebuild149"])
    parser.add_argument("--run", type=Path)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--draw", type=int, default=0)
    args = parser.parse_args()
    cfg = json.loads(CONFIG.read_bytes())
    if args.command == "status":
        last = max(ROOT.glob("run-*/status.json"), key=lambda p:p.stat().st_mtime, default=None)
        if args.run is None and last is None:
            print(json.dumps(dict(state="not_started")))
            return
        latest = args.run or last.parent
        print(json.dumps(json.loads((latest/"status.json").read_bytes()), indent=2))
        return
    devices = setup(cfg)
    if args.command == "rebuild149":
        if args.run or args.input or args.seed is not None or args.draw:
            parser.error("rebuild149 uses only the fixed archived comparison")
        from research.REBUILD149.pairs import verify
        verify(devices, identity(), write)
        return
    if args.command == "check":
        print(json.dumps(dict(**identity(), initial_check=check_initial(cfg, devices)), indent=2))
        return
    if args.command == "predict":
        if not args.run or not args.input or args.seed is None:
            parser.error("predict requires --run --seed --input")
        model = AgentD(*devices[1:], args.seed)
        model.load_state_dict(torch.load(args.run/f"{args.seed}.pt", weights_only=True, map_location="cpu"))
        with np.load(args.input, allow_pickle=False) as data:
            a = model.eval().act(data["obs"], int(data["valid"]), data["frame"], [args.draw])
        print(json.dumps(dict(matrix=a.action.tolist(), path_log_probability=a.logp)))
        return
    if args.run or args.input or args.seed is not None:
        parser.error("training always starts from scratch")
    folder = ROOT/(time.strftime("run-%Y%m%d-%H%M%S-")+secrets.token_hex(3))
    print(folder, flush=True)
    with ThreadPoolExecutor(max_workers=cfg["workers"]) as pool:
        trial = Run(folder, cfg, devices, pool)
        try:
            trial.execute()
        except BaseException as exc:
            trial.meta.update(state="stopped", error=repr(exc))
            trial.save()
            raise
        print(json.dumps(trial.meta["assessment"]))


if __name__ == "__main__":
    main()
