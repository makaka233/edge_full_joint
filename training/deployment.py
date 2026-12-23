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
from training.environment import CURRENT_ENGINE, OBSERVER, Environment, load_library, read_catalog, read_routes
from training import flow_checks
from training.learning import update
from training.rollout import Streams, assess, observe, rollout, screen, pairing, progress_between

ROOT = Path("runs/results/REBUILD151")
CONFIG = Path("configs/deployment.json")
FLOW_CONFIG = Path("configs/flow.json")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def identity():
    paths = [CONFIG, *sorted(Path("training").glob("*.py")),
             *sorted(Path("agents/deployment").glob("*.py"))]
    paths.extend([FLOW_CONFIG, OBSERVER])
    return dict(commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                source={p.resolve().relative_to(Path.cwd()).as_posix():sha(p) for p in paths}, engine=sha(CURRENT_ENGINE),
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


def optimizer_for(model, cfg):
    base = [p for k, p in model.named_parameters() if not k.startswith("traffic.")]
    return torch.optim.Adam([dict(params=base), dict(params=model.traffic.parameters(),
                            lr=cfg["traffic_rate"])], lr=cfg["learning_rate"])


def planned_calls(cfg):
    # Each lane can finish at most six episodes with <= 1024 decisions.
    t = cfg["updates"]*cfg["steps"]-cfg["updates"]//cfg["short_every"]
    per_model = (cfg["lanes"]*(t + 3*(t//168))
                 + len(cfg["development_seeds"])*(1+len(cfg["checkpoints"]))*cfg["horizon"]
                 + 2*len(cfg["test_seeds"])*171 + len(cfg["probe_seeds"])*(3*cfg["horizon"] + 2*7) + 4)
    return len(cfg["seeds"])*per_model


@torch.no_grad()
def check_initial(cfg, devices):
    """Exercise the native cold-start boundary without calling step or training."""
    dll, catalog, routes = devices
    seeds = cfg["development_seeds"]
    diagnostics = {}
    with ExitStack() as stack:
        envs = [stack.enter_context(Environment(dll, s, 168, occupancy=True)) for s in seeds]
        states = [observe(env) for env in envs]
        if any(s.valid != 0 for s in states):
            raise ValueError("initial history should be empty")
        for seed in cfg["seeds"]:
            model = AgentD(catalog, routes, seed).eval()
            actions, decision = sample(model, states)
            if not (torch.isfinite(decision.value).all() and torch.isfinite(decision.logp).all()):
                raise ArithmeticError("invalid initial policy output")
            for env, action in zip(envs, actions, strict=True):
                env.validate_layout(action.action)
                single = model.act(*env.observe(), env.resources())
                np.testing.assert_array_equal(single.action, action.action)
            diagnostics[seed] = dict(copies=[int(a.action.sum()) for a in actions],
                                     single=[int((a.action.sum(1)==1).sum()) for a in actions],
                                     missing=[item["missing"] for item in decision.diagnostics],
                                     conflicts=[item["conflicts"] for item in decision.diagnostics])
        if any(env.report().time != 0 for env in envs):
            raise RuntimeError("preflight advanced the simulation")
    return dict(scenes=len(seeds), layouts=len(seeds)*len(cfg["seeds"]), simulation_seconds=0,
                direct=diagnostics)


class Run:
    def __init__(self, folder, cfg, devices, pool):
        self.path, self.cfg, self.pool = folder, cfg, pool
        self.dll, self.cat, self.routes = devices
        self.train_dll = flow_checks.observer(cfg, devices, sha)
        folder.mkdir(parents=True, exist_ok=False)
        self.start = time.monotonic()
        self.meta = dict(version=identity(), config=cfg, pid=os.getpid(), started=time.time(),
                         state="running", calls=0, initial={}, final={}, assessment={})
        self.save()

    def save(self):
        self.meta["elapsed"] = round(time.monotonic()-self.start, 2)
        self.meta["remaining_s"] = max(0, self.cfg["max_seconds"]-self.meta["elapsed"])
        write(self.path/"status.json", self.meta)

    def reserve(self, n):
        if (self.meta["calls"]+n > self.cfg["max_calls"] or
                time.monotonic()-self.start >= self.cfg["max_seconds"]):
            raise TimeoutError("run budget reached")
        self.meta["calls"] += n
        self.save()

    def log(self, tag, metrics, **data):
        if sum(f.stat().st_size for f in self.path.iterdir()) > 900_000_000:
            raise RuntimeError("output budget")
        write(self.path/(tag+".json"), dict(metrics=metrics, **data))
        with (self.path/"metrics.jsonl").open("a", encoding="utf8") as f:
            print(json.dumps(metrics, allow_nan=False), file=f)
        self.meta.update(last=metrics, current=None)
        if metrics["kind"] == "train":
            self.meta["updates_by_seed"][metrics["seed"]] = metrics["update"]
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
        metrics = dict(seed=seed, kind=kind, update=k, decoder="direct", **screen(rows))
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
        ids = c["test_seeds"]+c["development_seeds"]+c["probe_seeds"]
        if (len(set(ids)) != 24 or min(ids) <= c["train_start"]+c["max_calls"]+c["lanes"]
                or c["updates"] != 256 or c["workers"] > 16 or c["max_calls"] > 22800
                or planned_calls(c) > c["max_calls"] or c["max_seconds"] > 18000):
            raise ValueError("unexpected training protocol")
        self.meta.update(observer_checks={}, decoder_comparison={}, planned_max=planned_calls(c),
                         updates_by_seed={s: 0 for s in c["seeds"]})
        pending = dict.fromkeys(c["seeds"])
        credited = dict.fromkeys(c["seeds"], 0)
        with ExitStack() as stack:
            for seed in c["seeds"]:
                model = AgentD(self.cat, self.routes, seed)
                self.meta["initial"][seed] = fingerprint(model)
                opt = optimizer_for(model, c)
                assert not opt.state
                streams = stack.enter_context(Streams(self.train_dll, self.pool, c, self.reserve))
                arms[seed] = model, opt, streams
                rows = self.evaluate(model, seed, 0)
                self.meta["observer_checks"][seed] = flow_checks.verify_observer(
                    self.train_dll, rows, self.reserve)
                self.save()
            assert len(set(self.meta["initial"].values())) == len(arms)
            for k in range(1, c["updates"]+1):
                for seed, (model, opt, streams) in arms.items():
                    tag = f"{seed}-train-{k:04}"
                    self.meta.update(current=tag)
                    model.train()
                    steps = c["steps"]-int(k % c["short_every"] == 0)
                    records = [streams.collect(model) for _ in range(steps)]
                    metrics, pending[seed] = update(model, opt, records, streams.states(), c,
                                                    pending[seed], final=k == c["updates"])
                    credited[seed] += metrics["credited"]
                    expected = c["lanes"]*(k*c["steps"]-k//c["short_every"]-int(k < c["updates"]))
                    if credited[seed] != expected:
                        raise ArithmeticError("decision accounting")
                    metrics.update(credited_total=credited[seed], decisions=steps*c["lanes"])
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
        for seed, (model, _, _) in arms.items():
            self.meta["decoder_comparison"][seed] = flow_checks.compare_decoders(
                self, AgentD(self.cat, self.routes, seed), model, seed)
            assert fingerprint(model) == self.meta["final"][seed]
            self.save()
        self.meta["evidence"] = {
            seed: flow_checks.review(self.path, seed, self.meta["assessment"][seed],
                                     self.meta["decoder_comparison"][seed])
            for seed in arms}
        self.meta["state"] = "done"
        self.save()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["check", "train", "status", "predict", "audit"])
    parser.add_argument("--run", type=Path)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--input", type=Path)
    args = parser.parse_args()
    cfg = json.loads(CONFIG.read_bytes()) | json.loads(FLOW_CONFIG.read_bytes())
    root = ROOT
    if args.command in ("status", "audit"):
        last = max(root.glob("run-*/status.json"), key=lambda p:p.stat().st_mtime, default=None)
        if args.run is None and last is None:
            print(json.dumps(dict(state="not_started")))
            return
        latest = args.run or last.parent
        status = json.loads((latest/"status.json").read_bytes())
        if args.command == "audit":
            if not __debug__:
                parser.error("enable assertions for audit")
            if latest.resolve().parent != root.resolve():
                parser.error("audit requires a run in runs/results/REBUILD151")
            status = flow_checks.audit(latest, status)
            write(latest/"audit.json", status)
            (latest/"curves.html").write_text(flow_checks.curves(status), encoding="utf8")
        print(json.dumps(status, indent=2))
        return
    devices = setup(cfg)
    if args.command == "check":
        result = dict(**identity(), initial_check=check_initial(cfg, devices), planned_max=planned_calls(cfg))
        dll = flow_checks.observer(cfg, devices, sha)
        result["observer"] = flow_checks.check_observer(cfg, devices, dll, AgentD)
        print(json.dumps(result, indent=2))
        return
    if args.command == "predict":
        if not args.run or not args.input or args.seed is None:
            parser.error("predict requires --run --seed --input")
        model = AgentD(*devices[1:], args.seed)
        model.load_state_dict(torch.load(args.run/f"{args.seed}.pt", weights_only=True, map_location="cpu"))
        meta = json.loads((args.run/"status.json").read_bytes())
        if meta["final"].get(str(args.seed)) != fingerprint(model):
            raise ValueError("model fingerprint mismatch")
        with np.load(args.input, allow_pickle=False) as data:
            a = model.eval().act(data["obs"], int(data["valid"]), data["frame"])
        print(json.dumps(dict(matrix=a.action.tolist(), exploration_trace_logp=a.logp)))
        return
    if args.run or args.input or args.seed is not None:
        parser.error("training always starts from scratch")
    if any(root.glob("run-*")):
        parser.error("REBUILD151 run already exists. No automatic rerun or resume.")
    folder = root/(time.strftime("run-%Y%m%d-%H%M%S-")+secrets.token_hex(3))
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
