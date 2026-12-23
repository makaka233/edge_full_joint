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
from training.learning import Eligibility, update
from training.rollout import Streams, assess, observe, rollout, screen, pairing, progress_between

ROOT = Path("runs/results/REBUILD154")
CONFIG = Path("configs/deployment.json")
FLOW_CONFIG = Path("configs/flow.json")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def identity(flow=False):
    paths = [CONFIG, *sorted(Path("training").glob("*.py")),
             *sorted(Path("agents/deployment").glob("*.py"))]
    if flow:
        paths.extend([FLOW_CONFIG, OBSERVER, flow_checks.REFERENCE, flow_checks.REGRESSION])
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


def planned_calls(c):
    steps = c["updates"]*c["steps"]-c["updates"]//8
    train = c["lanes"]*(steps+3*(steps//168))
    dev = len(c["development_seeds"])*(1+len(c["checkpoints"]))*c["horizon"]
    tests = 2*len(c["test_seeds"])*171
    probes = len(c["probe_seeds"])*(2*c["horizon"]+3*8-1)
    return len(c["seeds"])*(train+dev+tests+probes+4)


def validate_protocol(c):
    ids = c["test_seeds"]+c["development_seeds"]+c["probe_seeds"]
    train = range(c["train_start"],c["train_start"]+c["max_calls"]+c["lanes"])
    if (any(len(c[k])!=8 for k in ("development_seeds","test_seeds","probe_seeds"))
            or len(set(ids))!=24 or any(i in train for i in ids)
            or c["seeds"]!=[148101,148102] or c["test_seeds"]!=list(range(148300001,148300009))
            or c["updates"]!=256 or c["steps"]!=4 or c["lanes"]!=8 or c["horizon"]!=4
            or c["gamma"]!=0.5 or c["gae_lambda"]!=0.95 or not c["flow"] or c["workers"]>16
            or planned_calls(c)>c["max_calls"] or c["max_calls"]>22800 or c["max_seconds"]>18000):
        raise ValueError("unexpected training protocol")


def optimizer_for(model, cfg):
    if not model.flow_enabled:
        return torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"])
    controls = ("control.", "flow_count.", "flow_location.")
    base = [p for k, p in model.named_parameters() if not k.startswith((*controls, "traffic."))]
    flow_policy = [p for k, p in model.named_parameters() if k.startswith(controls)]
    return torch.optim.Adam([dict(params=base), dict(params=flow_policy, lr=cfg["control_rate"]),
                             dict(params=model.traffic.parameters(), lr=cfg["traffic_rate"])],
                            lr=cfg["learning_rate"])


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
            model = AgentD(catalog, routes, seed, flow=cfg.get("flow", False)).eval()
            actions, decision = sample(model, states, [[14802, s, 0] for s in seeds])
            if not (torch.isfinite(decision.value).all() and torch.isfinite(decision.logp).all()):
                raise ArithmeticError("invalid initial policy output")
            diagnostics[seed] = dict(copies=decision.matrix.sum((1,2)).tolist(),
                                     single=decision.matrix.sum(2).eq(1).sum(1).tolist(),
                                     available=decision.available.tolist())
            diagnostics[seed]["initial_sha256"] = flow_checks.check_cold(seed,decision.matrix.numpy())
            for env, action in zip(envs, actions, strict=True):
                env.validate_layout(action.action)
        if any(env.report().time != 0 for env in envs):
            raise RuntimeError("preflight advanced the simulation")
    return dict(scenes=len(seeds), layouts=len(seeds)*len(cfg["seeds"]), simulation_seconds=0, raw=diagnostics)


class Run:
    def __init__(self, folder, cfg, devices, pool):
        self.path, self.cfg, self.pool = folder, cfg, pool
        self.dll, self.cat, self.routes = devices
        self.flow = cfg.get("flow", False)
        self.train_dll = flow_checks.observer(cfg, devices, sha) if self.flow else self.dll
        folder.mkdir(parents=True, exist_ok=False)
        self.start = time.monotonic()
        self.meta = dict(version=identity(self.flow), config=cfg, pid=os.getpid(), started=time.time(),
                         state="running", calls=0, initial={}, final={}, assessment={})
        self.save()

    def save(self):
        self.meta["elapsed"] = round(time.monotonic()-self.start, 2)
        if self.flow:
            self.meta["remaining_s"] = max(0, self.cfg["max_seconds"]-self.meta["elapsed"])
        write(self.path/"status.json", self.meta)

    def reserve(self, n):
        if (self.meta["calls"]+n > self.cfg["max_calls"] or
                time.monotonic()-self.start >= self.cfg["max_seconds"]):
            raise TimeoutError("run budget reached")
        self.meta["calls"] += n
        self.save()

    def log(self, tag, metrics, **data):
        if self.flow and sum(f.stat().st_size for f in self.path.iterdir()) > 900_000_000:
            raise RuntimeError("output budget")
        write(self.path/(tag+".json"), dict(metrics=metrics, **data))
        with (self.path/"metrics.jsonl").open("a", encoding="utf8") as f:
            print(json.dumps(metrics, allow_nan=False), file=f)
        self.meta.update(last=metrics, current=None)
        if self.flow and metrics["kind"] == "train":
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
        metrics = dict(seed=seed, kind=kind, update=k, **screen(rows))
        from training.deployment_feedback import population_accounting
        metrics.update(accounting=population_accounting(rows),
                       weighted_s_population="window_or_settled_episodes_only")
        if not k and not holdout:
            from training.rollout import unpack
            flow_checks.check_cold(seed,np.stack([unpack(row["steps"][0]["packed"]) for row in rows]))
        if k and not holdout:
            prior = max([0]+[point for point in c["checkpoints"] if point < k])
            earlier = json.loads((self.path/f"{seed}-dev-{prior:04}.json").read_bytes())["rows"]
            metrics.update(previous=prior, change=progress_between(earlier, rows))
        self.log(tag, metrics, rows=rows)
        return rows

    def execute(self):
        c = self.cfg
        arms = {}
        validate_protocol(c)
        self.meta.update(observer_checks={}, comparison148={}, ablation={}, sampling={},
                         planned_max=planned_calls(c),updates_by_seed={s:0 for s in c["seeds"]})
        with ExitStack() as stack:
            for seed in c["seeds"]:
                model = AgentD(self.cat, self.routes, seed, flow=self.flow)
                self.meta["initial"][seed] = fingerprint(model)
                opt = optimizer_for(model, c)
                assert not opt.state
                streams = stack.enter_context(Streams(self.train_dll, self.pool, c, self.reserve))
                arms[seed] = model, opt, streams, Eligibility(model)
                rows = self.evaluate(model, seed, 0)
                if self.flow:
                    self.meta["observer_checks"][seed] = flow_checks.verify_observer(
                        self.train_dll, rows, self.reserve)
                    self.save()
            assert len(set(self.meta["initial"].values())) == len(arms)
            for k in range(1, c["updates"]+1):
                for seed, (model, opt, streams, eligibility) in arms.items():
                    tag = f"{seed}-train-{k:04}"
                    self.meta.update(current=tag)
                    model.train()
                    steps = c["steps"] - int(k%8==0)
                    records = [streams.collect(model) for _ in range(steps)]
                    metrics = update(model, opt, records, streams.states(), c, eligibility=eligibility,
                                     final=k==c["updates"],next_clock=streams.clocks,audit_index=k)
                    metrics.update(seed=seed, kind="train", update=k)
                    self.log(tag, metrics, transitions=[data for _, data in records])
                    del records
                    if k in c["checkpoints"]:
                        self.evaluate(model, seed, k)
                    if k == c["updates"]:
                        self.meta["final"][seed] = fingerprint(model)
                        torch.save(model.state_dict(), self.path/f"{seed}.pt")
                        self.save()
        for seed, (model, _, _, _) in arms.items():
            initial = AgentD(self.cat, self.routes, seed, flow=self.flow)
            assert fingerprint(initial) == self.meta["initial"][seed]
            a = self.evaluate(initial, seed, 0, True)
            b = self.evaluate(model, seed, c["updates"], True)
            assert fingerprint(model) == self.meta["final"][seed]
            self.meta["assessment"][seed] = assess(a, b, c["test_seeds"])
            if self.flow:
                self.meta["comparison148"][seed] = flow_checks.compare_reference(seed, b)
            self.save()
        if self.flow:
            for seed, (model, _, _, _) in arms.items():
                self.meta["ablation"][seed] = flow_checks.ablation(self, model, seed)
                initial = AgentD(self.cat,self.routes,seed,flow=True)
                assert fingerprint(initial)==self.meta["initial"][seed]
                self.meta["sampling"][seed] = flow_checks.probes(self,initial.eval(),model,seed)
                assert fingerprint(model) == self.meta["final"][seed]
                self.save()
        self.meta.update(state="auditing", current="audit")
        self.save()
        # Do not publish "done" while the final audit is still missing.
        result = flow_checks.audit(self.path, dict(self.meta, state="done"))
        write(self.path/"audit.json", result)
        self.meta.update(state="done", current=None, conclusion=result["conclusion"],
                         comparison150={key: entry["comparison150"] for key, entry in result["results"].items()})
        self.save()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["check", "train", "status", "predict", "audit", "accounting"])
    parser.add_argument("--run", type=Path)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--draw", type=int, default=0)
    parser.add_argument("--flow", action="store_true", help="compatibility flag, flow is always enabled")
    args = parser.parse_args()
    if args.command == "accounting":
        if args.input is None or args.run or args.seed is not None or args.draw:
            parser.error("accounting requires --input containing saved evaluation rows")
        from training.deployment_feedback import population_accounting
        saved = json.loads(args.input.read_bytes())
        result = population_accounting(saved["rows"])
        result.update(input=str(args.input), input_sha256=sha(args.input),
                      audit_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip())
        print(json.dumps(result, indent=2))
        return
    cfg = json.loads(CONFIG.read_bytes()) | json.loads(FLOW_CONFIG.read_bytes())
    root = ROOT
    if args.command in ("status","audit"):
        last = max(root.glob("run-*/status.json"), key=lambda p:p.stat().st_mtime, default=None)
        if args.run is None and last is None:
            print(json.dumps(dict(state="not_started")))
            return
        latest = args.run or last.parent
        status = json.loads((latest/"status.json").read_bytes())
        if args.command=="audit":
            if not __debug__ or latest.resolve().parent!=ROOT.resolve():
                parser.error("audit requires the original REBUILD154 results directory and assertions")
            status = flow_checks.audit(latest,status)
            write(latest/"audit.json",status)
        print(json.dumps(status,indent=2))
        return
    validate_protocol(cfg)
    devices = setup(cfg)
    if args.command=="check":
        result = dict(**identity(True),initial_check=check_initial(cfg,devices),planned_max=planned_calls(cfg))
        dll = flow_checks.observer(cfg, devices, sha)
        result["observer"] = flow_checks.check_observer(cfg,devices,dll,AgentD)
        print(json.dumps(result,indent=2))
        return
    if args.command == "predict":
        if not args.run or not args.input or args.seed is None:
            parser.error("predict requires --run --seed --input")
        model = AgentD(*devices[1:], args.seed, flow=True)
        model.load_state_dict(torch.load(args.run/f"{args.seed}.pt", weights_only=True, map_location="cpu"))
        status = json.loads((args.run/"status.json").read_bytes())
        if fingerprint(model)!=status["final"].get(str(args.seed)):
            raise ValueError("wrong inference weights")
        with np.load(args.input, allow_pickle=False) as data:
            a = model.eval().act(data["obs"], int(data["valid"]), data["frame"], [args.draw])
        print(json.dumps(dict(matrix=a.action.tolist(), path_log_probability=a.logp)))
        return
    if args.run or args.input or args.seed is not None or args.draw:
        parser.error("training always starts from scratch")
    if any(root.glob("run-*")):
        parser.error("Existing REBUILD154 run. No restart or resume.")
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
        print(json.dumps(dict(state="done",assessment=trial.meta["assessment"],
                              audit=trial.meta["conclusion"],path=str(folder))))


if __name__ == "__main__":
    main()
