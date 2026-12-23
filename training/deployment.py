"""Entry point. Training always creates new models and a new run directory."""
import argparse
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
from training.environment import CURRENT_ENGINE, load_library, read_catalog, read_routes
from training.learning import update, update_block
from training.rollout import assess, rollout, screen, pairing

ROOT = Path("runs/results/REBUILD147")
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

    def unit(self, model, seed, kind, k, seeds, count, horizon, optimizer=None):
        name = f"{seed}-{kind}-{k:03}"
        self.meta.update(current=name)
        begin = time.monotonic()
        def progress(step, logs):
            self.meta["period"] = step
            if step % 12 == 0:
                self.save()
        self.meta["period"] = 0
        training = optimizer is not None
        model.train(training)
        blocks = []
        def consume(logs, keys, samples, start):
            result = update_block(model, optimizer, logs, keys, samples, start, count)
            blocks.append(dict(period=start+1, **result))
            self.meta["latest_block"] = blocks[-1]
        rows, tapes = rollout(self.dll, self.pool, model, seeds, count, horizon,
                              {"train":14701, "dev":14702, "eval":14703, "stream":14704,
                               "holdout":14705}[kind],
                              self.reserve, record=training, progress=progress,
                              on_block=consume if kind=="stream" else None)
        metrics = screen(rows)
        metrics.update(seed=seed, kind=kind, batch=k, horizon=horizon)
        if blocks:
            metrics.update(updates=sum(b["updated"] for b in blocks),
                           complete_history=sum(b["complete_history"] for b in blocks),
                           priority=model.priority.weight.detach().tolist())
        elif training:
            metrics.update(update(model, optimizer, rows, tapes, horizon, count))
        metrics["seconds"] = round(time.monotonic()-begin, 3)
        write(self.path/(name+".json"), dict(metrics=metrics, rows=rows, blocks=blocks))
        self.meta.update(last=metrics, current=None)
        with (self.path/"metrics.jsonl").open("a", encoding="utf8") as f:
            print(json.dumps(metrics, allow_nan=False), file=f)
        self.save()
        print(json.dumps(metrics), flush=True)
        return rows

    def execute(self):
        c = self.cfg
        arms = {}
        for seed in c["seeds"]:
            agent = AgentD(self.cat, self.routes, seed)
            self.meta["initial"][seed] = fingerprint(agent)
            shared = [p for name,p in agent.named_parameters() if not name.startswith("priority.")]
            opt = torch.optim.Adam([dict(params=shared, lr=c["learning_rate"]),
                                    dict(params=agent.priority.parameters(), lr=c["order_rate"])])
            assert not opt.state
            arms[seed] = agent, opt
        assert len(set(self.meta["initial"].values())) == len(c["seeds"])
        for k in range(c["batches"]+1):
            for seed, (agent, opt) in arms.items():
                if k:
                    start = c["train_start"] + c["scenes"]*(k-1)
                    stream = k > c["single_period_batches"]
                    if stream:
                        opt.param_groups[0]["lr"] = c["stream_rate"]
                    self.unit(agent, seed, "stream" if stream else "train", k,
                              range(start, start+c["scenes"]), c["repeats"], 168 if stream else 1, opt)
                if k in c["checkpoints"]:
                    start = c["development_start"]
                    rows = self.unit(agent, seed, "dev", k, range(start, start+8), 1, c["horizon"])
                    if k:
                        paired = json.loads((self.path/f"{seed}-dev-000.json").read_bytes())["rows"]
                        pairing([(r["seed"],r["steps"]) for r in rows+paired])
        for seed, (agent, _) in arms.items():
            self.meta["final"][seed] = fingerprint(agent)
            torch.save(agent.state_dict(), self.path/f"{seed}.pt")
        for kind, seeds in (("eval", c["test_seeds"]), ("holdout", c["holdout_seeds"])):
            results = {}
            for seed, (agent, _) in arms.items():
                initial = AgentD(self.cat, self.routes, seed)
                assert fingerprint(initial) == self.meta["initial"][seed]
                a = self.unit(initial, seed, kind, 0, seeds, 1, 168)
                b = self.unit(agent, seed, kind, c["batches"], seeds, 1, 168)
                assert fingerprint(agent) == self.meta["final"][seed]
                results[seed] = assess(a, b, seeds)
                self.meta["assessment"][kind] = results
                self.save()
        self.meta["state"] = "done"
        self.save()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["check", "train", "status", "predict"])
    parser.add_argument("--run", type=Path)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--draw", type=int, default=0)
    args = parser.parse_args()
    cfg = json.loads(CONFIG.read_bytes())
    if args.command == "status":
        latest = args.run or max(ROOT.glob("run-*/status.json"), key=lambda p:p.stat().st_mtime).parent
        print(json.dumps(json.loads((latest/"status.json").read_bytes()), indent=2))
        return
    devices = setup(cfg)
    if args.command == "check":
        print(json.dumps(identity(), indent=2))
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
