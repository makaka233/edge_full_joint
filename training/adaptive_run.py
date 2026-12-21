"""Training and validation checkpoints for the adaptive deployment policy."""
import json
from pathlib import Path
from hashlib import sha256

import numpy as np
import torch

from agents.deployment.adaptive import AdaptiveAgent
from training.agent_d_run import (ROOT as BASE, CONFIG, compare, identity, layout_digest,
                                  read_catalog, read_routes, save_json, sha, validate, version)

ROOT = BASE.parent/"REBUILD125"


def periods(row):
    area = n = 0
    out = []
    for j, step in enumerate(row["steps"]):
        if j >= 168:
            break
        s = row["steps"][-1] if j == 167 else step
        now = s["report"]["arrived"]
        total = s["risk"]["area"]
        out.append(None if s["risk"]["reason"] or now == n else (total-area)/(now-n))
        area, n = total, now
    return out


def quality(rows):
    values = [periods(r) for r in rows]
    return dict(first=sum(v[0] is not None and v[0] < 1 for v in values),
                continuous=sum(not r["f"] and all(x is not None and x < 1 for x in v)
                               for v, r in zip(values, rows)),
                severe=sum(bool(r["f"]) or any(x is not None and x >= 10 for x in v)
                           for v, r in zip(values, rows)),
                failed=sum(r["f"] for r in rows),
                high=sum(not r["f"] and r["pending"] >= 73350 for r in rows))


def selection(a, b):
    result = compare(a, b)
    old, new = quality(a), quality(b)
    if result["new"] or new["high"] > old["high"] or new["failed"] < old["failed"]:
        pass
    elif new["continuous"] != old["continuous"]:
        result.update(accept=new["continuous"] > old["continuous"], reason="continuous")
    elif new["severe"] != old["severe"]:
        result.update(accept=new["severe"] < old["severe"], reason="severe")
    return dict(result, previous=old, candidate=new)


def signature():
    sig = identity()
    for name in ("agents/deployment/adaptive.py", "training/adaptive_run.py"):
        sig["sources"][name] = sha(Path(name))
    return sig


class Run:
    def __init__(self, sim, folder, cfg):
        validate(cfg)
        self.agent = AdaptiveAgent(read_catalog(sim.dll), read_routes(sim.dll), cfg)
        self.sim, self.folder, self.cfg = sim, folder, cfg
        self.dev = list(range(cfg["dev_first"], cfg["dev_first"]+cfg["dev_size"]))
        self.step = self.best = 0
        self.source = version()

    def save(self):
        path = self.folder/f"policy-{self.step:03d}.pt"
        tmp = path.with_suffix(".tmp")
        torch.save(dict(config=self.cfg, source=self.source, signature=signature(), step=self.step,
                        best=self.best, model=self.agent.save(), digest=layout_digest(self.agent.actor)), tmp)
        tmp.replace(path)
        save_json(self.folder/"latest.json", dict(file=path.name, sha=sha(path), best=self.best))

    @classmethod
    def load(cls, sim, path):
        obj = torch.load(path, map_location="cpu", weights_only=True)
        if obj["signature"] != signature():
            raise ValueError("checkpoint software mismatch")
        run = cls(sim, path.parent, obj["config"])
        run.agent.restore(obj["model"])
        assert layout_digest(run.agent.actor) == obj["digest"]
        run.step, run.best, run.source = obj["step"], obj["best"], obj["source"]
        run.ref = json.loads((run.folder/f"dev-{run.best:03d}.json").read_bytes())["rows"]
        return run

    def evaluate(self):
        trial = self.sim.draw(self.agent, self.dev, stream=125)[0]
        verdict = selection(self.ref, trial) if self.step else dict(accept=True, reason="initial")
        if verdict["accept"]:
            self.ref, self.best = trial, self.step
        save_json(self.folder/f"dev-{self.step:03d}.json",
                  dict(rows=trial, verdict=verdict, metrics=quality(trial)))
        print("dev", self.cfg["seed"], self.step, quality(trial), "kept", self.best,
              "calls", self.sim.calls, flush=True)

    def start(self):
        self.folder.mkdir(parents=True, exist_ok=False)
        self.evaluate()
        self.save()

    def train(self):
        start = self.cfg["train_first"]+self.step*self.cfg["batch"]
        seeds = list(range(start, start+self.cfg["batch"]))
        if set(seeds).intersection(self.dev):
            raise ValueError("training/development overlap")
        rows, paths, outcomes = self.sim.draw(self.agent, seeds, stream=125)
        stats = self.agent.learn(rows, paths, outcomes)
        self.step += 1
        save_json(self.folder/f"train-{self.step:03d}.json",
                  dict(rows=rows, stats=stats, metrics=quality(rows)))
        print("train", self.cfg["seed"], self.step, quality(rows), round(stats["log_odds"], 3),
              "calls", self.sim.calls, flush=True)
        if self.step % 4 == 0:
            self.evaluate()
        self.save()
