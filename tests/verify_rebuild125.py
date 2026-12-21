"""Single approved run for adaptive deployment, including fixed-layout controls."""
import json
import os
from pathlib import Path
import sys
from threading import Timer
from time import monotonic
from types import SimpleNamespace

import numpy as np
import torch

from training.agent_d_run import (Simulation, Trainer, compare, setup, version, sha,
                                  save_json, layout_digest)
from training.adaptive_run import BASE, ROOT, CONFIG, Run, quality, selection


class Hold:
    """Only for the physical intervention. First action comes from the policy."""
    def __init__(self, agent):
        self.cfg = agent.cfg
        self.agent = agent

    def act(self, obs, valid, frame, period, rng, actor=None):
        if period == 0:
            return self.agent.act(obs, valid, frame, period, rng, actor)
        x = np.ascontiguousarray(obs[6144:6848].reshape(22, 32), np.uint8)
        return SimpleNamespace(action=x, logp=0.)


def first(a, b):
    compare(a, b)
    for x, y in zip(a, b):
        assert x["steps"][0] == y["steps"][0]


def reference(sim, seed):
    folder = BASE/str(seed)
    path = folder/"batch-00004.pt"
    proof = Path("research/REBUILD124/EVIDENCE.md").read_text(encoding="utf8")
    for f in (path, folder/"eval-4.json"):
        assert sha(f) in proof
    return Trainer.load(sim, path).agent


def main():
    assert __debug__ and sys.argv[1:] == ["rebuild125"]
    assert not (ROOT/"manifest.json").exists()
    start = monotonic()
    sim = Simulation(setup(), limit=1048)
    meta = dict(sha=version(), done=False, held={}, comparisons={})
    def save():
        meta.update(calls=sim.calls, seconds=monotonic()-start)
        save_json(ROOT/"manifest.json", meta)
        assert sum(p.stat().st_size for p in ROOT.rglob("*") if p.is_file()) < 480000000
    save()
    for seed in (12401, 12402):
        old = reference(sim, seed)
        prev = json.loads((BASE/str(seed)/"eval-4.json").read_bytes())
        rows = sim.draw(Hold(old), [r["seed"] for r in prev])[0]
        first(prev, rows)
        save_json(ROOT/f"hold-{seed}.json", rows)
        meta["held"][seed] = selection(prev, rows)
        print("hold", seed, quality(prev), quality(rows), "calls", sim.calls, flush=True)
        save()
    for seed in (12401, 12402):
        cfg = dict(json.loads(CONFIG.read_text()), horizon=2, seed=seed, value_steps=10,
                   train_first=125790001, dev_first=125790101)
        run = Run(sim, ROOT/str(seed), cfg)
        run.start()
        for j in range(12):
            run.train()
            if run.step % 4 == 0:
                loaded = Run.load(sim, run.folder/f"policy-{run.step:03d}.pt")
                assert loaded.ref == run.ref and loaded.best == run.best
                assert layout_digest(loaded.agent.actor) == layout_digest(run.agent.actor)
                run = loaded
            save()
    for seed in (12401, 12402):
        folder = ROOT/str(seed)
        chosen = Run.load(sim, folder/"policy-012.pt").best
        best = Run.load(sim, folder/f"policy-{chosen:03d}.pt").agent
        init = Run.load(sim, folder/"policy-000.pt").agent
        old = reference(sim, seed)
        result = meta["comparisons"][seed] = dict(best=chosen)
        for horizon, labels in ((2, ("old", "init", "best", "fresh")), (6, ("old", "best", "hold"))):
            group = {}
            seeds = list(range(125790201,125790217) if horizon == 2 else range(125790301,125790307))
            for tag in labels:
                best.mode = "fresh" if tag == "fresh" else "policy"
                model = dict(old=old, init=init, best=best, fresh=best, hold=Hold(best))[tag]
                model.cfg["horizon"] = horizon
                rows = sim.draw(model, seeds, stream=125)[0]
                save_json(folder/f"eval-{horizon}-{tag}.json", rows)
                group[tag] = rows
                if tag != "old":
                    compare(group["old"], rows)
                if tag in ("hold", "fresh"):
                    first(group["best"], rows)
                print("eval", seed, horizon, tag, quality(rows), "calls", sim.calls, flush=True)
                save()
            result[horizon] = {k:selection(v, group["best"]) for k,v in group.items() if k != "best"}
            save()
    meta["done"] = True
    save()
    print("complete", sim.calls, meta["seconds"], flush=True)


if __name__ == "__main__":
    guard = Timer(2400, lambda: os._exit(124))
    guard.start()
    try:
        main()
    finally:
        guard.cancel()
