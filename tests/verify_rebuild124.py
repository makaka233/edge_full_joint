"""End-to-end REBUILD124 protocol, including checkpoint reload between batches."""
import os
import sys
import json
from pathlib import Path
from threading import Timer
from time import monotonic

import numpy as np
import torch
from training.agent_d_run import (ROOT, CONFIG, Simulation, Trainer, compare,
                                  save_json, sha, setup, version)
from training.environment import Environment


def same(a, b):
    assert type(a) is type(b)
    if isinstance(a, torch.Tensor):
        assert torch.equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            same(a[key], b[key])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            same(x, y)
    else:
        assert a == b


def recovery(trainer, path):
    sim = trainer.sim
    restored = Trainer.load(sim, path)
    same(trainer.checkpoint(), restored.checkpoint())
    with Environment(sim.dll, 124790301, 168, occupancy=True) as env:
        obs = (*env.observe(), env.resources(), 0)
        left, right = [a.act(*obs, np.random.default_rng(124)) for a in (trainer.agent, restored.agent)]
        assert left.logp == right.logp
        np.testing.assert_array_equal(left.action, right.action)
        env.validate_layout(right.action)
    return restored


def reproduction(sim, cfg):
    source = ROOT.parent/"REBUILD122/gat-12201-pre.json"
    assert sha(source) == "efadcfc9fd309cbe682f7b2104dd5a09abad85e5ec4b8b3f1b7b522a997f2eb0"
    control = json.loads(source.read_text())[:2]
    old = Trainer(sim, ROOT/"check", dict(cfg, seed=12201))
    actual = sim.draw(old.agent, [122790101, 122790102], stream=122)[0]
    for a, b in zip(actual, control):
        assert len(a["steps"]) == len(b["steps"])
        for s, t in zip(a["steps"], b["steps"]):
            assert all(s[k] == t[k] for k in ("packed", "lp", "report", "risk", "fingerprint"))
    save_json(ROOT/"control.json", actual)


def main():
    assert __debug__ and sys.argv[1:] == ["rebuild124"]
    start = monotonic()
    sim = Simulation(setup(), limit=440)
    cfg = dict(json.loads(CONFIG.read_text()), train_first=124790001, dev_first=124790101, horizon=2)
    result = dict(sha=version(), config=cfg, models={}, complete=False)
    assert not (ROOT/"control.json").exists()
    reproduction(sim, cfg)
    print("control OK", sim.calls, flush=True)
    def report():
        result.update(seconds=monotonic()-start, calls=sim.calls)
        save_json(ROOT/"manifest.json", result)
        assert sum(f.stat().st_size for f in ROOT.rglob("*") if f.is_file()) < 290_000_000
    report()
    for seed in (12401, 12402):
        folder = ROOT/str(seed)
        trainer = Trainer(sim, folder, dict(cfg, seed=seed))
        trainer = recovery(trainer, trainer.begin())
        logs = result["models"][str(seed)] = dict(batches=[])
        for step in range(1, 5):
            record = trainer.step()
            logs["batches"].append({k: record[k] for k in ("stats", "verdict", "selected")})
            trainer = recovery(trainer, folder/f"batch-{step:05d}.pt")
            report()
    for seed in (12401, 12402):
        folder = ROOT/str(seed)
        sets = []
        for step in (0, 4):
            trainer = Trainer.load(sim, folder/f"batch-{step:05d}.pt")
            rows = sim.draw(trainer.agent, list(range(124790201, 124790217)))[0]
            save_json(folder/f"eval-{step}.json", rows)
            sets.append(rows)
            print("held out", seed, step, "calls", sim.calls, flush=True)
        result["models"][str(seed)]["comparison"] = compare(*sets)
        report()
    result["complete"] = True
    report()
    print("complete", sim.calls, result["seconds"], flush=True)


if __name__ == "__main__":
    guard = Timer(1500, lambda: os._exit(124))
    guard.start()
    try:
        main()
    finally:
        guard.cancel()
