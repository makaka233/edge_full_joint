"""REBUILD126: paired, instrumented training with the frozen REBUILD125 learner."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import json
import os
from pathlib import Path
from threading import Timer
from time import monotonic

import numpy as np
import torch

from agents.deployment.adaptive import choose
from agents.deployment.agent_d import targets
from training.adaptive_run import ROOT as PREVIOUS, Run, quality, signature
from training.agent_d_run import Simulation, compare, layout_digest, save_json, setup, sha, version

ROOT = PREVIOUS.parent / "REBUILD126"
SEEDS = (12401, 12402)
MODES = ("prior", "zero")
TESTS = ("init", "last", "best", "scramble", "fresh", "fresh_scramble")
TEST = list(range(126790601,126790625))
MODELS = {}


def read(path):
    return json.loads(path.read_bytes())


def replay():
    sim = Simulation(setup(), limit=8)
    proof = Path("research/REBUILD125/EVIDENCE.md").read_text(encoding="utf8")
    for seed in SEEDS:
        folder = PREVIOUS/str(seed)
        path = folder/"eval-2-best.json"
        checkpoint = folder/f"policy-{read(folder/'latest.json')['best']:03d}.pt"
        assert sha(path) in proof and sha(checkpoint) in proof
        ref = read(path)[:2]
        agent = Run.load(sim, checkpoint).agent
        rows, paths, _ = sim.draw(agent, [r["seed"] for r in ref], stream=125)
        assert rows == ref
        for steps in paths:
            for t in steps:
                lp = choose(agent.actor,t.inputs,t.caps,action=t.action)[1]
                assert abs(lp.item()-t.logp) < 1e-8
        save_json(ROOT/f"replay-{seed}.json", rows)
    return sim.calls


def permute(obs, frame):
    """Shift visible CPU rates and node-located histories, never capacities or the engine."""
    out, view = obs.copy(), frame.copy()
    view[:32] = np.roll(frame[:32], 16)
    for start in (0, 7016):
        data = obs[start:start+6144].reshape(24,32,8)
        out[start:start+6144] = np.roll(data,16,axis=1).reshape(-1)
    return out, view


class Probe:
    def __init__(self, agent, tag):
        self.agent = agent
        self.cfg = agent.cfg
        self.tag = tag
        self.agent.mode = "fresh" if tag.startswith("fresh") else "policy"

    def act(self, obs, valid, frame, period, rng, actor=None):
        if self.tag == "scramble" or (period and self.tag == "fresh_scramble"):
            obs, frame = permute(obs, frame)
        return self.agent.act(obs, valid, frame, period, rng, actor)


@torch.no_grad()
def predictions(agent, paths, results):
    y = targets(results)
    data = []
    for traj, truth in zip(paths, y):
        pred = agent.value(torch.stack([t.features for t in traj]))
        assert torch.isfinite(pred).all()
        data.append(dict(pred=pred.tolist(), truth=truth.tolist()))
    return data


def norm_by_group(net, before, updated):
    groups = {"history": [], "attention": [], "other_graph": [], "distribution": []}
    for name, p in net.named_parameters():
        key = ("history" if name.startswith(("graph.history.", "graph.access.")) else
               "attention" if name.startswith(("graph.host.", "graph.compete.")) else
               "other_graph" if name.startswith("graph.") else "distribution")
        grad = p.grad.detach() if updated else torch.zeros_like(p)
        groups[key].append((grad.square().sum().item(), (p.detach()-before[name]).square().sum().item()))
    return {key: np.sqrt(np.sum(g,axis=0)).tolist() for key,g in groups.items()}


def initialize(mode, end):
    # The process pool has a single worker per arm. No shared RNG or engine state.
    timer = Timer(max(0.,end-monotonic()),lambda:os._exit(124))
    timer.daemon = True
    timer.start()
    sim = Simulation(setup(), limit=2528)
    for seed in SEEDS:
        cfg = dict(read(Path("configs/agent_d125.json")), seed=seed, step_length=.01,
                   train_first=126790001, dev_first=126790501)
        assert cfg["workers"]==cfg["batch"]==cfg["dev_size"]==8
        assert cfg["horizon"]==2 and cfg["value_steps"]==10
        run = Run(sim, ROOT/f"{seed}-{mode}",cfg)
        if mode == "zero":
            with torch.no_grad():
                run.agent.actor.spread.zero_()
                run.agent.actor.retain.zero_()
        MODELS[seed] = run
    return [(layout_digest(run.agent.actor.graph), layout_digest(run.agent.value)) for run in MODELS.values()]


def sample(seed, j):
    run = MODELS[seed]
    assert run.step+1 == j
    first = run.cfg["train_first"]+8*(j-1)
    run.buffer = run.sim.draw(run.agent, list(range(first,first+8)), stream=125)
    return run.buffer[0]


def update(seed, j):
    run = MODELS[seed]
    if j == 0:
        run.start()
    else:
        rows, paths, results = run.buffer
        del run.buffer
        agent = run.agent
        estimates = predictions(agent, paths, results)
        before = {name:p.detach().clone() for name,p in agent.actor.named_parameters()}
        stats = agent.learn(rows, paths, results)
        stats["norms_by_group"] = norm_by_group(agent.actor,before,stats["updated"])
        stats["first_variance"] = float(np.var([r["steps"][0]["risk"]["area"]/
                                                r["steps"][0]["report"]["arrived"] for r in rows]))
        run.step += 1
        assert run.step == j
        save_json(run.folder/f"train-{j:03d}.json",
                  dict(rows=rows,stats=stats,metrics=quality(rows),predictions=estimates))
        if j%4 == 0:
            run.evaluate()
        run.save()
        if j%12 == 0:
            loaded = Run.load(run.sim, run.folder/f"policy-{j:03d}.pt")
            assert loaded.ref == run.ref and loaded.best == run.best
            assert layout_digest(loaded.agent.value) == layout_digest(agent.value)
            MODELS[seed] = loaded
    dev = read(run.folder/f"dev-{j:03d}.json")["rows"] if j%4 == 0 else None
    return run.sim.calls,run.best,dev


@torch.no_grad()
def evaluate(seed, tag):
    run = MODELS[seed]
    number = {"init":0,"last":48}.get(tag,run.best)
    agent = Run.load(run.sim,run.folder/f"policy-{number:03d}.pt").agent
    rows,paths,results = run.sim.draw(Probe(agent,tag),TEST,stream=125)
    # Exact log probabilities for all actual actions and the same actions
    # under the opposite input treatment. No extra environment calls.
    audit = []
    for traj in paths:
        items = []
        for t in traj:
            hist,old,node,work,link,clock = t.inputs
            moved = node.clone()
            moved[:,0] = node[:,0].roll(16)
            ctx = (hist.roll(16,1),old,moved,work,link,clock)
            def score(inputs):
                return choose(agent.actor,inputs,t.caps,action=t.action,mode=agent.mode)[1].item()
            exact = score(t.inputs)
            assert abs(exact-t.logp) < 1e-8
            gate = agent.actor.keep_logit(t.inputs,t.caps)
            if gate is not None:
                assert abs((gate-agent.actor.keep_logit(ctx,t.caps)).item()) < 1e-8
            items.append(dict(delta=score(ctx)-exact,
                              keep=None if gate is None else gate.sigmoid().item()))
        audit.append(items)
    save_json(run.folder/f"eval-{tag}.json",dict(rows=rows,batch=number,audit=audit,
              metrics=quality(rows),predictions=predictions(agent,paths,results)))
    return run.sim.calls,rows


def main():
    assert __debug__
    ROOT.mkdir(exist_ok=True,parents=True)
    previous = read(ROOT/"manifest.json") if (ROOT/"manifest.json").exists() else None
    if previous:
        # Only resume after a process-pool creation failure, before any rollout of this round's models.
        assert previous["stage"]=="replayed" and previous["calls"]==8 and previous["steps"]==0
        assert previous["signature"]==signature() and not any(p.is_dir() for p in ROOT.iterdir())
        for seed in SEEDS:
            assert read(ROOT/f"replay-{seed}.json")==read(PREVIOUS/str(seed)/"eval-2-best.json")[:2]
    elapsed = previous["seconds"]+2 if previous else 0
    start=monotonic()-elapsed
    timer=Timer(6000-elapsed,lambda:os._exit(124))
    timer.daemon=True
    timer.start()
    meta=dict(sha=version(),signature=signature(),done=False,updates=0,steps=0,
              best={},calls=0,checks={},entry=sha(Path(__file__)))
    def record(stage,calls):
        size=sum(p.stat().st_size for p in ROOT.rglob("*") if p.is_file())
        meta.update(stage=stage,calls=calls,seconds=monotonic()-start,bytes=size)
        save_json(ROOT/"manifest.json",meta)
        print(stage,calls,round(meta["seconds"],1),size,flush=True)
        assert size<1450000000 and calls<=5064 and meta["steps"]<=192
    try:
        if previous:
            meta["replay_sha"]=previous.get("replay_sha",previous["sha"])
            initial=previous["calls"]
        else:
            record("preflight",0)
            initial=replay()
            record("replayed",initial)
        with ExitStack() as stack:
            pools=[stack.enter_context(ProcessPoolExecutor(max_workers=1)) for _ in MODES]
            def pair(fn,*args):
                jobs=[p.submit(fn,*args) for p in pools]
                return [job.result() for job in jobs]
            jobs=[p.submit(initialize,m,start+6000) for p,m in zip(pools,MODES)]
            assert jobs[0].result()==jobs[1].result()
            for j in range(49):
                for seed in SEEDS:
                    if j:
                        a,b=pair(sample,seed,j)
                        compare(a,b)
                        print("batch",seed,j,quality(a),quality(b),flush=True)
                    results=pair(update,seed,j)
                    if j%4==0:
                        compare(results[0][2],results[1][2])
                    meta["best"][seed]=[r[1] for r in results]
                    if j:
                        meta["steps"]+=2
                        meta["updates"]+=sum(read(ROOT/f"{seed}-{m}"/f"train-{j:03d}.json")
                                             ["stats"]["updated"] for m in MODES)
                    record(f"train-{seed}-{j}",initial+sum(r[0] for r in results))
            for seed in SEEDS:
                seen = {}
                for tag in TESTS:
                    results=pair(evaluate,seed,tag)
                    group=seen[tag]=[r[1] for r in results]
                    compare(*group)
                    for i,rows in enumerate(group):
                        compare(seen["init"][i],rows)
                        if tag.startswith("fresh"):
                            assert all(x["steps"][0]==y["steps"][0]
                                       for x,y in zip(rows,seen["best"][i]))
                        if tag=="best" and meta["best"][seed][i] in (0,48):
                            assert rows==seen["init" if meta["best"][seed][i]==0 else "last"][i]
                    meta["checks"][f"{seed}-{tag}"]=[quality(g) for g in group]
                    print(tag,seed,*meta["checks"][f"{seed}-{tag}"],flush=True)
                    record(f"test-{seed}-{tag}",initial+sum(r[0] for r in results))
        meta["done"]=True
        record("done",meta["calls"])
    finally:
        timer.cancel()
