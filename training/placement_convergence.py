"""REBUILD132: cold start policy learning and component replacements, first window only."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path
from threading import Timer
from time import monotonic, time
import os

import numpy as np
import torch

from training.agent_d_run import Simulation, compare, layout_digest, setup, sha, version, save_json
from training.placement_run import CONFIG, ROOT as OLD, Training, read, software

ROOT = OLD.parent/"REBUILD132"
MODELS = (12401,12402)
FIRST = 132790001
TEST = list(range(132791001,132791017))
STEPS = (0,8,16,24,48,72,96)
TAGS = [str(j) for j in STEPS]+["prior","scalars","graph"]


class Equal:
    def encode(self,ctx):
        return None

    def __call__(self,encoded,active,width):
        return torch.zeros((2,22,32),dtype=torch.double),torch.zeros(2,dtype=torch.double)


class Probe:
    def __init__(self,agent):
        self.cfg = dict(agent.cfg,seed=132)
        self.act = agent.act


def replace(actor,initial,tag):
    a = deepcopy(actor)
    with torch.no_grad():
        if tag=="scalars":
            a.graph.load_state_dict(initial.graph.state_dict())
        elif tag=="graph":
            a.log_odds.zero_()
            a.spread.zero_()
            a.log_scale.zero_()
        elif tag=="prior":
            a.load_state_dict(initial.state_dict())
            a.spread.fill_(5.5)
        else:
            raise ValueError(tag)
    return a


def vector(actor):
    return torch.cat([p.detach().flatten() for p in actor.graph.parameters()])


def initialize(model,deadline):
    global run, initial, start_vector, marker
    guard = Timer(max(0.,deadline-monotonic()),lambda:os._exit(124))
    guard.daemon = True
    guard.start()
    # The shared equal-score arm runs on the first worker only.
    sim = Simulation(setup(),limit=1122 if model==MODELS[0] else 1090)
    proof = Path("research/REBUILD128/EVIDENCE.md").read_text(encoding="utf8")
    checks = []
    for v in (0,24):
        path = OLD/str(model)/f"policy-{v:03}.pt"
        assert sha(path) in proof
        old = Training.load(sim,path)
        old.cfg["horizon"] = 1
        assert old.agent.cfg["horizon"]==1 and old.cfg["seed"]==model
        rows,_,_ = sim.draw(old.agent,[128790301],stream=128)
        ref = read(path.parent/f"eval-{v:03}.json")["rows"][0]
        assert ref["seed"]==128790301 and rows[0]["steps"][0]==ref["steps"][0]
        checks.append(dict(model=model,batch=v,sha=sha(path),row=rows[0]))
    cfg = dict(read(CONFIG),seed=model,horizon=1,train_first=FIRST)
    assert cfg["workers"]==cfg["batch"]==8 and cfg["value_steps"]==10
    folder = ROOT/str(model)
    folder.mkdir()
    run = Training(sim,folder,cfg)
    initial = deepcopy(run.agent.actor)
    assert not any(torch.count_nonzero(p) for p in (initial.log_odds,initial.spread,initial.log_scale))
    start_vector = marker = vector(initial)
    run.save()
    return checks,layout_digest(initial),cfg


def sample(j):
    assert run.step==j-1
    seeds = list(range(FIRST+(j-1)*8,FIRST+j*8))
    run.buffer = run.sim.draw(run.agent,seeds,stream=132)
    return run.buffer[0]


def update(j):
    global run, marker
    rows,paths,outcomes = run.buffer
    del run.buffer
    actor = run.agent.actor
    before = vector(actor)
    stats = run.agent.learn(rows,paths,outcomes)
    after = vector(actor)
    assert stats["error"]<1e-8
    stats.update(graph_step=float((after-before).norm()),graph_distance=float((after-start_vector).norm()),
                 graph_interval=float((after-marker).norm()),graph_norm=float(after.norm()),
                 graph_gradient=float(sum(p.grad.square().sum() for p in actor.graph.parameters()
                                          if p.grad is not None).sqrt()) if stats["updated"] else 0.)
    run.step += 1
    assert run.step==j
    save_json(run.folder/f"train-{j:03}.json",dict(rows=rows,stats=stats))
    if j in STEPS:
        marker = after
        run.save()
        restored = Training.load(run.sim,run.folder/f"policy-{j:03}.pt")
        assert restored.step==j and layout_digest(restored.agent.actor)==layout_digest(actor)
        run = restored
    return stats


def evaluate(tag):
    if tag=="equal":
        actor = Equal()
    elif tag in ("scalars","graph","prior"):
        actor = replace(run.agent.actor,initial,tag)
    else:
        assert int(tag)==run.step
        actor = run.agent.actor
    probe = Probe(run.agent)
    groups = [run.sim.draw(probe,TEST,actor=actor,stream=s)[0] for s in (1320,1321)]
    compare(*groups)
    save_json(run.folder/f"eval-{tag}.json",dict(groups=groups,tag=tag))
    return groups


def main():
    if not __debug__ or (ROOT/"manifest.json").exists():
        raise RuntimeError("use assertions and new output")
    ROOT.mkdir(exist_ok=True,parents=True)
    start = monotonic()
    guard = Timer(3300,lambda:os._exit(124))
    guard.daemon = True
    guard.start()
    meta = dict(sha=version(),entry=sha(Path(__file__)),software=software(),done=False,
                updates=0,value_steps=0,calls=0,forwards=0,progress=[])
    def record(tag):
        space = sum(p.stat().st_size for p in ROOT.rglob("*") if p.is_file())
        assert space<730_000_000 and meta["updates"]<=192 and meta["value_steps"]<=1920
        assert meta["calls"]<=2240 and meta["forwards"]<=4000
        t = monotonic()-start
        meta.update(seconds=t,size=space)
        meta["progress"].append([tag,meta["calls"],meta["forwards"],round(t,2),space])
        save_json(ROOT/"manifest.json",meta)
        if not tag.startswith("train") or int(tag[5:])%4==0:
            print(tag,meta["calls"],meta["forwards"],round(t,1),space,flush=True)
    try:
        record("start")
        with ExitStack() as stack:
            pools = [stack.enter_context(ProcessPoolExecutor(max_workers=1)) for _ in MODELS]
            def pair(fn,*args):
                jobs = [p.submit(fn,*args) for p in pools]
                return [f.result() for f in jobs]
            jobs = [p.submit(initialize,m,start+3300) for p,m in zip(pools,MODELS)]
            meta["checks"] = [f.result() for f in jobs]
            meta.update(calls=4,forwards=4)
            record("verified")
            baseline = pools[0].submit(evaluate,"equal").result()
            meta.update(calls=36,forwards=36)
            record("equal")
            def test(tag):
                arms = pair(evaluate,tag)
                for groups in arms:
                    for rows in groups:
                        compare(baseline[0],rows)
                meta["calls"] += 64
                meta["forwards"] += 64
                record("eval-"+tag)
            test("0")
            test("prior")
            for j in range(1,97):
                groups = pair(sample,j)
                compare(*groups)
                meta["calls"] += 16
                meta["forwards"] += 16
                if j==1:
                    meta["first_variance"] = [float(np.var([x["area"]/x["n"] for x in g if not x["f"]]))
                                              for g in groups]
                    assert all(np.isfinite(v) and v>0 for v in meta["first_variance"])
                stats = pair(update,j)
                meta["updates"] += sum(int(x["updated"]) for x in stats)
                meta["value_steps"] += 20
                meta["forwards"] += 16
                record("train"+str(j))
                if j in STEPS:
                    test(str(j))
            test("scalars")
            test("graph")
        assert meta["calls"]==2212 and meta["forwards"]==3748
        meta["done"] = True
        record("done")
    finally:
        guard.cancel()


def finish():
    """Recover only the missing graph-only arm of the original 1120-limit run."""
    global run,initial
    if not __debug__:
        raise RuntimeError("assertions required")
    path = ROOT/"manifest.json"
    m = read(path)
    assert not m["done"] and m["sha"]=="178540ca019803e35812722035a197cd485c3957"
    assert m["entry"]=="f3d95393a9de5e3ca6d557a16d927467da01846d5b469e1cf1f58cebed7b2fdc"
    assert m["progress"][-1][0]=="eval-scalars" and (m["calls"],m["forwards"])==(2148,3684)
    assert m["software"]==software() and not (ROOT/"12401/eval-graph.json").exists()
    assert not (ROOT/"manifest-first.json").exists()
    log = (ROOT/"run-err.log").read_bytes().replace(b"\x00",b"")
    assert b"rollout limit" in log
    start = path.stat().st_mtime-m["seconds"]
    budget = 3240-(time()-start)
    assert budget>0
    guard = Timer(budget,lambda:os._exit(124))
    guard.daemon = True
    guard.start()
    try:
        sim = Simulation(setup(),limit=32)
        reference = read(ROOT/"12401/eval-equal.json")["groups"][0]
        sources = {}
        for model in MODELS:
            folder = ROOT/str(model)
            latest = read(folder/"latest.json")
            assert latest["file"]=="policy-096.pt" and latest["sha"]==sha(folder/latest["file"])
            saved = Training.load(sim,folder/latest["file"])
            assert saved.step==96 and saved.cfg["seed"]==model and saved.source==m["sha"]
            sources[str(model)] = latest["sha"]
            if model==12401:
                run = saved
                initial = Training.load(sim,folder/"policy-000.pt").agent.actor
                assert layout_digest(initial)==m["checks"][0][1]
            for tag in TAGS:
                if model==12401 and tag=="graph":
                    continue
                groups = read(folder/f"eval-{tag}.json")["groups"]
                assert len(groups)==2
                for rows in groups:
                    compare(reference,rows)
        for j in range(1,97):
            compare(*(read(ROOT/str(model)/f"train-{j:03}.json")["rows"] for model in MODELS))
        assert sim.calls==0 and size132()<700_000_000
        (ROOT/"manifest-first.json").write_bytes(path.read_bytes())
        recovery = dict(sha=version(),entry=sha(Path(__file__)),weights=sources,arm="12401-graph",
                        first=sha(path),calls=32,forwards=32,discarded_calls=30,discarded_forwards=31)
        save_json(ROOT/"finish.json",recovery)
        groups = evaluate("graph")
        assert sim.calls==32
        for rows in groups:
            compare(reference,rows)
        # 32 intact results on worker two, 30 unpersisted on worker one.
        # The limit check ran after drawing the 31st action, before env.step.
        m.update(done=True,calls=m["calls"]+32+30+32,forwards=m["forwards"]+32+31+32,
                 recovery=recovery,seconds=time()-start,size=size132())
        assert m["calls"]==2242 and m["forwards"]==3779 and m["seconds"]<3300
        assert m["size"]<750_000_000
        m["progress"].append(["finish",m["calls"],m["forwards"],m["seconds"],m["size"]])
        save_json(path,m)
        print("recovered",m["calls"],m["forwards"],m["seconds"],m["size"])
    finally:
        guard.cancel()


def size132():
    return sum(p.stat().st_size for p in ROOT.rglob("*") if p.is_file())
