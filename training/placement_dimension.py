"""REBUILD133. Independent policies and interventions on the trained graph policy."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from threading import Timer
from time import monotonic
from types import MethodType
import math
import os

import numpy as np
import torch
from torch import nn

from training.agent_d_run import Simulation, compare, layout_digest, setup, sha, version, save_json
from training.placement_run import CONFIG, Training, read, software
from training.placement_convergence import ROOT as OLD, Probe, FIRST, MODELS

ROOT = OLD.parent/"REBUILD133"
TEST = list(range(133791001,133791017))
PRIOR = "133dbcd260dbec7065564577e11f54ea5ba58585831693ae600867b6df3980dd"
ARMS = ("A","B","C","D")
EXTRA = ("add","rank1","topology","chain")


def archive():
    files = [*OLD.glob("*.json"),*OLD.glob("12*/*.json"),*OLD.glob("12*/*.pt")]
    s = "".join(f"{p.relative_to(OLD).as_posix()} {sha(p)}\n" for p in sorted(files))
    assert sha256(s.encode()).hexdigest() == PRIOR


class Bias(nn.Module):
    """Layer intercepts, optionally stage and node intercepts. No state input."""
    def __init__(self, arm):
        super().__init__()
        self.graph = nn.Module()
        self.graph.history = nn.Identity()
        self.graph.access = nn.Identity()
        self.log_odds = nn.Parameter(torch.zeros(()))
        self.spread = nn.Parameter(torch.zeros(()))
        # No scores to multiply, so use this five-vector as direct intercepts.
        self.log_scale = nn.Parameter(torch.zeros(5))
        if arm in ("B","C"):
            self.row = nn.Parameter(torch.zeros(22,1))
        if arm == "C":
            self.column = nn.Parameter(torch.zeros(1,32))

    def encode(self, inputs):
        return None

    def forward(self, encoded, active, width):
        base = self.log_scale[5-int(math.log2(width))]
        u = (base+getattr(self,"row",0.)+getattr(self,"column",0.)).expand(22,32).clamp(-5,5)
        if width==32:
            return torch.stack((u,u+self.spread)), torch.stack((self.log_odds*0,self.log_odds))
        return torch.stack((u,u)), u.new_zeros(2)


def local_forward(self, encoded, active, width):
    x = encoded[0]
    side = torch.arange(32).remainder(width).ge(width//2).double()*2-1
    flags = torch.stack((active.double(),side.expand_as(active),
                         torch.full_like(x[...,0],width/32)), -1)
    z = self.norm(x+self.relation(torch.nn.functional.pad(flags,(0,8))))
    z = self.final(z+self.ff(z))
    return (2*(self.read(z)/2).tanh()).permute(2,0,1), self.gate(z[active].mean(0))


def build(sim, folder, cfg, arm):
    obj = Training(sim,folder,cfg)
    agent = obj.agent
    if arm=="D":
        g = agent.actor.graph
        g.forward = MethodType(local_forward,g)
    else:
        assert arm in ARMS
        a = agent.actor = Bias(arm).double()
        rest = [p for p in a.parameters() if p is not a.log_odds]
        agent.policy_optimizer = torch.optim.Adam([
            dict(params=[a.log_odds],lr=.5), dict(params=rest,lr=.05)], betas=(.8,.95))
    obj.origin = dict(control=arm,entry=sha(Path(__file__)))
    return obj


def restore(sim,path):
    d = torch.load(path,map_location="cpu",weights_only=True)
    obj = build(sim,path.parent,d["cfg"],d["origin"]["control"])
    assert d["software"]==software() and obj.origin==d["origin"]
    obj.agent.restore(d["state"])
    obj.step, obj.source = d["step"],d["source"]
    assert layout_digest(obj.agent.actor)==d["digest"]
    return obj


def projection(u,active,width,mode):
    """Fit stage + child on active cells. Keep optional rank-one residual."""
    half = width//2
    a = active.numpy().reshape(22,-1,half)
    mask = a[:,:,0]
    assert np.all(a==mask[...,None])
    scores = u.detach().numpy().reshape(2,22,-1,half).mean(-1)
    i,j = np.where(mask)
    design = np.column_stack((np.eye(22)[i],np.eye(mask.shape[1])[j]))
    y = scores[:,mask].T
    fit = design @ np.linalg.lstsq(design,y,rcond=None)[0]
    residual = np.zeros_like(scores)
    residual[:,mask] = (y-fit).T
    left,s,right = np.linalg.svd(residual,full_matrices=False)
    one = (left[:,:,:1]*s[:,None,:1]) @ right[:,:1,:]
    assert abs(design.T @ (y-fit)).max()<1e-8
    stats = [width,len(i),float(np.square(y-y.mean(0)).sum()),float(np.square(y-fit).sum()),
             float(np.square(s[:,0]).sum()),float(abs(y-fit).max())]
    if mode=="E":
        return u,stats
    out = scores.copy()
    out[:,mask] = fit.T + (one[:,mask] if mode=="rank1" else 0.)
    return torch.from_numpy(out.repeat(half,axis=2)),stats


def chain_order(g):
    groups = np.split(np.arange(22),np.flatnonzero(g.first.numpy())[1:])
    order = np.arange(22)
    for k in set(map(len,groups)):
        same = np.stack([v for v in groups if len(v)==k])
        for j in range(k):
            order[same[:,j]] = np.roll(same[:,j],j)
    assert sorted(order)==list(range(22))
    assert torch.equal(g.first[order],g.first) and torch.equal(g.last[order],g.last)
    assert all(g.tag[order[j]]!=g.tag[order[j+1]] for j in range(21) if not g.last[j])
    return order


class Intervention:
    def __init__(self,actor,mode):
        self.net = deepcopy(actor)
        self.mode,self.log = mode,[]
        g = self.net.graph
        self.order = None
        if mode=="topology":
            rng = np.random.default_rng(133)
            p = rng.permutation(32)
            while (p==np.arange(32)).any():
                p = rng.permutation(32)
            g.route = g.route.reshape(32,32,104)[p][:,p].reshape(1024,104)
            self.order = p
        if mode=="chain":
            self.order = chain_order(g)

    def encode(self,inputs):
        return self.net.encode(inputs)

    def __call__(self,encoded,active,width):
        if self.mode=="chain":
            p = self.order
            x,access,path,work = encoded
            u,gate = self.net((x[p],access[p],path,work[p]),active[p],width)
            return u[:,np.argsort(p)],gate
        u,gate = self.net(encoded,active,width)
        if self.mode in ("E","add","rank1"):
            u,stats = projection(u,active,width,self.mode)
            self.log.append(stats)
        return u,gate

def watchdog(seconds):
    guard = Timer(max(0.,seconds),lambda:os._exit(124))
    guard.daemon = True
    guard.start()
    return guard


def initialize(model,deadline):
    global sim, folder, cfg, ref, start, trained, run
    watchdog(deadline-monotonic())
    sim = Simulation(setup(),limit=3550)
    ref,folder = OLD/str(model),ROOT/str(model)
    folder.mkdir()
    cfg = dict(read(CONFIG),seed=model,horizon=1,train_first=FIRST)
    assert cfg["batch"]==cfg["workers"]==8 and cfg["value_steps"]==10
    start,trained = [Training.load(sim,ref/f"policy-{v:03}.pt") for v in (0,96)]
    chain_order(trained.agent.actor.graph)
    checks = []
    for v,obj in [(0,start),(96,trained)]:
        assert cfg==obj.cfg and obj.step==v
        row = sim.draw(Probe(obj.agent),[132791001],stream=1320)[0][0]
        assert row==read(ref/f"eval-{v}.json")["groups"][0][0]
        checks.append(dict(model=model,batch=v,row=row,sha=sha(ref/f"policy-{v:03}.pt")))
    return checks


def begin(arm):
    global run
    dst = folder/arm
    dst.mkdir()
    run = build(sim,dst,cfg,arm)
    a = run.agent.actor
    assert layout_digest(run.agent.value)==layout_digest(start.agent.value)
    if arm=="D":
        assert layout_digest(a)==layout_digest(start.agent.actor)
    else:
        assert sum(p.numel() for p in a.parameters())==dict(A=7,B=29,C=61)[arm]
        assert not any(p.detach().any() for p in a.parameters())
    run.save()
    return layout_digest(a)


def sample(j):
    assert run.step==j-1
    seeds = list(range(FIRST+(j-1)*8,FIRST+j*8))
    run.buffer = sim.draw(run.agent,seeds,stream=132)
    compare(read(ref/f"train-{j:03}.json")["rows"],run.buffer[0])
    return run.buffer[0]


def update(j):
    global run
    stats = run.agent.learn(*run.buffer)
    assert stats["error"]<1e-8
    a = run.agent.actor
    for k in ("row","column"):
        if hasattr(a,k):
            stats[k] = getattr(a,k).detach().flatten().tolist()
    run.step += 1
    assert run.step==j
    save_json(run.folder/f"train-{j:03}.json",dict(rows=run.buffer[0],stats=stats))
    del run.buffer
    if j%24==0:
        run.save()
        obj = restore(sim,run.folder/f"policy-{j:03}.pt")
        assert obj.step==j and layout_digest(obj.agent.actor)==layout_digest(a)
        run = obj
    return stats["updated"]


def evaluate(tag):
    if tag in ("E0","E",*EXTRA):
        agent = (start if tag=="E0" else trained).agent
        actor = Intervention(agent.actor,tag)
        order = None if actor.order is None else actor.order.tolist()
        log = actor.log
    else:
        assert tag==run.origin["control"]+("0" if run.step==0 else "")
        agent,actor,order,log = run.agent,None,None,[]
    groups = [sim.draw(Probe(agent),TEST,actor=actor,stream=s)[0] for s in (1330,1331)]
    compare(*groups)
    save_json(folder/f"eval-{tag}.json",dict(groups=groups,tag=tag,log=log,order=order,calls=sim.calls))
    return groups


def main():
    if not __debug__ or (ROOT/"manifest.json").exists():
        raise RuntimeError("assertions and fresh output required")
    ROOT.mkdir(exist_ok=True,parents=True)
    t0 = monotonic()
    guard = watchdog(6600)
    archive()
    meta = dict(sha=version(),entry=sha(Path(__file__)),prior=PRIOR,software=software(),done=False,
                updates=0,value_steps=0,calls=0,forwards=0,progress=[],initial={})

    def record(tag):
        space = sum(p.stat().st_size for p in ROOT.rglob("*") if p.is_file())
        assert space<990_000_000 and meta["updates"]<=768 and meta["value_steps"]<=7680
        assert meta["calls"]<=7100 and meta["forwards"]<=13600
        t = monotonic()-t0
        meta.update(seconds=t,size=space)
        meta["progress"].append([tag,meta["calls"],meta["forwards"],round(t,2),space])
        save_json(ROOT/"manifest.json",meta)
        if not tag.startswith("train") or meta["value_steps"]%160==0:
            print(tag,meta["calls"],meta["forwards"],round(t,1),space,flush=True)

    def count(n):
        meta["calls"] += n
        meta["forwards"] += n

    try:
        record("start")
        with ExitStack() as stack:
            pools = [stack.enter_context(ProcessPoolExecutor(max_workers=1)) for _ in MODELS]

            def pair(fn,*args):
                jobs = [p.submit(fn,*args) for p in pools]
                return [f.result() for f in jobs]

            jobs = [p.submit(initialize,m,t0+6600) for p,m in zip(pools,MODELS)]
            meta["checks"] = [f.result() for f in jobs]
            count(4)
            record("verified")
            baseline = None
            equal = None

            def test(tag):
                nonlocal baseline,equal
                arms = pair(evaluate,tag)
                if baseline is None:
                    baseline = arms[0][0]
                for groups in arms:
                    for rows in groups:
                        compare(baseline,rows)
                    if tag in ("A0","B0","C0"):
                        if equal is None:
                            equal = groups
                        assert equal==groups
                count(64)
                record("eval-"+tag)

            for tag in ("E0","E",*EXTRA):
                test(tag)
            for arm in ARMS:
                meta["initial"][arm] = pair(begin,arm)
                test(arm+"0")
                for j in range(1,97):
                    compare(*pair(sample,j))
                    count(16)
                    meta["updates"] += sum(map(int,pair(update,j)))
                    meta["value_steps"] += 20
                    meta["forwards"] += 16
                    record(f"train-{arm}-{j}")
                test(arm)
        assert meta["calls"]==7044 and meta["forwards"]==13188
        meta["done"] = True
        record("done")
    finally:
        guard.cancel()
