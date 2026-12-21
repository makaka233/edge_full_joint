"""Paired simulation for the REBUILD127 state-dependent deployment study."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from threading import Lock, Timer
from time import monotonic
from types import SimpleNamespace

import numpy as np
import torch

from agents.deployment.hierarchy import decision
from training.adaptive_run import Run, signature
from training.agent_d_run import Simulation, advance, layout_digest, save_json, setup, sha, version
from training.environment import Environment
from training.graph_attention import state


ROOT = Path("runs/results/REBUILD127")
CUTS = (3, 6)
SOURCES = {12401: 28, 12402: 48}
TRAIN = tuple(range(127790001,127790065))
TEST = tuple(range(127790101,127790133))


def view(inputs, other, kind):
    if kind == "real":
        return inputs
    hist, old, node, work, link, clock = inputs
    if kind == "cpu":
        node = node.clone()
        node[:,0] = other[2][:,0]
    elif kind == "history":
        hist = other[0]
    else:
        raise ValueError(kind)
    return hist, old, node, work, link, clock


def bound(d):
    return 0. if d is None else 1./(1.+d)


def pair_weights(samples, crossed):
    def score(row):
        own = bound(row["own"]["d"])
        return 2*own-bound(row["away"]["d"]) if crossed else own
    diff = score(samples[0])-score(samples[1])
    return (diff,-diff)


def check_point(env):
    o,n = env.observe()
    frame = env.resources()
    return dict(visible=sha256(o.tobytes()+frame.tobytes()).hexdigest(), valid=n,
                report=asdict(env.report()), risk=env.risk(), audit=env.audit())


def prev(env):
    return env.report().arrived, env.risk()["area"]


def period_result(step, before):
    report,risk = step["report"],step["risk"]
    assert report["pending"]==risk["pending"]==report["arrived"]-report["completed"]
    assert math.isclose(risk["area"], report["delay"]+report["age"], rel_tol=1e-8, abs_tol=1e-6)
    n,area = report["arrived"]-before[0],risk["area"]-before[1]
    assert n>=0 and area>=0 and math.isfinite(area)
    d = None if risk["reason"] else area/n
    return dict(n=n,area=area,d=d,pending=risk["pending"],reason=risk["reason"],
                fingerprint=step["fingerprint"],time=report["time"])


def packed(x):
    return np.packbits(x).tobytes().hex()


def rng(seed, model, cut, rep):
    return np.random.default_rng([127,seed,model,cut,rep])


def folder_size():
    return sum(p.stat().st_size for p in ROOT.iterdir() if p.is_file())


class Study:
    def __init__(self):
        self.dll = setup()
        self.calls = 0
        self.lock = Lock()
        self.actors,self.optim = {},{}
        self.sources = {}
        proof = Path("research/REBUILD126/EVIDENCE.md").read_text(encoding="utf8")
        for model,k in SOURCES.items():
            path = ROOT.parent/"REBUILD126"/f"{model}-prior"/f"policy-{k:03d}.pt"
            assert sha(path) in proof
            self.sources[model] = sha(path)
            actor = Run.load(Simulation(self.dll,limit=0),path).agent.actor
            actor.requires_grad_(False)
            self.actors[model,"base"] = actor
            for arm in ("plain","cross"):
                fresh = deepcopy(actor)
                fresh.graph.requires_grad_(True)
                self.actors[model,arm] = fresh
                self.optim[model,arm] = torch.optim.Adam(fresh.graph.parameters(),lr=.0003,betas=(.8,.95))

    def step(self, env, action, j):
        with self.lock:
            if self.calls>=4448:
                raise RuntimeError("experiment limit")
            self.calls+=1
        before=prev(env)
        s=advance(env,SimpleNamespace(action=action,logp=0.),j,before)
        return period_result(s,before)

    def background(self, seed, x):
        rows=[]
        cuts=[]
        with Environment(self.dll,seed,168,occupancy=True) as env:
            for j in range(7):
                if j in CUTS:
                    snap=check_point(env)
                    assert snap["valid"]==24
                    path=ROOT/f"boundary-{seed}-{j}.bin"
                    assert not path.exists()
                    env.save(path)
                    assert snap==check_point(env)
                    o,n=env.observe()
                    frame=env.resources()
                    np.testing.assert_array_equal(o[6144:6848].reshape(22,32),x)
                    np.savez_compressed(ROOT/f"visible-{seed}-{j}.npz",obs=o,frame=frame)
                    cut=dict(seed=seed,j=j,path=path,snap=snap,sha=sha(path),frame=frame,obs=o)
                    cuts.append(cut)
                result=self.step(env,x,j)
                rows.append(result)
                if result["reason"]:
                    break
        return rows,cuts

    def branch(self, cut, x):
        with Environment(self.dll,cut["seed"],168,occupancy=True) as env:
            env.restore(cut["path"])
            assert check_point(env)==cut["snap"]
            y=self.step(env,x,cut["j"])
            ref=cut["hold"]
            if y["time"]==ref["time"]:
                assert (y["fingerprint"],y["n"])==(ref["fingerprint"],ref["n"])
            return y

    @torch.no_grad()
    def prepare(self, pool, seeds):
        initial={}
        for seed in seeds:
            model=12401+(seed+1)%2
            with Environment(self.dll,seed,168,occupancy=True) as env:
                obs,n=env.observe()
                frame=env.resources()
                caps=tuple(map(tuple,frame[32:96].reshape(2,32).T.astype(int)))
                inputs=state(obs,n,frame,0)
                actor=self.actors[model,"base"]
                x,lp,_=decision(actor,inputs,caps,rng(seed,model,0,0))
                assert abs(lp.item()-decision(actor,inputs,caps,action=x)[1].item())<1e-8
                env.validate_layout(x)
                initial[seed]=(pool.submit(self.background,seed,x),x,caps,model,lp.item())
        records=[]; ready={}; checks=[]; files=[]
        for seed,(job,x,caps,model,lp) in initial.items():
            rows,cuts=job.result()
            log=dict(seed=seed,x=packed(x),model=model,lp=lp,background=rows,boundaries=[],
                     eligible=len(cuts)==2,arms={})
            records.append(log)
            for c in cuts:
                j=c["j"]
                assert c["frame"][32:96].reshape(2,32).T.tolist()==[list(q) for q in caps]
                c.update(hold=rows[j],caps=caps,ctx=state(c["obs"],24,c["frame"],j))
                checks.append((pool.submit(self.branch,c,x),rows[j]))
                files.append(c["path"])
                log["boundaries"].append(dict(period=j,checkpoint=c["sha"],snapshot=c["snap"]))
            if len(cuts)==2:
                ready[seed]=cuts
        for job,expected in checks:
            assert job.result()==expected
        assert folder_size()<1350000000
        return records,ready,files

    def update(self, model, arm, terms):
        actor=self.actors[model,arm]
        opt=self.optim[model,arm]
        opt.zero_grad(set_to_none=True)
        errors=[]
        for ctx,caps,x,old_lp,weight in terms:
            lp=decision(actor,ctx,caps,action=x)[1]
            error=abs(lp.item()-old_lp)
            assert error<1e-8
            errors.append(error)
            (-weight*lp/len(terms)).backward()
        params=list(actor.graph.parameters())
        norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        hist=sum(p.grad.square().sum().item() for p in actor.graph.history.parameters() if p.grad is not None)
        opt.step()
        assert all(torch.isfinite(p).all() for p in params)
        return dict(terms=len(terms),error=max(errors),norm=float(norm),history=math.sqrt(hist),
                    digest=layout_digest(actor))

    def block(self,pool,seeds,test):
        records,ready,files=self.prepare(pool,seeds)
        stats={}
        for model in SOURCES:
            for arm in (("base","plain","cross") if test else ("plain","cross")):
                actor=self.actors[model,arm]
                key=f"{model}-{arm}"
                tasks=[]; terms=[]; samples=[]
                def submit(row,name,cut,x):
                    tasks.append((row,name,pool.submit(self.branch,cut,x)))
                for log in records:
                    if not log["eligible"]:
                        continue
                    seed=log["seed"]
                    cuts=ready[seed]
                    results=log["arms"][key]=[]
                    for i,cut in enumerate(cuts):
                        group=[]
                        results.append(group)
                        other=cuts[1-i]
                        for rep in (0,1):
                            ctx,caps=cut["ctx"],cut["caps"]
                            with torch.no_grad():
                                x,lp,_=decision(actor,ctx,caps,rng(seed,model,cut["j"],rep))
                                row=dict(x=packed(x),lp=lp.item())
                                group.append(row)
                                submit(row,"own",cut,x)
                                if test or arm=="cross":
                                    submit(row,"away",other,x)
                                if not test:
                                    samples.append((ctx,caps,x,lp.item(),group,rep))
                                    continue
                                assert abs(lp.item()-decision(actor,ctx,caps,action=x)[1].item())<1e-8
                                row["other_lp"]=decision(actor,other["ctx"],caps,action=x)[1].item()
                                if arm=="cross":
                                    for kind in ("cpu","history"):
                                        changed=view(ctx,other["ctx"],kind)
                                        y,q,_=decision(actor,changed,caps,rng(seed,model,cut["j"],rep))
                                        assert abs(q.item()-decision(actor,changed,caps,action=y)[1].item())<1e-8
                                        row[kind+"_x"]=packed(y)
                                        row[kind+"_lp"]=q.item()
                                        row[kind+"_delta"]=decision(actor,changed,caps,action=x)[1].item()-lp.item()
                                        submit(row,kind,cut,y)
                for row,name,job in tasks:
                    row[name]=job.result()
                if not test and samples:
                    for ctx,caps,x,lp,group,rep in samples:
                        terms.append((ctx,caps,x,lp,pair_weights(group,arm=="cross")[rep]))
                    stats[key]=self.update(model,arm,terms)
        for log in records:
            if not log["eligible"]:
                continue
            seen={}
            for groups in log["arms"].values():
                for i,group in enumerate(groups):
                    for row in group:
                        for name in ("own","away","cpu","history"):
                            if name not in row:
                                continue
                            key=(1-i if name=="away" else i,row.get(name+"_x",row["x"]))
                            y=row[name]
                            assert seen.setdefault(key,y)==y
        path=ROOT/f"{'test' if test else 'train'}-{seeds[0]}.json"
        save_json(path,dict(records=records,stats=stats))
        for path in files:
            assert path.parent==ROOT and path.name.startswith("boundary-")
            path.unlink()
        return records,stats

    def freeze(self):
        result={}
        for (model,arm),actor in self.actors.items():
            if arm=="base":
                continue
            key=f"{model}-{arm}"
            path=ROOT/f"{key}.pt"
            torch.save(dict(actor=actor.state_dict(),source=version(),origin=self.sources[model],
                            digest=layout_digest(actor),signature=signature()),path)
            check=torch.load(path,weights_only=True,map_location="cpu")
            actor.load_state_dict(check["actor"])
            assert layout_digest(actor)==check["digest"]
            actor.requires_grad_(False)
            result[key]=sha(path)
        return result


def main():
    assert __debug__ and not (ROOT/"manifest.json").exists()
    ROOT.mkdir(exist_ok=True,parents=True)
    start=monotonic()
    guard=Timer(5400,lambda:os._exit(124))
    guard.daemon=True
    guard.start()
    meta=dict(sha=version(),entry=sha(Path(__file__)),signature=signature(),updates=0,blocks=[],
              done=False,calls=0)
    save_json(ROOT/"manifest.json",meta)
    try:
        study=Study()
        meta["sources"]=study.sources
        with ThreadPoolExecutor(max_workers=16) as pool:
            for test,pop in ((False,TRAIN),(True,TEST)):
                for first in range(0,len(pop),4):
                    seeds=pop[first:first+4]
                    records,stats=study.block(pool,seeds,test)
                    if not test and first==0:
                        assert stats
                        for r in records:
                            for model in SOURCES:
                                if r["eligible"]:
                                    a,b=(r["arms"][f"{model}-{m}"] for m in ("plain","cross"))
                                    for x,y in zip(sum(a,[]),sum(b,[])):
                                        assert x["own"]==y["own"] and x["x"]==y["x"] and x["lp"]==y["lp"]
                        q=[bound(x["own"]["d"]) for r in records for g in r["arms"].values()
                           for x in sum(g,[])]
                        meta["preflight"]=dict(variance=float(np.var(q)),size=folder_size())
                        assert meta["preflight"]["variance"]>0
                    meta["updates"]+=len(stats)
                    meta["blocks"].append(dict(test=test,first=seeds[0],eligible=sum(r["eligible"] for r in records),
                                               calls=study.calls,seconds=monotonic()-start))
                    meta.update(calls=study.calls,seconds=monotonic()-start,size=folder_size())
                    save_json(ROOT/"manifest.json",meta)
                    print(meta["blocks"][-1],meta["updates"],meta["size"],flush=True)
                    assert meta["updates"]<=64 and meta["size"]<1350000000
                if not test:
                    meta["frozen"]=study.freeze()
                    save_json(ROOT/"manifest.json",meta)
        meta.update(done=True,seconds=monotonic()-start,size=folder_size())
        save_json(ROOT/"manifest.json",meta)
        print("done",study.calls,meta["seconds"],flush=True)
    finally:
        guard.cancel()
