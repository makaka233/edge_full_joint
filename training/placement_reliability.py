"""REBUILD131. Paired one-call evaluation at restored physical boundaries."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock, Event, Timer
from time import monotonic
from types import SimpleNamespace
import os

import numpy as np
import torch

from agents.deployment.hierarchy import decision
from training.agent_d_run import Simulation, advance, setup, sha, version, save_json
from training.environment import Environment
from training.graph_attention import state
from training.placement_run import Training, ROOT as OLD, read, software
from training.state_contrast import check_point, packed, period_result, prev, CUTS

ROOT = OLD.parent/"REBUILD131"
SEEDS = tuple(range(131790101,131790117))
MODELS = (12401,12402)
VERSIONS = (0,24)
REPS = (1,2,3,4)


def summarize(step,snap):
    r = step["report"]
    old = snap["report"]
    y = period_result(step,(old["arrived"],snap["risk"]["area"]))
    y.update(age=r["age"],completed=r["completed"]-old["completed"],
             delay=r["delay"]-old["delay"])
    assert old["pending"]+y["n"]==y["completed"]+y["pending"]
    assert y["delay"]>=0 and y["age"]>=0
    np.testing.assert_allclose(y["delay"]+y["age"]-old["age"],y["area"],rtol=1e-7,atol=1e-4)
    return y


def size():
    return sum(p.stat().st_size for p in ROOT.iterdir() if p.is_file())


class Evaluation:
    def __init__(self):
        self.dll = setup()
        self.actors = {}
        self.lock,self.stop = Lock(),Event()
        self.calls = self.forwards = 0
        self.proof = Path("research/REBUILD128/EVIDENCE.md").read_text(encoding="utf8")
        self.files = {}
        for model in MODELS:
            for step in VERSIONS:
                path = OLD/str(model)/f"policy-{step:03}.pt"
                assert sha(path) in self.proof
                self.files[path.relative_to(OLD).as_posix()] = sha(path)
                run = Training.load(Simulation(self.dll,limit=0),path)
                assert run.step==step and run.cfg["seed"]==model
                self.actors[model,step] = run.agent.actor.requires_grad_(False).eval()

    @torch.no_grad()
    def sample(self,model,step,o,n,f,j,stream):
        assert not self.stop.is_set() and self.forwards<540
        self.forwards += 1
        caps = tuple(map(tuple,f[32:96].reshape(2,32).T.astype(int)))
        rng = np.random.default_rng(stream)
        x,lp,info = decision(self.actors[model,step],state(o,n,f,j),caps,rng)
        assert info["error"]<1e-8 and abs(sum(info["layers"])-lp.item())<1e-8
        return x,dict(x=packed(x),lp=lp.item(),error=info["error"],layers=info["layers"])

    def advance(self,env,x,j,lp=0.):
        with self.lock:
            assert not self.stop.is_set() and self.calls<1200
            self.calls += 1
        return advance(env,SimpleNamespace(action=x,logp=lp),j,prev(env))

    def preflight(self):
        evidence = []
        for model,step in self.actors:
            seed = 128790301
            ref = read(OLD/str(model)/f"eval-{step:03}.json")["rows"][0]
            assert ref["seed"]==seed
            with Environment(self.dll,seed,168,occupancy=True) as env:
                x,info = self.sample(model,step,*env.observe(),env.resources(),0,[128,model,seed,0])
                s = self.advance(env,x,0,info["lp"])
                assert s=={k:v for k,v in ref["steps"][0].items() if k!="exogenous"}
                evidence.append([model,step,s])
        return evidence

    def background(self,seed,x):
        rows,cuts = [],[]
        with Environment(self.dll,seed,168,occupancy=True) as env:
            for j in range(7):
                if j in CUTS:
                    snap = check_point(env)
                    path = ROOT/f"cut-{seed}-{j}.bin"
                    assert not path.exists() and snap["valid"]==24
                    env.save(path)
                    assert check_point(env)==snap and size()<460_000_000
                    o,_ = env.observe()
                    np.testing.assert_array_equal(o[6144:6848].reshape(22,32),x)
                    cuts.append(dict(seed=seed,j=j,path=path,snap=snap,obs=o,frame=env.resources()))
                s = self.advance(env,x,j)
                rows.append(s)
                if s["risk"]["reason"]:
                    break
        return rows,cuts

    def branch(self,c,x):
        try:
            with Environment(self.dll,c["seed"],168,occupancy=True) as env:
                env.restore(c["path"])
                assert check_point(env)==c["snap"]
                s = self.advance(env,x,c["j"])
                y = summarize(s,c["snap"])
                ref = c["hold"]
                if ref["time"]==y["time"]:
                    assert (ref["n"],ref["fingerprint"])==(y["n"],y["fingerprint"])
                return y
        except BaseException:
            self.stop.set()
            raise

    def submit(self,pool,seed):
        model = 12401+(seed+1)%2
        with Environment(self.dll,seed,168,occupancy=True) as env:
            x,info = self.sample(model,0,*env.observe(),env.resources(),0,[131,seed,model,0])
        return pool.submit(self.background,seed,x),x,dict(seed=seed,model=model,initial=info)

    def evaluate(self,pool,job,x,log):
        rows,cuts = job.result()
        seed = log["seed"]
        log.update(background=rows,boundaries=[],eligible=len(cuts)==2,arms={})
        files = []
        for c in cuts:
            j = c["j"]
            c["hold"] = summarize(rows[j],c["snap"])
            assert self.branch(c,x)==c["hold"]
            path = c["path"]
            aux = path.with_suffix(".bin.demand")
            files.extend((path,aux))
            np.savez_compressed(ROOT/f"visible-{seed}-{j}.npz",obs=c["obs"],frame=c["frame"])
            log["boundaries"].append(dict(j=j,snap=c["snap"],checkpoint=sha(path),demand=sha(aux)))
        if log["eligible"]:
            np.testing.assert_array_equal(cuts[0]["frame"][32:96],cuts[1]["frame"][32:96])
            seen = {(i,packed(x)):c["hold"] for i,c in enumerate(cuts)}
            flows = {(i,c["hold"]["time"]):(c["hold"]["n"],c["hold"]["fingerprint"])
                     for i,c in enumerate(cuts)}
            tasks = []
            for model,step in self.actors:
                groups = log["arms"][f"{model}-{step}"] = [[],[]]
                for i,c in enumerate(cuts):
                    for rep in REPS:
                        a,row = self.sample(model,step,c["obs"],24,c["frame"],c["j"],[131,seed,model,rep])
                        groups[i].append(row)
                        for dest in (i,1-i):
                            tasks.append((row,dest,"own" if i==dest else "away",
                                          pool.submit(self.branch,cuts[dest],a)))
            for row,dest,tag,future in tasks:
                y = row[tag] = future.result()
                assert seen.setdefault((dest,row["x"]),y)==y
                flow = (y["n"],y["fingerprint"])
                assert flows.setdefault((dest,y["time"]),flow)==flow
        save_json(ROOT/f"{seed}.json",log)
        assert size()<480_000_000
        for p in files:
            assert p.parent==ROOT and p.name.startswith(f"cut-{seed}-")
            p.unlink()
        return log


def main():
    if not __debug__ or (ROOT/"manifest.json").exists():
        raise RuntimeError("require assertions and fresh output")
    ROOT.mkdir(parents=True,exist_ok=True)
    start = monotonic()
    guard = Timer(1800,lambda:os._exit(124))
    guard.daemon = True
    guard.start()
    meta = dict(sha=version(),entry=sha(Path(__file__)),software=software(),done=False,progress=[])
    save_json(ROOT/"manifest.json",meta)
    try:
        study = Evaluation()
        meta.update(weights=study.files,checks=study.preflight(),eligible=0)
        with ThreadPoolExecutor(max_workers=16) as pool:
            for pos in range(0,len(SEEDS),2):
                jobs = [study.submit(pool,s) for s in SEEDS[pos:pos+2]]
                for job in jobs:
                    log = study.evaluate(pool,*job)
                    meta["eligible"] += int(log["eligible"])
                    ds = [r["own"]["d"] for groups in log["arms"].values()
                          for g in groups for r in g if r["own"]["d"] is not None]
                    space = size()
                    assert space<480_000_000
                    sec = monotonic()-start
                    meta["progress"].append([log["seed"],study.calls,study.forwards,sec,space,
                                              float(np.var(ds)) if ds else None])
                    meta.update(seconds=sec,calls=study.calls,forwards=study.forwards,size=space)
                    save_json(ROOT/"manifest.json",meta)
                    print(log["seed"],study.calls,study.forwards,meta["eligible"],round(sec,1),space,flush=True)
        assert study.forwards==20+32*meta["eligible"] and study.calls<=1172
        meta["done"] = True
        save_json(ROOT/"manifest.json",meta)
    finally:
        guard.cancel()
