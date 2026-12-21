"""REBUILD128. Fixed invocation schedule and independent, matched six-period evaluation."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import os
from pathlib import Path
from threading import Timer
from time import monotonic

import numpy as np
import torch

from agents.deployment.hierarchy import decision
from training.adaptive_run import quality, periods
from training.agent_d_run import Simulation, compare, save_json, setup, sha, version
from training.placement_run import CONFIG, ORIGINS, ROOT, Training, read, software

TEST=list(range(128790301,128790317))
PREV=ROOT.parent/"REBUILD127"


@torch.no_grad()
def verify_old(runs):
    files=sorted([*PREV.glob("*.npz"),*PREV.glob("*.json")])
    digest=sha256("".join(f"{p.name} {sha(p)}\n" for p in files).encode()).hexdigest()
    assert digest in Path("research/REBUILD127/EVIDENCE.md").read_text(encoding="utf8")
    checks=[]
    for path in sorted(PREV.glob("test-*.json")):
        for record in read(path)["records"]:
            if not record["eligible"]:
                continue
            seed=record["seed"]
            for i,j in enumerate((3,6)):
                with np.load(PREV/f"visible-{seed}-{j}.npz",allow_pickle=False) as f:
                    obs,frame=f["obs"],f["frame"]
                snap=record["boundaries"][i]["snapshot"]
                assert sha256(obs.tobytes()+frame.tobytes()).hexdigest()==snap["visible"]
                for model,run in runs.items():
                    samples=record["arms"][f"{model}-base"][i]
                    for rep,row in enumerate(samples):
                        rng=np.random.default_rng([127,seed,model,j,rep])
                        t=run.agent.act(obs,snap["valid"],frame,j,rng)
                        assert np.packbits(t.action).tobytes().hex()==row["x"]
                        error=abs(t.logp-row["lp"])
                        assert error<1e-8
                        checks.append(dict(seed=seed,period=j,model=model,rep=rep,error=error,
                                           packed=row["x"],result=row["own"]))
    assert len(checks)==232
    save_json(ROOT/"old.json",dict(digest=digest,checks=checks))
    return dict(count=len(checks),error=max(t["error"] for t in checks),digest=digest)


@torch.no_grad()
def evaluate(run):
    run.cfg["horizon"]=6
    rows,paths,_=run.sim.draw(run.agent,TEST,stream=128)
    assert run.agent.cfg["horizon"]==6
    errors=[]
    for path in paths:
        for t in path:
            lp=decision(run.agent.actor,t.inputs,t.caps,action=t.action)[1].item()
            errors.append(abs(lp-t.logp))
            assert errors[-1]<1e-8
    out=dict(rows=rows,metrics=quality(rows),step=run.step,error=max(errors))
    save_json(run.folder/f"eval-{run.step:03d}.json",out)
    return out


def main():
    assert __debug__ and not (ROOT/"manifest.json").exists()
    ROOT.mkdir(parents=True,exist_ok=True)
    start=monotonic()
    guard=Timer(2700,lambda:os._exit(124))
    guard.daemon=True
    guard.start()
    meta=dict(sha=version(),entry=sha(Path(__file__)),software=software(),done=False,
              updates=0,value_steps=0,eval={},progress=[])
    save_json(ROOT/"manifest.json",meta)
    try:
        dll=setup()
        runs={}
        for model in ORIGINS:
            cfg=dict(read(CONFIG),seed=model)
            assert cfg["workers"]==cfg["batch"]==8 and cfg["horizon"]==3 and cfg["value_steps"]==10
            assert cfg["train_first"]==128790001
            folder=ROOT/str(model)
            folder.mkdir(exist_ok=False)
            run=Training(Simulation(dll,limit=768),folder,cfg)
            run.initialize(model)
            run.save()
            runs[model]=run

        def record(tag):
            calls=sum(r.sim.calls for r in runs.values())
            size=sum(p.stat().st_size for p in ROOT.rglob("*") if p.is_file())
            assert size<480000000 and calls<=1536
            meta.update(calls=calls,seconds=monotonic()-start,size=size)
            meta["progress"].append([tag,calls,meta["seconds"],size])
            save_json(ROOT/"manifest.json",meta)
            print(tag,calls,round(meta["seconds"],1),size,flush=True)

        meta["old"]=verify_old(runs)
        record("verified")
        with ThreadPoolExecutor(max_workers=2) as pool:
            for j in range(1,25):
                tasks=[pool.submit(r.sample) for r in runs.values()]
                batches=[f.result() for f in tasks]
                compare(batches[0][0],batches[1][0])
                if j==1:
                    meta["first_variance"]=[float(np.var([p for r in b[0] for p in periods(r) if p is not None]))
                                            for b in batches]
                    assert all(np.isfinite(v) and v>0 for v in meta["first_variance"])
                tasks=[pool.submit(r.update,b) for r,b in zip(runs.values(),batches)]
                results=[f.result() for f in tasks]
                meta["updates"]+=sum(int(x["stats"]["updated"]) for x in results)
                meta["value_steps"]+=20
                print("metrics",j,*[x["metrics"] for x in results],flush=True)
                if j%8==0:
                    for k,r in runs.items():
                        loaded=Training.load(r.sim,r.folder/f"policy-{j:03d}.pt")
                        assert loaded.step==j and loaded.origin==r.origin
                        runs[k]=loaded
                record(f"train-{j}")
            previous={}
            for j in (0,24):
                frozen={k:Training.load(r.sim,r.folder/f"policy-{j:03d}.pt") for k,r in runs.items()}
                tasks={k:pool.submit(evaluate,r) for k,r in frozen.items()}
                outcomes={k:f.result() for k,f in tasks.items()}
                compare(*[x["rows"] for x in outcomes.values()])
                for k,x in outcomes.items():
                    if j==0:
                        previous[k]=x["rows"]
                    else:
                        meta["eval"][k]=compare(previous[k],x["rows"])
                    print("eval",k,j,x["metrics"],flush=True)
                record(f"eval-{j}")
        meta["done"]=True
        record("done")
    finally:
        guard.cancel()
