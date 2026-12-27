"""Frozen, same-state intervention on every internal draw. Never used as experience."""
from contextlib import closing
import json
from pathlib import Path
import subprocess
from time import perf_counter
import numpy as np
import torch

from agents.rank176 import sample, replay
from simulation.agentd175_env import AgentDEnv, build_engine
from training.learn175 import pack
from training.learn176 import Learner
from training.joint175 import path_id, publish, restore, digest

BASE = Path(__file__).resolve().parents[2]
ROOT = BASE / "runs/results/REBUILD176"


def pairwise(a,b):
    i,j = np.triu_indices(len(a),1)
    diff = (a[i]-a[j])*(b[i]-b[j])
    return dict(correct=int((diff>0).sum()), ties=int((diff==0).sum()),pairs=len(i))


def one(env, policy, prev, seed, fp, folder):
    obs=env.observe()
    s=pack(obs,prev,"F")
    rng=np.random.default_rng(np.random.SeedSequence([176,seed,env.t]))
    path=sample(policy,s,obs,rng)
    gap=replay(policy,path,obs)
    before=env.fingerprint()
    actual=[]
    external=None
    p=path.logits.double().softmax(0).numpy()
    for i,x in enumerate(path.bundle.x):
        with closing(env.fork()) as e:
            if e.fingerprint()!=before:
                raise AssertionError("fork")
            result=e.step(x)
            source=(e.fingerprint()[0],result["arrived"])
            if external is not None and external!=source:
                raise AssertionError("exogenous stream")
            external=source
            actual.append(result)
            fp.write(json.dumps(dict(t=env.t,i=i,selected=i==path.index,
                                     expected=float(path.estimates[i]),prob=float(p[i]),
                                     cost=result["cost"],pending=result["boundary_pending"]))+"\n")
            fp.flush()
    if env.fingerprint()!=before:
        raise AssertionError("intervention mutated physical state")
    t=env.t
    committed=env.step(path.x)
    if not np.array_equal(committed["dwell"],actual[path.index]["dwell"]):
        raise AssertionError("chosen branch does not reproduce")
    data=np.array([row["cost"] for row in actual])/1.e6
    prediction=path.estimates.numpy()
    with (folder/f"bank_{t:03d}.npz").open("xb") as fh:
        np.savez(fh,x=path.bundle.x,order=path.order,indices=path.bundle.ids,choice=path.index,
                 proposal_logp=path.bundle.logp.numpy(),prob=p,estimates=prediction,
                 prediction=path.prediction.numpy(),parts=path.parts.numpy(),
                 features=path.features.numpy(),state_t=t,
                 actual=np.stack([np.concatenate([a["feedback"],a["dwell"]]) for a in actual]))
    return committed["feedback"], dict(t=t,replay_error=gap,ranking=pairwise(data,prediction),
        ranking_selector=pairwise(data,-p),uniform_area_million=float(data.mean()),
        expected_area_million=float(data@p),min_area_million=float(data.min()),
        sampled_area_million=float(data[path.index]),p_max=float(p.max()),
        arrived_cumulative=external[1],max_pending=max(a["boundary_pending"] for a in actual))


def audit(label,seed=176811,run=None,train_seed=176001,states=(0,3)):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    start=perf_counter()
    dll=build_engine(ROOT)
    folder=ROOT/path_id(label)
    folder.mkdir(exist_ok=False)
    meta=None
    if run:
        saved=ROOT/path_id(run)
        meta=json.loads((saved/"run.json").read_text(encoding="utf8"))
        if digest(dll)!=meta["dll"]:
            raise ValueError("simulator differs")
        train_seed=meta["seed"]
    torch.manual_seed(train_seed)
    learner=Learner(meta["variant"] if meta else "F",meta["settings"]["size"] if meta else 16)
    n=restore(saved,learner,None,None,meta)[0] if meta else 0
    log=dict(train_seed=train_seed,seed=seed,step=n,run=run,states=list(states),
             commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True,cwd=BASE).strip())
    publish(folder/"setup.json",log)
    rows=[]
    with (folder/"pairs.jsonl").open("x",encoding="utf8") as fp, closing(AgentDEnv(dll,seed)) as e:
        prev=np.zeros(3296)
        for t in range(max(states)+1):
            if t in states:
                prev,row=one(e,learner.policy,prev,seed,fp,folder)
                print(json.dumps(row),flush=True)
                rows.append(row)
            else:
                obs=e.observe()
                rng=np.random.default_rng(np.random.SeedSequence([176,seed,t]))
                prev=e.step(sample(learner.policy,pack(obs,prev,"F"),obs,rng).x)["feedback"]
    publish(folder/"summary.json",dict(**log,results=rows,seconds=perf_counter()-start))
    return rows
