"""One sealed, paired primal-dual Agent-D experiment."""
import argparse
from dataclasses import asdict
from datetime import timedelta
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

import numpy as np
import torch

from edge_d.world import stable_seed
from edge_joint.adaptive_storage import append,publish,run_lock
from edge_joint.deployment_constraint import CostDelayScale,DeploymentConstraint,MultiplierGate
from scripts import dst_graph_d as graph


ROOT=Path("runs/results/DST_CONSTRAINED")
DOC=Path("research/DST_CONSTRAINED")
BASE="07cf17e3f0b510594a5c09067b89c1a7e3fdcb05"
SEEDS=graph.SEEDS
ARMS=("A","B")
UPDATES=(0,16,32,64)
TARGET=.400
PER_JOB={"train":512,"eval":256}
LIMIT=4*sum(PER_JOB.values())
PROTOCOL=graph.mature.ROOT/"protocol.json"
RESOURCE=Path("runs/results/EXP114/resource_tables.json")
HISTORY=Path("research/DST_CF_D/manifest.json")
MATURE=Path("research/DST_DYNAMIC/evidence/comparison.json")
require,write,mature,frozen,physics=graph.require,graph.write,graph.mature,graph.frozen,graph.physics


def cases(seed,protocol):
    def key(i,label):
        return stable_seed("DST_CONSTRAINED.holdout.v1",seed,i,label)
    train=[next(c for c in protocol["cases"] if (c["seed"],c["part"],c["index"])==(seed,"T",i))|{"slots":n}
           for i,n in enumerate((168,168,168,8))]
    holdout=[dict(id=f"DST_CONSTRAINED.{seed}.holdout.{i}",seed=seed,part="test",index=i,slots=32,
                  training_start=0,split="holdout",lifecycle=dict(plan_seed=key(i,"plan"),mode=mode,offset=0),
                  **{k:key(i,k) for k in ("population","scene","decoder","traffic")})
             for i,mode in enumerate(("grow","decline"))]
    return dict(train=train,eval=holdout)


def world(case,candidate):
    return mature._world(case,candidate,asset_root=ROOT/"external" if case["id"].startswith("DST_CONSTRAINED.") else None)


def add_input(inputs,path,expected=None):
    value=mature.sha(path)
    require(expected is None or value==expected,f"Input hash mismatch {path}")
    inputs[Path(path).as_posix()]=value


def evidence(inputs):
    history=mature.read(HISTORY)
    mature_reference=mature.read(MATURE)
    mature_runs=[]
    for row in mature_reference.values():
        metrics=row["metrics"]["fixed2"]
        mature_runs.append(dict(seed=row["seed"],mode=row["mode"],penalized=metrics["task_penalized"],
                                requests=metrics["requests"],total=metrics["total"],
                                reliable=not any(metrics[k] for k in ("censored","dropped","terminal","severe"))))
    feasible=[r for r in mature_runs if r["penalized"]<=TARGET and r["reliable"]]
    require(all(any(r["seed"]==seed and r["mode"]==mode for r in feasible) for seed in SEEDS for mode in ("grow","decline")),
            "400 ms feasibility not established on both mature seeds and dynamic regimes")
    past=[]
    cost,requests=[],[]
    for seed in SEEDS:
        refs=history[str(seed)]["A"]["results"]
        for phase in ("train0","train1"):
            item=refs[phase]
            add_input(inputs,item["path"],item["sha256"])
            data=mature.read(item["path"])
            rows=data["rows"]
            cost.extend(r["holding_cost"]+r["switch_cost"] for r in rows)
            requests.extend(r["requests"] for r in rows)
            past.append(dict(seed=seed,phase=phase,gs=len(rows),requests=sum(r["requests"] for r in rows),
                             penalized=data["metrics"]["task_penalized"]))
    require(len(cost)==len(requests)==512,"Training-only scale corpus")
    scale=CostDelayScale(math.fsum(cost)/len(cost),math.fsum(requests)/len(requests),TARGET)
    require(scale.cost>0 and scale.requests>0,"Positive reference scales")
    return scale,dict(mature_fixed2=mature_runs,early_training=past,scale_gs=len(cost))


def register():
    require(not (ROOT/"seal.json").exists() and not frozen.git("status","--porcelain","--untracked-files=no"),
            "Commit source and seal once")
    protected=("edge_d","edge_s","configs","comparison","edge_joint/adaptive_physics.py","edge_joint/joint_timing.py",
               "edge_joint/adaptive_training.py","edge_joint/graph_placement.py")
    require(not frozen.git("diff",BASE,"HEAD","--name-only","--",*protected),"Protected physics or policies changed")
    p=mature.read(PROTOCOL)
    inputs={}
    for path in (PROTOCOL,HISTORY,MATURE,Path("research/DST_COST_D/verification.json"),Path("research/EXP093/LEARNING_PROTOCOL.md")):
        add_input(inputs,path)
    add_input(inputs,RESOURCE,p["resource_table_sha"])
    scale,feasibility=evidence(inputs)
    existing=list(p["cases"])
    existing.extend(c for z in mature.read(Path("research/DST_COST_D/verification.json"))["cases"].values() for c in z["eval"])
    existing.extend(c for z in mature.read(Path("runs/results/DST_CF_D/verified/seal.json"))["cases"].values() for c in z["eval"])
    table={str(s):cases(s,p) for s in SEEDS}
    new=[c for slate in table.values() for c in slate["eval"]]
    for key in (lambda c:c["lifecycle"]["plan_seed"],*(lambda c,k=k:c[k] for k in ("traffic","population","decoder","scene"))):
        require(len({key(c) for c in new})==4 and not {key(c) for c in new}&{key(c) for c in existing},"Holdout identity collision")
    frozen_models={}
    for seed in SEEDS:
        s,replay,cfg,model=graph.s_model(seed,p)
        actor,gate=graph.instantiate(seed,"C")
        require(cfg.gamma==.99 and len(graph.SEEDS)==2 and cfg.sigma==.5,"Original Gaussian and discount")
        frozen_models[str(seed)]=dict(s=mature.digest(s.state_dict()),checkpoint_state=model,
            replay=mature.digest(mature.replay_snapshot(replay)),d0=mature.digest(actor.state_dict()),
            baseline0=mature.digest(gate.state_dict()))
        folder=mature.ROOT/"multi"/f"seed{seed}"
        add_input(inputs,folder/"models/last.pt",frozen.MODEL_SHA[seed])
        add_input(inputs,folder/"compact/test.0.2h.json")
        for split in table[str(seed)].values():
            for case in split:
                world(case,p["candidate"])
                root=ROOT/"external" if case in new else mature.ROOT
                for part in ("plans","plan_identities"):
                    add_input(inputs,root/part/f"{case['lifecycle']['plan_seed']}.json")
    initial=10*TARGET/scale.cost
    sources={p:mature.sha(p) for p in ("scripts/dst_graph_d.py","scripts/dst_constrained.py",
        "scripts/dst_constrained_report.py","edge_joint/deployment_constraint.py","research/DST_CONSTRAINED/PROTOCOL.md")}
    seal=dict(source=frozen.head(),time=mature.now().isoformat(),target=TARGET,scale=asdict(scale),initial_lambda=initial,
        dual_lr=initial/4.,cases=table,source_files=sources,inputs=inputs,feasibility=feasibility,models=frozen_models,
        budget=LIMIT,per_job=PER_JOB,smoke=dict(gate_seconds=180,per_worker_gs=8,included=True),
        gates=dict(p99_increase_ms=10.,cost_reduction_pct=1.,severe_threshold=-20.))
    write(ROOT/"seal.json",seal)
    print(f"Mature fixed2 supports 400 ms; early D averaged above it. Scales {asdict(scale)}; budget {LIMIT}",flush=True)


class Job:
    def __init__(self,seed,arm,root=ROOT,budget=None):
        self.seed,self.arm=seed,arm
        self.root=root
        self.budget=PER_JOB if budget is None else budget
        self.folder=root/f"{seed}.{arm}"
        self.folder.mkdir()
        self.path=self.folder/"attempts.jsonl"
        self.counts=dict.fromkeys(PER_JOB,0)

    def start(self,phase,gs,tail):
        category="train" if phase.startswith("train") else "eval"
        require(not (self.root/"STOP").exists() and self.counts[category]<self.budget[category],"Stop or budget")
        self.counts[category]+=1
        append(self.path,[dict(event="start",category=category,phase=phase,gs=gs,tail=tail)])

    def end(self,phase,gs,elapsed):
        append(self.path,[dict(event="complete",phase=phase,gs=gs,seconds=elapsed)])


def worker(seed,arm):
    seal=mature.read(ROOT/"seal.json")
    require((ROOT/"started.json").exists() and seal["source"]==frozen.head() and seed in SEEDS and arm in ARMS,"Worker identity")
    job=Job(seed,arm)
    try:
        physics.ForkableMeasuredSimulator=graph.ExecutionFeedbackSimulator
        p=mature.read(PROTOCOL)
        s,replay,cfg,_=graph.s_model(seed,p)
        actor,gate=graph.instantiate(seed,"C")
        model=seal["models"][str(seed)]
        require(mature.digest(actor.state_dict())==model["d0"] and mature.digest(gate.state_dict())==model["baseline0"]
                and mature.digest(s.state_dict())==model["s"],"Paired initialization")
        objective=None
        if arm=="B":
            gate=MultiplierGate(gate,seal["initial_lambda"])
            objective=DeploymentConstraint(CostDelayScale(**seal["scale"]),gate,cfg.gamma,seal["dual_lr"])
        opt=torch.optim.Adam(actor.parameters(),lr=cfg.d_lr)
        value_opt=torch.optim.Adam(gate.value.parameters(),lr=.001)
        offset=torch.zeros(8)
        checkpoints={}

        def checkpoint(n):
            if n not in UPDATES:
                return
            path=job.folder/f"D{n}.pt"
            publish(path,dict(actor=actor.state_dict(),baseline=gate.state_dict(),optimizer=opt.state_dict(),
                              value_optimizer=value_opt.state_dict(),offset=offset,updates=n,
                              multiplier=gate.multiplier if objective is not None else None))
            checkpoints[str(n)]=dict(path=path.as_posix(),sha256=mature.sha(path),actor=mature.digest(actor.state_dict()))

        started=time.perf_counter()

        def smoke(rows,log):
            require(len(rows)==8 and log["d_samples"]==8 and log["d_change"]>0 and
                    (objective is None or len(log["constraint"]["cohorts"])==7),"Effective causal smoke update")
            fingerprint=graph.fp([(r["request_sha256"],r["active_matrix"],r["d_latent"],r.get("reward_raw"))
                                  for r in rows])
            write(job.folder/"ready.json",dict(fingerprint=fingerprint,seconds_per_gs=(time.perf_counter()-started)/8,
                                              d_change=log["d_change"],lambda_after=gate.multiplier if objective else None))
            until=time.perf_counter()+seal["smoke"]["gate_seconds"]
            while not (ROOT/"proceed.json").exists():
                require(time.perf_counter()<until and not (ROOT/"STOP").exists(),"Smoke barrier stopped")
                time.sleep(.25)

        slate=seal["cases"][str(seed)]
        checkpoint(0)
        n=0
        for i,c in enumerate(slate["train"]):
            n=graph.rollout(job,c,p,actor,gate,s,replay,cfg,f"train{i}",n,(opt,value_opt,offset),algorithm_arm="C",
                            world_factory=world,smoke_check=smoke,objective=objective,checkpoint_step=checkpoint)
        require(n==64 and tuple(map(int,checkpoints))==UPDATES,"64 actual D updates")
        for name,entry in checkpoints.items():
            saved=torch.load(entry["path"],weights_only=False,map_location="cpu")
            actor.load_state_dict(saved["actor"])
            gate.load_state_dict(saved["baseline"])
            if objective is not None:
                gate.multiplier=saved["multiplier"]
            require(mature.digest(actor.state_dict())==entry["actor"],"Checkpoint round trip")
            for i,c in enumerate(slate["eval"]):
                graph.rollout(job,c,p,actor,gate,s,replay,cfg,f"eval{name}.{i}",int(name),algorithm_arm="C",world_factory=world)
        require(job.counts==PER_JOB and mature.digest(mature.replay_snapshot(replay))==model["replay"],"Budget or frozen S replay")
        write(job.folder/"done.json",dict(checkpoints=checkpoints,counts=job.counts,updates=n))
    except Exception:
        write(job.folder/"failure.json",dict(counts=job.counts,traceback=traceback.format_exc()))
        raise


def run(root=ROOT,module="scripts.dst_constrained"):
    seal=mature.read(root/"seal.json")
    require(not (root/"started.json").exists() and frozen.head()==seal["source"]
            and not frozen.git("status","--porcelain","--untracked-files=no"),"Run and source seal")
    for path,value in (seal["inputs"]|seal["source_files"]).items():
        require(mature.sha(path)==value,f"Sealed input changed {path}")
    start=mature.now()
    write(root/"started.json",dict(start=start.isoformat()))
    children={}
    failures=[]
    checked=False
    env=os.environ|{k:"1" for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS")}
    try:
        for seed in SEEDS:
            for arm in ARMS:
                name=f"{seed}.{arm}"
                log=(root/f"{name}.log").open("xb")
                proc=subprocess.Popen([sys.executable,"-u","-m",module,"worker",str(seed),arm],
                    stdout=log,stderr=subprocess.STDOUT,env=env,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
                children[name]=(proc,log)
        while children:
            for name,(proc,log) in list(children.items()):
                code=proc.poll()
                if code is not None:
                    log.close()
                    del children[name]
                    print(f"{name} exited {code}",flush=True)
                    if code:
                        failures.append(name)
                        (root/"STOP").touch()
            if not checked and not failures:
                paths=[root/f"{s}.{a}"/"ready.json" for s in SEEDS for a in ARMS]
                if all(f.exists() for f in paths):
                    checks=[mature.read(f) for f in paths]
                    require(all(checks[i]["fingerprint"]==checks[i+1]["fingerprint"] for i in (0,2)),
                            "Paired physical smoke mismatch")
                    rates=[x["seconds_per_gs"] for x in checks]
                    longest=seal.get("longest_job",sum(PER_JOB.values()))
                    eta=[(mature.now()+timedelta(seconds=(longest-8)*max(rates)*k+20)).isoformat()
                         for k in (.9,1.25)]
                    write(root/"proceed.json",dict(smoke=checks,eta=eta))
                    checked=True
                    print(f"Four workers; 8 GS each paired smoke passed, rate {rates}, ETA {eta}",flush=True)
            time.sleep(.5)
    except Exception:
        failures.append("supervisor")
        raise
    finally:
        if children:
            (root/"STOP").touch()
            for proc,log in children.values():
                proc.wait()
                log.close()
        counts=dict.fromkeys(PER_JOB,0)
        completed,tail=0,0
        for path in root.glob("20*/attempts.jsonl"):
            for row in frozen.legacy.rows_read(path):
                if row["event"]=="start":
                    counts[row["category"]]+=1
                    tail+=row["tail"]
                else:
                    completed+=1
        write(root/"completion.json",dict(source=seal["source"],attempted=counts,completed=completed,tail_seconds=tail,
            failures=failures,seconds=(mature.now()-start).total_seconds()))
    require(sum(counts.values())==completed==seal["budget"] and not failures and checked,"Formal run incomplete")


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase",choices=("all","register","run","report","worker"))
    cli.add_argument("seed",type=int,nargs="?")
    cli.add_argument("arm",nargs="?")
    options=cli.parse_args()
    torch.set_num_threads(1)
    if options.phase=="worker":
        worker(options.seed,options.arm)
        return
    with run_lock(ROOT):
        if options.phase in ("all","register"):
            register()
        if options.phase in ("all","run"):
            run()
        if options.phase in ("all","run","report"):
            from scripts.dst_constrained_report import report
            report()


if __name__=="__main__":
    main()
