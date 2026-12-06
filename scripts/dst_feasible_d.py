"""Continue the two sealed D64 policies under paired deployment objectives."""
import argparse
from dataclasses import replace
from pathlib import Path
import time
import traceback

import torch

from edge_d.world import stable_seed
from edge_joint.adaptive_storage import publish,run_lock
from edge_joint.deployment_constraint import CostDelayScale,DeploymentConstraint,MultiplierGate
from edge_joint.feasible_deployment import ComponentGate,FeasibleDeployment
from scripts import dst_constrained as old, dst_graph_d as graph


ROOT=Path("runs/results/DST_FEASIBLE_D")
DOC=Path("research/DST_FEASIBLE_D")
PRIOR=Path("research/DST_CONSTRAINED")
BASE="2587b5f2b2db63d932f6097b6a8bfc1139bd3514"
EXECUTION="69fe09c8e50f4ebdcc1ad29ff2cf3fe2862ca898"
SEEDS,ARMS=old.SEEDS,old.ARMS
LIMIT=1056
BUDGET={"A":dict(train=168,eval=128),"B":dict(train=168,eval=64)}
require,write,mature,frozen,physics=old.require,old.write,old.mature,old.frozen,old.physics


def cases(seed):
    for name,part,mode,slots,index in (("train","T","fluctuate",168,0),("growth","test","grow",32,0),
                                       ("decline","test","decline",32,1)):
        def key(stream):
            return stable_seed("DST_FEASIBLE_D.v1",seed,name,stream)
        yield dict(id=f"DST_FEASIBLE_D.{seed}.{name}",seed=seed,part=part,index=index,slots=slots,
                   training_start=0,split="train" if name=="train" else "holdout",
                   lifecycle=dict(plan_seed=key("plan"),mode=mode,offset=0),
                   **{k:key(k) for k in ("population","scene","decoder","traffic")})


def world(case,candidate):
    return mature._world(case,candidate,asset_root=ROOT/"external")


def restore(seed,entry,scale_config,component=False):
    checkpoint=torch.load(entry["path"],map_location="cpu",weights_only=False)
    require(checkpoint["updates"]==64 and mature.digest(checkpoint["actor"])==entry["actor"],"D64 identity")
    actor,original=graph.instantiate(seed,"C")
    gate=MultiplierGate(original,scale_config["initial_lambda"])
    actor.load_state_dict(checkpoint["actor"])
    gate.load_state_dict(checkpoint["baseline"])
    gate.multiplier=checkpoint["multiplier"]
    if component:
        gate=ComponentGate(gate)
    return actor,gate,checkpoint


def register():
    require(not (ROOT/"seal.json").exists() and not frozen.git("status","--porcelain","--untracked-files=no"),"Seal committed source")
    protected=("edge_d","edge_s","configs","comparison","edge_joint/adaptive_physics.py","edge_joint/joint_timing.py",
               "edge_joint/graph_placement.py","research/DST_CONSTRAINED","research/DST_COST_D",
               "research/DST_GRAPH_D","research/DST_CF_D","research/DST_DYNAMIC")
    require(not frozen.git("diff",BASE,"HEAD","--name-only","--",*protected),"Protected source or evidence drift")
    previous=mature.read(PRIOR/"verification.json")
    require(previous["completion"]["source"]==EXECUTION and previous["completion"]["completed"]==3072,
            "Original physical execution identity")
    prev=previous["seal"]
    scale=CostDelayScale(**prev["scale"])
    require((scale.cost,scale.requests,scale.target)==(.029711367829068105,510.880859375,.4),"Sealed optimization units")
    p=mature.read(old.PROTOCOL)
    manifest=mature.read(PRIOR/"manifest.json")
    inputs={}
    for path in (old.PROTOCOL,PRIOR/"manifest.json",PRIOR/"verification.json",old.RESOURCE):
        old.add_input(inputs,path)
    slate,models,recent,history={},{},{},{}
    known=list(p["cases"])+[c for table in prev["cases"].values() for caseset in table.values() for c in caseset]
    for path in (Path("research/DST_CF_D/verification.json"),Path("research/DST_COST_D/verification.json")):
        archive=mature.read(path)
        data=archive["seal"] if "seal" in archive else archive
        known.extend(c for s in data["cases"].values() for c in s["eval"])
        old.add_input(inputs,path)
    for seed in SEEDS:
        sid=str(seed)
        train,growth,decline=cases(seed)
        slate[sid]=dict(train=train,eval=[growth,decline])
        node=manifest[sid]["B"]
        entry=node["checkpoints"]["64"]
        old.add_input(inputs,entry["path"],entry["sha256"])
        actor,g,checkpoint=restore(seed,entry,prev)
        _,part,_=restore(seed,entry,prev,component=True)
        with torch.no_grad():
            x=torch.eye(12)
            for multiplier in (0.,g.reference,checkpoint["multiplier"],2*g.reference):
                g.multiplier=part.multiplier=multiplier
                torch.testing.assert_close(g(x)[1],part(x)[1],atol=1e-4,rtol=1e-6)
        old.add_input(inputs,mature.ROOT/"multi"/f"seed{seed}/models/last.pt",frozen.MODEL_SHA[seed])
        old.add_input(inputs,mature.ROOT/"multi"/f"seed{seed}/compact/test.0.2h.json")
        scheduler,replay,cfg,identity=graph.s_model(seed,p)
        require(cfg.gamma==.99 and cfg.sigma==.5 and not cfg.d_load_conditioned_credit,"Original policy update parameters")
        s_hash=mature.digest(scheduler.state_dict())
        require(s_hash==prev["models"][sid]["s"] and identity==prev["models"][sid]["checkpoint_state"],"Frozen S identity")
        models[sid]=dict(checkpoint=entry,optimizer=mature.digest(checkpoint["optimizer"]),
                         value_optimizer=mature.digest(checkpoint["value_optimizer"]),
                         multiplier=checkpoint["multiplier"],s=s_hash,replay=mature.digest(mature.replay_snapshot(replay)))
        all_cohorts=[]
        history[sid]=[]
        for i in range(4):
            item=node["results"][f"train{i}"]
            old.add_input(inputs,item["path"],item["sha256"])
            data=mature.read(item["path"])
            require(data["training"] and data["s_before"]==data["s_after"]==s_hash,"Train-only initialization evidence")
            all_cohorts.extend(dict(period=r["period"],penalty_seconds=penalty,requests=n)
                               for r in data["rows"] for penalty,n in (scale.totals(r),))
            history[sid].append(item)
        require(len(all_cohorts)==512 and data["d_after"]==entry["actor"],"True continuation lineage")
        recent[sid]=all_cohorts[-32:]
        for case in (train,growth,decline):
            world(case,p["candidate"])
            for kind in ("plans","plan_identities"):
                old.add_input(inputs,ROOT/"external"/kind/f"{case['lifecycle']['plan_seed']}.json")
    new=[c for s in slate.values() for c in (s["train"],*s["eval"])]
    for key in (lambda c:c["lifecycle"]["plan_seed"],*(lambda c,k=k:c[k] for k in ("population","scene","decoder","traffic"))):
        require(len({key(c) for c in new})==6 and not {key(c) for c in new}&{key(c) for c in known},"New stream collision")
    sources={p:mature.sha(p) for p in ("scripts/dst_feasible_d.py","scripts/dst_feasible_report.py",
        "scripts/dst_constrained.py","scripts/dst_graph_d.py","edge_joint/adaptive_training.py",
        "edge_joint/feasible_deployment.py","research/DST_FEASIBLE_D/PROTOCOL.md")}
    seal=dict(source=frozen.head(),parent=EXECUTION,source_files=sources,inputs=inputs,cases=slate,models=models,
        history=history,recent=recent,scale=prev["scale"],initial_lambda=prev["initial_lambda"],dual_lr=prev["dual_lr"],
        budget=LIMIT,longest_job=296,arm_budget=BUDGET,gates=prev["gates"],optimizer_updates=21,auxiliary_updates=0,
        smoke=dict(gate_seconds=180,per_worker_gs=8,included=True),time=mature.now().isoformat())
    write(ROOT/"seal.json",seal)
    print(f"Sealed verified D64 lineage, 1056 GS and four workers. Prior scored E2E {[sum(r['penalty_seconds'] for r in x)/sum(r['requests'] for r in x) for x in recent.values()]}",flush=True)


def worker(seed,arm):
    seal=mature.read(ROOT/"seal.json")
    require((ROOT/"started.json").exists() and seal["source"]==frozen.head() and seed in SEEDS and arm in ARMS,"Worker identity")
    job=old.Job(seed,arm,ROOT,BUDGET[arm])
    try:
        sid=str(seed)
        p=mature.read(old.PROTOCOL)
        physics.ForkableMeasuredSimulator=graph.ExecutionFeedbackSimulator
        s,replay,cfg,_=graph.s_model(seed,p)
        model=seal["models"][sid]
        actor,gate,initial=restore(seed,model["checkpoint"],seal,arm=="B")
        opt=torch.optim.Adam(actor.parameters(),lr=cfg.d_lr)
        opt.load_state_dict(initial["optimizer"])
        value_opt=torch.optim.Adam(gate.value.parameters(),lr=.001)
        require(mature.digest(opt.state_dict())==model["optimizer"] and mature.digest(s.state_dict())==model["s"],
                "Actor optimizer and frozen S restore")
        scale=CostDelayScale(**seal["scale"])
        if arm=="A":
            offset=initial["offset"].clone()
            value_opt.load_state_dict(initial["value_optimizer"])
            require(mature.digest(value_opt.state_dict())==model["value_optimizer"],"Original baseline optimizer restore")
            objective=DeploymentConstraint(scale,gate,cfg.gamma,seal["dual_lr"])
        else:
            offset=None
            cfg=replace(cfg,d_advantage_calibration=False)
            objective=FeasibleDeployment(scale,gate,cfg.gamma,seal["dual_lr"],seal["recent"][sid])
        started=time.perf_counter()

        def smoke(rows,log):
            require(len(rows)==8 and log["update"]==65 and log["d_samples"]==8 and log["d_change"]>0
                    and len(log["constraint"]["cohorts"])==7,"Continued causal optimization")
            sample=graph.fp([(r["request_sha256"],r["active_matrix"],r["d_latent"],r.get("reward_raw")) for r in rows])
            write(job.folder/"ready.json",dict(fingerprint=sample,d_change=log["d_change"],
                seconds_per_gs=(time.perf_counter()-started)/8,
                mode=log["constraint"].get("mode_used"),lambda_after=gate.multiplier))
            until=time.perf_counter()+seal["smoke"]["gate_seconds"]
            while not (ROOT/"proceed.json").exists():
                require(time.perf_counter()<until and not (ROOT/"STOP").exists(),"Smoke cancelled or timed out")
                time.sleep(.25)

        slate=seal["cases"][sid]
        n=graph.rollout(job,slate["train"],p,actor,gate,s,replay,cfg,"train.continue",64,(opt,value_opt,offset),
            algorithm_arm="C",world_factory=world,objective=objective,smoke_check=smoke,smoke_at=65,checkpoint_step=lambda _:None)
        require(n==85,"Exactly 21 actual continued updates")
        path=job.folder/"D85.pt"
        publish(path,dict(actor=actor.state_dict(),baseline=gate.state_dict(),optimizer=opt.state_dict(),
            value_optimizer=value_opt.state_dict(),offset=offset,updates=n,multiplier=gate.multiplier,
            recent=list(objective.recent) if arm=="B" else None))
        trained=mature.digest(actor.state_dict())
        actor.load_state_dict(torch.load(path,weights_only=False,map_location="cpu")["actor"])
        require(mature.digest(actor.state_dict())==trained,"Durable D85 checkpoint")
        for i,c in enumerate(slate["eval"]):
            graph.rollout(job,c,p,actor,gate,s,replay,cfg,f"eval85.{i}",85,algorithm_arm="C",world_factory=world)
        if arm=="A":
            actor,gate,_=restore(seed,model["checkpoint"],seal)
            for i,c in enumerate(slate["eval"]):
                graph.rollout(job,c,p,actor,gate,s,replay,cfg,f"eval64.{i}",64,algorithm_arm="C",world_factory=world)
        require(job.counts==BUDGET[arm] and mature.digest(mature.replay_snapshot(replay))==model["replay"],"Budget or frozen S replay")
        write(job.folder/"done.json",dict(actor=trained,counts=job.counts,checkpoint=dict(path=path.as_posix(),
            sha256=mature.sha(path)),optimizer_updates=21))
    except Exception:
        write(job.folder/"failure.json",dict(counts=job.counts,traceback=traceback.format_exc()))
        raise


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase",choices=("all","register","run","report","worker"))
    cli.add_argument("seed",type=int,nargs="?")
    cli.add_argument("arm",nargs="?")
    args=cli.parse_args()
    torch.set_num_threads(1)
    if args.phase=="worker":
        worker(args.seed,args.arm)
        return
    with run_lock(ROOT):
        if args.phase in ("all","register"):
            register()
        if args.phase in ("all","run"):
            old.run(ROOT,"scripts.dst_feasible_d")
        if args.phase in ("all","run","report"):
            from scripts.dst_feasible_report import report
            report()


if __name__=="__main__":
    main()
