"""Cost-aware optional placement with strict reuse of the original A training."""
import argparse
from datetime import timedelta
from functools import partial
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from types import SimpleNamespace

import numpy as np
import torch

from edge_d.world import stable_seed
from edge_joint.adaptive_physics import footprint
from edge_joint.adaptive_storage import append,run_lock
from edge_joint.graph_placement import GraphPlacement,observe,preference
from edge_joint.optional_placement_cost import cost_lambda,decode,holding_components,reference_cost
from scripts import dst_cf_d as cf, dst_graph_d as graph


ROOT=Path("runs/results/DST_COST_D")
DOC=Path("research/DST_COST_D")
HISTORY=cf.DOC/"manifest.json"
SEEDS=graph.SEEDS
LEVELS=(0.,.5,1.25)
DIRECT=48
FORMAL=dict(train_B=512,eval_A=384,eval_B=384,eval_C=128)
require,write,mature,fp,frozen,physics=cf.require,cf.write,cf.mature,cf.fp,cf.frozen,cf.physics
PROTOCOL,RESOURCE=cf.PROTOCOL,cf.RESOURCE
GATES=graph.GATE|dict(max_median_inference_decode_ratio=1.25)
MATCH=dict(replica_rel=.05,replica_min_abs=3,holding_rel=.05)


def holdouts(seed):
    def key(i,feature):
        return stable_seed("DST_COST_D.holdout.v1",seed,i,feature)
    return [dict(id=f"DST_COST_D.{seed}.holdout.{i}",seed=seed,part="test",index=i,slots=32,
                 training_start=0,split="holdout",
                 lifecycle=dict(plan_seed=key(i,"plan"),mode=mode,offset=0),
                 **{k:key(i,k) for k in ("population","scene","decoder","traffic")})
            for i,mode in enumerate(("grow","decline"))]


def world(case,candidate):
    root=ROOT/"external" if case["id"].startswith("DST_COST_D.") else None
    return mature._world(case,candidate,asset_root=root)


def actor_pair(seed):
    a,g=graph.instantiate(seed,"C")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(graph.seed_for(seed,"graph"))
        b=GraphPlacement(rank=2,cost_sensitive=True)
    require(all(torch.equal(a.state_dict()[k],b.state_dict()[k]) for k in a.state_dict()),"Common D initialization")
    return a,b,g


def cost_decode(cfg,env,arm,z,key,*,ref):
    if len(z)==212:
        return graph.decode(cfg,env,arm,z,key)
    p=decode(cfg,env,z,key,ref)
    frozen.legal(p.matrix,env)
    return p


def historical(seed,arm):
    return mature.read(HISTORY)[str(seed)][arm]


def verify_inputs(seed,p,s,replay,identity,refs,assets):
    old_seal=mature.read(cf.ROOT/"seal.json")
    old_result=mature.read(cf.ROOT/"completion.json")
    require(old_result["source"]==old_seal["source_sha"]=="e68ec2b8f0f4c2d2eff7a9f4024312ef5829f7c8"
            and old_result["attempted"]==cf.FORMAL and not old_result["failed"],"Historical formal execution identity")
    require(old_seal["cases"][str(seed)]["train"]==graph.cases_for(seed,p)["train"]
            and old_seal["checks"][str(seed)]["scheduler"]==mature.digest(s.state_dict())
            and old_seal["checks"][str(seed)]["replay"]==mature.digest(mature.replay_snapshot(replay))
            and old_seal["checks"][str(seed)]["model"]==identity,"Frozen S/train identity")
    for arm in ("A","B"):
        h=historical(seed,arm)
        for entry in (*h["checkpoints"].values(),h["attempts"],*(h["results"][k] for k in ("train0","train1"))):
            require(mature.sha(entry["path"])==entry["sha256"],f"Old result checksum {entry['path']}")
            assets[entry["path"]]=entry["sha256"]
        refs[arm]=h
    a,_,g=actor_pair(seed)
    checkpoint=torch.load(refs["A"]["checkpoints"]["0"]["path"],map_location="cpu",weights_only=False)
    require(mature.digest(a.state_dict())==mature.digest(checkpoint["actor"]) and
            mature.digest(g.state_dict())==mature.digest(checkpoint["gate"]) and not checkpoint["optimizer"]["state"],
            "Original C/retained A initialization")
    a_rows=[mature.read(refs["A"]["results"][phase]["path"]) for phase in ("train0","train1")]
    updates=[u["update"] for result in a_rows for u in result["updates"]]
    require(updates==list(range(1,33)) and all(x["case"]==c for x,c in zip(a_rows,graph.cases_for(seed,p)["train"],strict=True)),
            "Original A training continuity")
    require(all(x["s_before"]==x["s_after"]==old_seal["checks"][str(seed)]["scheduler"] for x in a_rows),
            "Historical A frozen S")
    return a_rows


def validate(seed,env,cfg,s,replay,ref):
    a,b,g=actor_pair(seed)
    obs=observe(env,None,None)
    rng=np.random.default_rng(stable_seed("DST_COST_D.zero.v1",seed))
    fee=holding_components(env)
    require(np.all(fee>0) and np.isfinite(fee).all() and reference_cost(env)==ref,"Frozen footprint reference")
    low,high=float(fee.sum(2).min()),float(fee.sum(2).max())
    require(high>low and 1.-low/ref>1.-high/ref,"Cost-aware relative ordering")
    with torch.no_grad():
        old,new=a(obs),b(obs)
    require(torch.equal(old,new[:212]) and len(new)==213,"Paired 212-dimensional output")
    evidence=[]
    for i in range(8):
        z=old.numpy()+cfg.sigma*rng.normal(size=212)
        key=stable_seed("DST_COST_D.zero-decode",seed,i)
        base=graph.decode(cfg,env,"C",z,key).matrix
        neg=cost_decode(cfg,env,"C",np.r_[z,-.2],key,ref=ref).matrix
        zero=cost_decode(cfg,env,"C",np.r_[z,0.],key,ref=ref).matrix
        run_in=cost_decode(cfg,env,"C",np.r_[z,1.25],key,ref=ref).matrix
        support=graph.at.decode_placement(cfg,env,z[:92],key,include_optional=False,
                                          preference=preference(z)).matrix
        require(np.array_equal(base,zero) and np.array_equal(base,neg) and
                np.all(base[support]) and np.all(run_in[support]),"Zero bitwise / unchanged coverage")
        require(np.isclose(fee[base].sum(),env.cost["holding_weight"]*footprint(env,base),rtol=1e-14),
                "Holding term reconciliation")
        evidence.append(int(np.count_nonzero(base!=run_in)))
    require(max(evidence)>0 and cost_lambda(-1.)==cost_lambda(0.)==0. and cost_lambda(2.)==2.,
            "Optional cost control is not effective")
    mu=b(obs)
    noise=rng.normal(size=(8,213))
    credit=[(None,graph.draw(mu,n,cfg.sigma)[1],g(torch.zeros(12))[1]) for n in noise]
    # Check the extra action explicitly joins the original product Gaussian.
    z,ell=graph.draw(mu,noise[0],cfg.sigma)
    normal=torch.distributions.Normal(mu,cfg.sigma)
    require(torch.allclose(ell,normal.log_prob(z)[:212].sum()+normal.log_prob(z)[212],atol=1e-4),
            "213-dimensional joint density")
    offset=torch.zeros(8)
    opt=torch.optim.Adam(b.parameters(),lr=cfg.d_lr)
    gopt=torch.optim.Adam(g.value.parameters(),lr=.001)
    head=graph.at.parameters(b.cost_head).clone()
    before=mature.digest(s.state_dict())
    info=graph.at.update(cfg,b,s,opt,replay,g,gopt,[dict(gs=i,action="REDEPLOY") for i in range(1,9)],
        credit,[],1,0,period_updates=SimpleNamespace(online_start=graph.at.parameters(s.online),
        target_start=graph.at.parameters(s.target),cursor=0,metrics=[],budget=0),
        return_targets=-torch.arange(1.,9.),d_credit_offset=offset)
    change=float((graph.at.parameters(b.cost_head)-head).norm())
    require(info["d_updates"]==1 and info["d_samples"]==8 and change>0.
            and mature.digest(s.state_dict())==before,"Cost head real optimizer path")
    return dict(a_parameters=sum(x.numel() for x in a.parameters()),b_parameters=sum(x.numel() for x in b.parameters()),
        h_ref=ref,hamming=evidence,synthetic_head_change=change,zero_bitwise=True,covered=True,
        min_landing_cost=low,max_landing_cost=high)


def register():
    require(not (ROOT/"seal.json").exists() and not frozen.git("status","--porcelain","--untracked-files=no"),"Seal current source once")
    protected=("edge_d/_engine","edge_s","configs","comparison","edge_joint/adaptive_training.py",
               "edge_joint/adaptive_physics.py","edge_joint/joint_timing.py","scripts/dst_cf_d.py")
    require(not frozen.git("diff","76aec537","HEAD","--name-only","--",*protected),"Protected source drift")
    p=mature.read(PROTOCOL)
    original=mature.read(cf.ROOT/"seal.json")
    old=p["cases"]+[c for x in original["cases"].values() for c in x["eval"]]
    new=[c for s in SEEDS for c in holdouts(s)]
    for key in ("decoder","traffic","population","scene"):
        require(len({c[key] for c in new})==4 and not {c[key] for c in new}&{c[key] for c in old},"Holdout collision")
    require(not {c["lifecycle"]["plan_seed"] for c in new}&{c["lifecycle"]["plan_seed"] for c in old},"Holdout plan collision")
    assets={x.as_posix():mature.sha(x) for x in (PROTOCOL,RESOURCE,HISTORY,cf.ROOT/"seal.json")}
    require(assets[RESOURCE.as_posix()]==p["resource_table_sha"],"Resource tables")
    cases,refs,anchors,checks={}, {}, {}, {}
    ref=None
    for seed in SEEDS:
        key=str(seed)
        train=graph.cases_for(seed,p)["train"]
        cases[key]=dict(train=train,eval=holdouts(seed))
        s,replay,cfg,identity=graph.s_model(seed,p)
        refs[key]={}
        a=verify_inputs(seed,p,s,replay,identity,refs[key],assets)
        env=world(train[0],p["candidate"])
        value=reference_cost(env)
        require(ref is None or ref==value,"Common reference resource table")
        ref=value
        checks[key]=validate(seed,env,cfg,s,replay,ref)|dict(s=mature.digest(s.state_dict()),
                    replay=mature.digest(mature.replay_snapshot(replay)),checkpoint=identity)
        rows=a[0]["rows"]
        pool=rows[1:32]
        med=float(np.median([r["offered_cpu_load"] for r in pool]))
        choice={}
        scores=(("high",lambda r:-r["offered_cpu_load"]),("low",lambda r:r["offered_cpu_load"]),
                ("high_holding",lambda r:-rows[r["period"]-2]["holding_cost"]),
                ("ordinary",lambda r:abs(r["offered_cpu_load"]-med)))
        for label,rank in scores:
            selected=min((r for r in pool if r["period"] not in choice),key=rank)
            choice[selected["period"]]=label
        anchors[key]=dict(states=choice,prefix=max(choice)-1)
        for c in (*train,*cases[key]["eval"]):
            world(c,p["candidate"])
            place=ROOT/"external" if c["id"].startswith("DST_COST_D.") else mature.ROOT
            for part in ("plans","plan_identities"):
                path=place/part/f"{c['lifecycle']['plan_seed']}.json"
                assets[path.as_posix()]=mature.sha(path)
        folder=mature.ROOT/"multi"/f"seed{seed}"
        assets[(folder/"models/last.pt").as_posix()]=frozen.MODEL_SHA[seed]
        assets[(folder/"compact/test.0.2h.json").as_posix()]=mature.sha(folder/"compact/test.0.2h.json")
    source=("edge_d/placement.py","edge_joint/optional_placement_cost.py","edge_joint/graph_placement.py",
            "scripts/dst_graph_d.py","scripts/dst_cost_d.py","scripts/dst_cost_mechanism.py","scripts/dst_cost_report.py")
    prefix=sum(x["prefix"] for x in anchors.values())
    seal=dict(source=frozen.head(),registered=mature.now().isoformat(),formal=FORMAL,mechanism=dict(direct=DIRECT,prefix=prefix),
        physical_limit=sum(FORMAL.values())+DIRECT+prefix,h_ref=ref,levels=LEVELS,match=MATCH,thresholds=GATES,
        cases=cases,reused=refs,checks=checks,anchors=anchors,inputs=assets,sources={s:mature.sha(s) for s in source})
    write(ROOT/"seal.json",seal)
    print(f"Historical A verified. h_ref={ref:.10g}, prefix={prefix}, direct={DIRECT}, formal={FORMAL}",flush=True)


class Job:
    def __init__(self,seed,arm):
        self.seed,self.arm=seed,arm
        self.folder=ROOT/f"{seed}.{arm}"
        self.folder.mkdir(exist_ok=True)
        self.log=self.folder/"attempts.jsonl"
        self.counts={"train_B":0,"eval_"+arm:0} if arm=="B" else {"eval_"+arm:0}
        require(not self.log.exists(),"Already attempted")

    def start(self,phase,gs,tail):
        key="train_B" if phase.startswith("train") else "eval_"+self.arm
        cap={"train_B":256,"eval_A":192,"eval_B":192,"eval_C":64}[key]
        require(not (ROOT/"STOP_REQUESTED").exists() and self.counts[key]<cap,"Stopped or category cap")
        self.counts[key]+=1
        append(self.log,[dict(category=key,phase=phase,gs=gs,event="start",tail=tail)])

    def end(self,phase,gs,elapsed):
        append(self.log,[dict(phase=phase,gs=gs,event="complete",seconds=elapsed)])


def worker(seed,task):
    seal=mature.read(ROOT/"seal.json")
    require(seed in SEEDS and task in ("B","reference") and seal["source"]==frozen.head(),"Execution identity")
    physics.ForkableMeasuredSimulator=graph.ExecutionFeedbackSimulator
    p=mature.read(PROTOCOL)
    s,replay,cfg,_=graph.s_model(seed,p)
    audit=seal["checks"][str(seed)]
    require(mature.digest(s.state_dict())==audit["s"],"Frozen S bytes")
    a,b,g=actor_pair(seed)
    cases=seal["cases"][str(seed)]
    dispatch=partial(cost_decode,ref=seal["h_ref"])
    kwargs=dict(algorithm_arm="C",world_factory=world,decode_action=dispatch)
    for arm in (("B",) if task=="B" else ("A","C")):
        job=Job(seed,arm)
        try:
            if arm=="B":
                opt=torch.optim.Adam(b.parameters(),lr=cfg.d_lr)
                gopt=torch.optim.Adam(g.value.parameters(),lr=.001)
                offset=torch.zeros(8)
                checkpoints={"0":graph.checkpoint(job,b,g,opt,gopt,offset,0)}
                def smoke(rows,log):
                    require(len(rows)==8 and log["cost_head"]["parameter_change"]>0
                            and all(r["cost_action"]["sigma"]==.5 for r in rows),"Physically trained cost head")
                k=0
                for i,c in enumerate(cases["train"]):
                    k=graph.rollout(job,c,p,b,g,s,replay,cfg,f"train{i}",k,(opt,gopt,offset),
                                    smoke_check=smoke,**kwargs)
                require(k==32,"Required B updates")
                checkpoints["16"]=mature.read(job.folder/"checkpoint16.json")
                checkpoints["32"]=graph.checkpoint(job,b,g,opt,gopt,offset,32)
            else:
                prior=seal["reused"][str(seed)]["A" if arm=="A" else "B"]["checkpoints"]
                checkpoints=prior if arm=="A" else {"32":prior["32"]}
            actor=b if arm=="B" else a
            for n,path in sorted(checkpoints.items(),key=lambda item:int(item[0])):
                saved=torch.load(path["path"],map_location="cpu",weights_only=False)
                actor.load_state_dict(saved["actor"])
                g.load_state_dict(saved["gate"])
                for i,case in enumerate(cases["eval"]):
                    graph.rollout(job,case,p,actor,g,s,replay,cfg,f"eval{n}.{i}",int(n),**kwargs)
            require(mature.digest(mature.replay_snapshot(replay))==audit["replay"],"S Replay changed")
            write(job.folder/"done.json",dict(seed=seed,arm=arm,counts=job.counts,
                new_updates=32 if arm=="B" else 0,checkpoints=checkpoints))
        except Exception:
            write(job.folder/"failure.json",dict(counts=job.counts,traceback=traceback.format_exc()))
            raise


def verify_seal(seal):
    require(seal["source"]==frozen.head() and not frozen.git("status","--porcelain","--untracked-files=no"),"Commit differs from seal")
    for x,h in (seal["sources"]|seal["inputs"]).items():
        require(mature.sha(x)==h,f"Sealed file changed: {x}")


def run():
    seal=mature.read(ROOT/"seal.json")
    verify_seal(seal)
    mechanism=mature.read(ROOT/"mechanism.json")
    require(mechanism["counts"]==seal["mechanism"] and not (ROOT/"started.json").exists(),"Prior run or missing mechanism")
    start=mature.now()
    rate=mechanism["step_median_seconds"]
    eta=[(start+timedelta(seconds=448*rate*x+25)).isoformat() for x in (1.,1.9)]
    write(ROOT/"started.json",dict(start=start.isoformat(),eta=eta))
    print(f"Four independent workers, 1408 formal GS, ETA {eta}",flush=True)
    children={}
    failed=[]
    env=os.environ|{k:"1" for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS")}
    try:
        for seed in SEEDS:
            for task in ("B","reference"):
                name=f"{seed}.{task}"
                log=(ROOT/f"{name}.log").open("xb")
                child=subprocess.Popen([sys.executable,"-u","-m","scripts.dst_cost_d","worker",str(seed),task],
                    stdout=log,stderr=subprocess.STDOUT,env=env,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
                children[name]=child,log
        while children:
            for name,(child,log) in list(children.items()):
                code=child.poll()
                if code is not None:
                    log.close()
                    del children[name]
                    if code:
                        failed.append(name)
                        (ROOT/"STOP_REQUESTED").touch()
                    print(f"{name} exited {code}",flush=True)
            if children:
                time.sleep(1)
    finally:
        if children:
            (ROOT/"STOP_REQUESTED").touch()
            for child,out in children.values():
                child.wait()
                out.close()
        actual=dict.fromkeys(FORMAL,0)
        done=0
        for path in ROOT.glob("20*/attempts.jsonl"):
            for row in frozen.legacy.rows_read(path):
                if row["event"]=="start":
                    actual[row["category"]]+=1
                else:
                    done+=1
        write(ROOT/"completion.json",dict(source=seal["source"],attempted=actual,completed=done,failed=failed,
            seconds=(mature.now()-start).total_seconds()))
    require(not failed and actual==FORMAL and done==sum(FORMAL.values()),"Unfinished formal run; no retry")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("register","mechanism","run","report","all","worker"))
    parser.add_argument("seed",type=int,nargs="?")
    parser.add_argument("task",nargs="?")
    args=parser.parse_args()
    torch.set_num_threads(1)
    ROOT.mkdir(parents=True,exist_ok=True)
    if args.phase=="worker":
        worker(args.seed,args.task)
        return
    with run_lock(ROOT):
        if args.phase in ("register","all"):
            register()
        if args.phase in ("mechanism","all"):
            from scripts.dst_cost_mechanism import mechanism
            mechanism()
        if args.phase in ("run","all"):
            run()
        if args.phase in ("report","all","run"):
            from scripts.dst_cost_report import report
            report()


if __name__=="__main__":
    main()
