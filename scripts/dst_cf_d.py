"""Sealed A/B comparison of the original and same-state KEEP actor baselines."""
import argparse
from copy import copy, deepcopy
from dataclasses import replace
from datetime import timedelta
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

import numpy as np
import torch

from edge_d.world import stable_seed
from edge_joint.adaptive_storage import append, run_lock
from edge_joint.counterfactual_baseline import compare
from scripts import dst_graph_d as graph
from scripts.exp027_cases import fork
from scripts.exp106_physics import physical_fingerprint


STUDY = Path("runs/results/DST_CF_D")
ROOT = STUDY / "verified"
DOC = Path("research/DST_CF_D")
SEEDS, ARMS = graph.SEEDS, "AB"
FORMAL = dict(main=1024, counterfactual=508, evaluation=768)
require, write, mature, fp, frozen, physics = graph.require, graph.write, graph.mature, graph.fp, graph.frozen, graph.physics
PROTOCOL = mature.ROOT / "protocol.json"
RESOURCE = Path("runs/results/EXP114/resource_tables.json")


def new_holdouts(seed):
    def key(index, stream):
        return stable_seed("DST_CF_D.holdout.v1",seed,index,stream)
    return [dict(id=f"DST_CF_D.{seed}.holdout.{i}",seed=seed,part="test",index=i,slots=32,
                 training_start=0,split="holdout",
                 lifecycle=dict(plan_seed=key(i,"plan"),mode=mode,offset=0),
                 **{k:key(i,k) for k in ("population","scene","decoder","traffic")})
            for i,mode in enumerate(("grow","fluctuate"))]


def world(case, candidate):
    if case["id"].startswith("DST_CF_D."):
        return mature._world(case,candidate,asset_root=STUDY/"external")
    return mature._world(case,candidate)


def matrix(encoded):
    return np.unpackbits(np.frombuffer(bytes.fromhex(encoded),dtype=np.uint8)).reshape(28,32).astype(bool)


def reference_file(seed):
    return graph.ROOT/f"{seed}.C/train0.json"


def register():
    require(not (ROOT/"seal.json").exists() and not frozen.git("status","--porcelain","--untracked-files=no"),"Seal current committed source once")
    protected=("edge_d","edge_s","configs","comparison","edge_joint/graph_placement.py","edge_joint/adaptive_physics.py")
    require(not frozen.git("diff","483c96ff","HEAD","--name-only","--",*protected),"Protected operation changed")
    p = mature.read(PROTOCOL)
    prior = [case for case in p["cases"]]
    tests = [c for s in SEEDS for c in new_holdouts(s)]
    for k in ("population","scene","decoder","traffic"):
        require(len({c[k] for c in tests})==4 and not {c[k] for c in tests}&{c[k] for c in prior},f"Nonindependent {k}")
    require(not {c["lifecycle"]["plan_seed"] for c in tests}&{c["lifecycle"]["plan_seed"] for c in prior},"Plan collision")
    assets = {str(x):mature.sha(x) for x in (PROTOCOL,RESOURCE)}
    require(assets[str(RESOURCE)]==p["resource_table_sha"],"Resource tables")
    slate, mechanism, audit = {},{},{}
    for s in SEEDS:
        train = graph.cases_for(s,p)["train"]
        slate[str(s)] = dict(train=train,eval=new_holdouts(s))
        source = reference_file(s)
        data = mature.read(source)
        require(data["case"]==train[0],"Previous training case")
        assets[str(source)] = mature.sha(source)
        candidates = data["rows"][1:32]
        # Exogenous-only preselection. Resolve overlaps in a fixed order.
        def shift(r):
            prev=np.asarray(data["rows"][r["period"]-2]["lifecycle"]["region_users"],float)
            cur=np.asarray(r["lifecycle"]["region_users"],float)
            return float(np.abs(prev/prev.sum()-cur/cur.sum()).sum()/2)
        selected={}
        median = float(np.median([r["offered_cpu_load"] for r in candidates]))
        for label,rank in (("high",lambda r:-r["offered_cpu_load"]),("low",lambda r:r["offered_cpu_load"]),
                           ("shift",lambda r:-shift(r)),
                           ("steady",lambda r:shift(r)+abs(r["offered_cpu_load"]-median))):
            r = min((r for r in candidates if r["period"] not in selected),key=rank)
            selected[r["period"]] = label
        mechanism[str(s)] = dict(anchors=selected,prefix_gs=max(selected)-1)
        scheduler,replay,cfg,identity = graph.s_model(s,p)
        env = world(train[0],p["candidate"])
        from scripts.dst_graph_d_checks import check
        suite = check(s,env,cfg,scheduler,replay)
        audit[str(s)] = dict(c_model_mechanism=suite["arms"]["C"],model=identity,
            scheduler=mature.digest(scheduler.state_dict()),replay=mature.digest(mature.replay_snapshot(replay)),
            zero_gs_actor_baseline=zero_update(s,env,scheduler,replay,cfg))
        model_root = mature.ROOT/"multi"/f"seed{s}"
        assets[str(model_root/"models/last.pt")] = frozen.MODEL_SHA[s]
        path = model_root/"compact/test.0.2h.json"
        assets[str(path)] = mature.sha(path)
        for c in train+slate[str(s)]["eval"]:
            world(c,p["candidate"])  # Materialize registered holdout assets without event advancement.
            root = STUDY/"external" if c["id"].startswith("DST_CF_D.") else mature.ROOT
            for folder in ("plans","plan_identities"):
                path=root/folder/f"{c['lifecycle']['plan_seed']}.json"
                assets[str(path)] = mature.sha(path)
    prefix=sum(x["prefix_gs"] for x in mechanism.values())
    original=mature.read(STUDY/"seal.json")
    failed_path=STUDY/"mechanism/attempts.jsonl"
    failed_attempts=frozen.legacy.rows_read(failed_path)
    charges=[r for r in failed_attempts if r["event"]=="start"]
    failed=[r for r in charges if r["kind"]=="direct"]
    require(len(failed_attempts)==10 and len(charges)==5 and len(failed)==4
            and {(r["seed"],r["anchor"]) for r in failed}=={(20261113,2)}
            and original["cases"]==slate,"Unexpected prior failed diagnostic scope")
    carried=dict(seed=20261113,gs=2,kind="high",direct_gs=4,prefix_gs=1,prior_source=original["source_sha"],
                 ledger=failed_path.as_posix(),sha256=mature.sha(failed_path),
                 failure="Initial auxiliary predecision value read stale zero layout; nonfinite JSON refused. The four direct GS are charged and their numerical output was not recoverable.")
    sources = (Path(__file__).resolve().relative_to(Path.cwd()).as_posix(),"scripts/dst_graph_d.py",
               "scripts/dst_cf_mechanism.py","scripts/dst_cf_report.py","scripts/exp027_cases.py",
               "edge_joint/adaptive_training.py","edge_joint/counterfactual_baseline.py","edge_joint/matched_service.py")
    seal=dict(source_sha=frozen.head(),registered=mature.now().isoformat(),cases=slate,mechanism=mechanism,
              formal=FORMAL, direct_gs=28, prefix_gs=prefix, smoke_in_main=32,
              total_limit=sum(FORMAL.values())+32+prefix+1,carried_mechanism_failure=carried,
              inputs=assets,sources={x:mature.sha(x) for x in sources},checks=audit,thresholds=graph.GATE)
    write(ROOT/"seal.json",seal)
    print(f"Sealed {prefix} remaining prefix GS, 28 remaining paired GS, formal {FORMAL}",flush=True)


def zero_update(seed,env,s,replay,cfg):
    """Exercise the real return and diagnostic interfaces before any physical GS."""
    def configure():
        actor,gate=graph.instantiate(seed,"C")
        opt=torch.optim.Adam(actor.parameters(),lr=cfg.d_lr)
        value_opt=torch.optim.Adam(gate.value.parameters(),lr=.001)
        mu=graph.mean(actor,env,None,None)
        noise=np.random.default_rng(seed).normal(size=(8,212))
        credit=[(None,graph.draw(mu,n,cfg.sigma)[1],gate(torch.zeros(12))[1]) for n in noise]
        return actor,gate,opt,value_opt,credit
    from types import SimpleNamespace
    before=mature.digest(s.state_dict())
    rows=[dict(gs=i,action="BOOTSTRAP" if i==1 else "REDEPLOY",offered_cpu_load=.5) for i in range(1,9)]
    targets=-torch.arange(1.,9.)
    arguments=dict(period_updates=SimpleNamespace(online_start=graph.at.parameters(s.online),
        target_start=graph.at.parameters(s.target),cursor=0,metrics=[],budget=0),return_targets=targets)
    def update(reference):
        actor,gate,opt,value_opt,credit=configure()
        v=torch.stack([x[2].detach() for x in credit])
        offset=torch.zeros(8)
        b=v+torch.arange(8.)*.3 if reference else None
        diag=compare(actor,credit,targets,b,offset,cfg.gamma,rows) if reference else None
        info=graph.at.update(cfg,actor,s,opt,replay,gate,value_opt,rows,credit,[],1,0,
            actor_baseline=b,d_credit_offset=offset,**arguments)
        return actor,gate,offset,info,diag
    a,g,oa,x,_=update(False)
    b,h,ob,y,diag=update(True)
    require(mature.digest(a.state_dict())!=mature.digest(b.state_dict())
            and mature.digest(g.state_dict())==mature.digest(h.state_dict()) and torch.equal(oa,ob)
            and x["d_updates"]==y["d_updates"]==1 and mature.digest(s.state_dict())==before
            and np.isclose(diag["gradient_keep"],y["d_gradient"],rtol=1e-5),"Actor-only update isolation")
    # The score of every latent uses the same stopped carrier, with all 212 entries.
    mu=torch.zeros(212, requires_grad=True)
    sample,logp=graph.draw(mu,np.random.default_rng(seed).normal(size=212),cfg.sigma)
    score=torch.autograd.grad(logp,mu)[0]
    require(torch.allclose(score,sample/cfg.sigma**2) and int(score.count_nonzero())==212,"212-D score")
    return dict(actor_changed=True, critic_bitwise=True, offset_bitwise=True, frozen_s=True, score_coordinates=212)


class Job:
    def __init__(self,seed,arm):
        self.seed,self.arm=seed,arm
        self.folder=ROOT/f"{seed}.{arm}"
        self.folder.mkdir(exist_ok=True)
        self.progress=self.folder/"attempts.jsonl"
        require(not self.progress.exists(),"Already attempted")
        self.counts=dict(main=0,counterfactual=0,evaluation=0)

    def start(self,phase,period,tail):
        category="counterfactual" if phase.startswith("cf.") else "main" if phase.startswith("train") else "evaluation"
        cap={"main":256,"evaluation":192,"counterfactual":254 if self.arm=="B" else 0}[category]
        require(not (ROOT/"STOP_REQUESTED").exists() and self.counts[category]<cap,"Stopped or category cap")
        self.counts[category]+=1
        append(self.progress,[dict(category=category,phase=phase,gs=period,event="start",tail=tail)])

    def end(self,phase,period,elapsed):
        append(self.progress,[dict(phase=phase,gs=period,event="complete",seconds=elapsed)])


class CopyState:
    """Use original callback rebind, with independently owned cold-history copies."""
    def __init__(self):
        self.plans={}

    def opening(self,env,sim,ctx,cohort):
        tick=time.perf_counter()
        plan=env.w.user_plan
        if plan.identity not in self.plans:
            self.plans[plan.identity]=deepcopy(plan)
        memo={id(plan):self.plans[plan.identity]}
        for r in sim.requests:
            if r.finish is not None and r.pending is None:
                # Ended requests are scalar records with immutable Arrival.
                old=copy(r)
                old.trace=list(r.trace)
                memo[id(r)]=old
        e,q=fork(env,sim,memo=memo)
        require(q.now==sim.now and q.env is e and len(q.requests)==len(sim.requests),"Fork clock/ledger")
        return e,q,deepcopy(ctx),[q.requests[r.id] for r in cohort],time.perf_counter()-tick


def window(env,sim,ctx,case,period,models,target,action,end,mu):
    d=env.w.node_demand()
    info=dict(candidate=target,x=None,audit=None,demand=d,decode_seconds=0.)
    cfg,s,g=models
    return physics.step(env,sim,ctx,period,case,(cfg,graph.RecordedActorObservation(mu),s,g),info,
                        action,finalize=period==end)


class Reference:
    def __init__(self,job,cfg,scheduler,gate,end):
        self.job,self.cfg,self.gate,self.end=job,replace(cfg,freeze_ds=True),gate,end
        self.s=deepcopy(scheduler)
        self.before=mature.digest(self.s.state_dict())
        self.copy=CopyState()
        self.dummy=torch.zeros(212)

    @torch.no_grad()
    def step(self,env,sim,ctx,case,phase,period,previous,cohort,demand):
        e,q,c,last,copy_seconds=self.copy.opening(env,sim,ctx,cohort)
        self.job.start("cf."+phase,period,8 if period==self.end else 0)
        t=time.perf_counter()
        q,row,_=window(e,q,c,case,period,(self.cfg,self.s,self.gate),q.deployment,0,self.end,self.dummy)
        prior=dict(previous)
        physics.settle(e,prior,last)
        reward,_,_=graph.release_credit(row,prior,period==self.end,self.cfg.gamma)
        if period==self.end:
            v=0.
        else:
            v=float(self.gate(graph.at.macro_state(e,q,e.w.node_demand(),demand,period,self.end))[1])
        self.job.end("cf."+phase,period,time.perf_counter()-t)
        require(row["switch_cost"]==0 and row["active_matrix"]==row["old_matrix"] and q.now==period*24+
                (8 if period==self.end else 0),"Counterfactual KEEP changed deployment/clock")
        return dict(baseline=reward+self.cfg.gamma*v,keep_release=reward,next_value=v,
            request_sha256=fp(row["arriving_users"]),copy_seconds=copy_seconds,step_seconds=time.perf_counter()-t,
            prior_delay_cost=prior["delay_cost"],holding=row["holding_cost"],switch=row["switch_cost"],
            new_delay_cost=row.get("delay_cost"),cpu_pending=sum(z["work_pending"] for z in row["cpu"]),
            wired_pending=sum(z["work_pending"] for z in row["wired"]),capacity_error=row["capacity_error"],
            work_error=row["conservation_error"])

    audit=staticmethod(compare)

    def verify(self):
        require(mature.digest(self.s.state_dict())==self.before,"Shadow optimizer/weights changed")


def worker(seed,arm):
    seal=mature.read(ROOT/"seal.json")
    require(seal["source_sha"]==frozen.head() and arm in ARMS and seed in SEEDS,"Registered process identity")
    job=Job(seed,arm)
    physics.ForkableMeasuredSimulator = graph.ExecutionFeedbackSimulator
    p=mature.read(PROTOCOL)
    scheduler,replay,cfg,_=graph.s_model(seed,p)
    identity=seal["checks"][str(seed)]
    require(mature.digest(scheduler.state_dict())==identity["scheduler"],"Frozen scheduler identity")
    actor,gate=graph.instantiate(seed,"C")
    opt=torch.optim.Adam(actor.parameters(),lr=cfg.d_lr)
    value_opt=torch.optim.Adam(gate.value.parameters(),lr=.001)
    offset=torch.zeros(8)
    checkpoints={"0":graph.checkpoint(job,actor,gate,opt,value_opt,offset,0)}
    updates=0
    cases=seal["cases"][str(seed)]
    def smoke(rows,info):
        require(info["d_updates"]==1 and all(r["epsilon"]==0 for r in rows),"Embedded 8-GS smoke")
        if arm=="B":
            require(len(info["paired_baseline_audit"]["keep_value"])==8 and
                    np.isclose(info["paired_baseline_audit"]["gradient_keep"],info["d_gradient"],rtol=1e-5),
                    "Counterfactual gradient not used in production update")
    try:
        for i,case in enumerate(cases["train"]):
            ref=Reference(job,cfg,scheduler,gate,case["slots"]) if arm=="B" else None
            updates=graph.rollout(job,case,p,actor,gate,scheduler,replay,cfg,f"train{i}",updates,(opt,value_opt,offset),
                                 algorithm_arm="C",world_factory=world,reference=ref,smoke_check=smoke)
            if ref is not None:
                ref.verify()
        require(updates==32 and mature.digest(mature.replay_snapshot(replay))==identity["replay"],"Updates/replay")
        checkpoints["32"]=graph.checkpoint(job,actor,gate,opt,value_opt,offset,32)
        checkpoints["16"]=mature.read(job.folder/"checkpoint16.json")
        for update in (0,16,32):
            saved=torch.load(job.folder/f"D{update}.pt",map_location="cpu",weights_only=False)
            actor.load_state_dict(saved["actor"])
            gate.load_state_dict(saved["gate"])
            for i,case in enumerate(cases["eval"]):
                graph.rollout(job,case,p,actor,gate,scheduler,replay,cfg,f"eval{update}.{i}",update,
                              algorithm_arm="C",world_factory=world)
        require(mature.digest(mature.replay_snapshot(replay))==identity["replay"],"Evaluation replay changed")
        write(job.folder/"done.json",dict(seed=seed,arm=arm,counts=job.counts,updates=updates,checkpoints=checkpoints))
    except Exception:
        write(job.folder/"failure.json",dict(counts=job.counts,traceback=traceback.format_exc()))
        raise


def run():
    seal=mature.read(ROOT/"seal.json")
    require(seal["source_sha"]==frozen.head() and not frozen.git("status","--porcelain","--untracked-files=no")
            and seal["formal"]==FORMAL and not (ROOT/"started.json").exists(),"Execution source/budget lock")
    mechanism=mature.read(ROOT/"mechanism.json")
    require(mechanism["passed"] and mechanism["direct"]==32 and mechanism["prefix"]==seal["prefix_gs"]+1,
            "Required physical verification absent")
    for p,h in (seal["inputs"]|seal["sources"]).items():
        require(mature.sha(p)==h,f"Input/source identity changed: {p}")
    start=mature.now()
    measured=mechanism["measured"]
    prediction=448*measured["step_median"]+254*(measured["step_median"]+measured["copy_median"])
    eta=[(start+timedelta(seconds=prediction*f+35)).isoformat() for f in (.9,1.6)]
    write(ROOT/"started.json",dict(start=start.isoformat(),eta=eta,source=seal["source_sha"]))
    print(f"Four independent workers, {sum(FORMAL.values())} formal GS, ETA {eta}",flush=True)
    env=os.environ|{k:"1" for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS")}
    active={}
    failed=[]
    try:
        for seed in SEEDS:
            for arm in ARMS:
                key=f"{seed}.{arm}"
                out=(ROOT/f"{key}.log").open("xb")
                child=subprocess.Popen([sys.executable,"-u","-m","scripts.dst_cf_d","worker",str(seed),arm],
                    stdout=out,stderr=subprocess.STDOUT,env=env,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
                active[key]=child,out
        while active:
            for key,(child,out) in list(active.items()):
                code=child.poll()
                if code is None:
                    continue
                out.close()
                del active[key]
                if code:
                    failed.append(key)
                    (ROOT/"STOP_REQUESTED").touch()
                print(f"{key} exited {code}",flush=True)
            if active:
                time.sleep(1)
    finally:
        if active:
            (ROOT/"STOP_REQUESTED").touch()
            for child,out in active.values():
                child.wait()
                out.close()
        counts=dict.fromkeys(FORMAL,0)
        completed=0
        for path in ROOT.glob("20*/attempts.jsonl"):
            for r in frozen.legacy.rows_read(path):
                if r["event"]=="start":
                    counts[r["category"]]+=1
                else:
                    completed+=1
        finish=mature.now()
        write(ROOT/"completion.json",dict(source=seal["source_sha"],attempted=counts,completed=completed,
            failed=failed,seconds=(finish-start).total_seconds(),finished=finish.isoformat()))
    require(not failed and counts==FORMAL and completed==sum(FORMAL.values()),"Experiment failed; raw attempts retained")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("register","mechanism","run","report","all","worker"))
    parser.add_argument("seed",type=int,nargs="?")
    parser.add_argument("arm",nargs="?")
    args=parser.parse_args()
    torch.set_num_threads(1)
    ROOT.mkdir(parents=True,exist_ok=True)
    if args.phase=="worker":
        worker(args.seed,args.arm)
        return
    with run_lock(ROOT):
        if args.phase in ("register","all"):
            register()
        if args.phase in ("mechanism","all"):
            from scripts.dst_cf_mechanism import mechanism
            mechanism()
        if args.phase in ("run","all"):
            run()
        if args.phase in ("run","all","report"):
            from scripts.dst_cf_report import report
            report()


if __name__=="__main__":
    main()
