"""Run the registered, fixed-S Agent-D graph A/B/C experiment."""
import argparse
from dataclasses import replace
from datetime import timedelta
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
from edge_joint import adaptive_training as at
from edge_joint.adaptive_storage import append, publish, run_lock
from edge_joint.graph_placement import GraphPlacement, observe, preference
from edge_joint.joint_timing import ExecutionFeedbackSimulator, bootstrap_returns, release_credit
from edge_joint.lifecycle_learning import PlannedPlacementPolicy
from scripts import dst_fixed4 as frozen


STUDY = Path("runs/results/DST_GRAPH_D")
ROOT = STUDY / "formal"
DOC = Path("research/DST_GRAPH_D")
SEEDS = tuple(frozen.MODEL_SHA)
ARMS = "ABC"
LIMIT = 2688
PER_JOB = 448
WORKERS = 6
mature, physics, require, write, fp = frozen.mature, frozen.physics, frozen.require, frozen.write, frozen.fp
GATE = dict(e2e_tolerance_ms=5., p99_tolerance_ms=10., holding_reduction_pct=1., severe_reward=-20)


def seed_for(seed, *labels):
    return stable_seed("DST_GRAPH_D.v1", seed, *labels)


def instantiate(seed, arm):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(mature.key(seed,"D") if arm=="A" else seed_for(seed,"graph"))
        actor = PlannedPlacementPolicy() if arm == "A" else GraphPlacement(rank=2 if arm=="C" else 0)
        torch.manual_seed(stable_seed("EXP019",seed,"macro-initial"))
        gate = at.Gate()
    gate.hidden.requires_grad_(False)
    gate.policy.requires_grad_(False)
    return actor, gate


def s_model(seed, protocol):
    compact = mature.read(mature.ROOT/"multi"/f"seed{seed}"/"compact/test.0.2h.json")
    _, model, digest = frozen.loaded(seed,protocol,compact)
    model.s.online.requires_grad_(False)
    model.s.target.requires_grad_(False)
    return model.s, model.sreplay, model.cfg, digest


def mean(actor, env, sim, previous):
    return actor(observe(env,sim,previous)) if isinstance(actor,GraphPlacement) else actor(env)


def decode(cfg, env, arm, z, key, *, enable_residual=True):
    extra = {}
    if arm=="C" and enable_residual:
        extra["preference"] = preference(z)
    result = at.decode_placement(cfg,env,z[:92],key,**extra)
    frozen.legal(result.matrix,env)
    return result


def draw(mu, noise, sigma):
    z = mu.detach() + sigma * torch.as_tensor(noise,dtype=mu.dtype)
    return z, torch.distributions.Normal(mu,sigma).log_prob(z).sum()


def cases_for(seed, protocol):
    specs = [("T",0,168),("T",1,88),("test",1,32),("test",3,32)]
    cases = [next(c for c in protocol["cases"] if (c["seed"],c["part"],c["index"])==(seed,a,b)) | {"slots":n}
             for a,b,n in specs]
    require(len({c["traffic"] for c in cases})==4 and sum(c["slots"] for c in cases[:2])==256,"Case identity")
    return {"train":cases[:2],"eval":cases[2:]}


def preflight():
    require(not (ROOT/"seal.json").exists(),"Experiment already sealed")
    require(not frozen.git("status","--porcelain","--untracked-files=no"),"Commit executable source first")
    protected = ("edge_d/_engine","edge_s","configs","comparison","edge_d/user_lifecycle.py",
                 "edge_joint/adaptive_training.py","edge_joint/adaptive_physics.py","edge_joint/joint_timing.py")
    require(not frozen.git("diff","d393652b","HEAD","--name-only","--",*protected),"Protected source changed")
    protocol_path = mature.ROOT/"protocol.json"
    p = mature.read(protocol_path)
    resources = Path("runs/results/EXP114/resource_tables.json")
    require(mature.sha(resources)==p["resource_table_sha"],"Resource identity")
    inputs = {x.as_posix():mature.sha(x) for x in (protocol_path,resources)}
    slate, checks = {}, {}
    from scripts.dst_graph_d_checks import check
    for seed in SEEDS:
        slate[str(seed)] = cases_for(seed,p)
        checkpoint = mature.ROOT/"multi"/f"seed{seed}/models/last.pt"
        inputs[checkpoint.as_posix()] = frozen.MODEL_SHA[seed]
        compact = checkpoint.parent.parent/"compact/test.0.2h.json"
        inputs[compact.as_posix()] = mature.sha(compact)
        for case in slate[str(seed)]["train"]+slate[str(seed)]["eval"]:
            ps = case["lifecycle"]["plan_seed"]
            plan = mature.ROOT/"plans"/f"{ps}.json"
            receipt = mature.ROOT/"plan_identities"/f"{ps}.json"
            require(plan.is_file() and receipt.is_file() and mature.sha(plan)==mature.read(receipt)["sha256"],"User plan")
            for x in (plan,receipt):
                inputs[x.as_posix()] = mature.sha(x)
        s, replay, cfg, checkpoint_state = s_model(seed,p)
        env = mature._world(slate[str(seed)]["train"][0],p["candidate"])
        checks[str(seed)] = check(seed,env,cfg,s,replay) | dict(mature_s_digest=mature.digest(s.state_dict()),
            source_checkpoint_state=checkpoint_state,frozen_replay_digest=mature.digest(mature.replay_snapshot(replay)))
    stable = mature.read(Path("runs/results/DST_DYNAMIC/evidence/verification.json"))
    rate = sum(a["seconds"] for a in stable["audits"].values())/stable["completion"]["completed"]
    failed_smoke = mature.read(STUDY/"completion.json")
    require(failed_smoke["attempted"]==failed_smoke["completed"]==48 and len(failed_smoke["failed"])==6,
            "Recovery only covers six preserved 8-GS smoke attempts")
    seal = dict(source_sha=frozen.head(),created=mature.now().isoformat(),seeds=SEEDS,arms=ARMS,cases=slate,
        total_gs=LIMIT,per_job=PER_JOB,smoke_gs=8,smoke_is_training_prefix=True,workers=WORKERS,
        failed_smoke=failed_smoke,cumulative_experiment_limit=LIMIT+48,
        thresholds=GATE,inputs=inputs,checks=checks,
        source_sha256={p:mature.sha(p) for p in ("scripts/dst_graph_d.py","scripts/dst_graph_d_checks.py",
            "scripts/dst_graph_d_report.py","edge_joint/graph_placement.py","edge_d/placement.py")},
        eta_seconds=[round(rate*PER_JOB*1.15+30),round(rate*PER_JOB*2.2+90)],historical_seconds_per_gs=rate)
    write(ROOT/"seal.json",seal)
    print(f"Sealed {LIMIT} GS, {WORKERS} workers, ETA {seal['eta_seconds']} seconds",flush=True)


class Job:
    def __init__(self,seed,arm):
        self.seed, self.arm, self.used = seed,arm,0
        self.folder = ROOT/f"{seed}.{arm}"
        self.folder.mkdir(exist_ok=True)
        self.progress = self.folder/"attempts.jsonl"
        require(not self.progress.exists(),"Already attempted")

    def start(self, phase, period, tail):
        require(not (ROOT/"STOP_REQUESTED").exists() and self.used < PER_JOB,"Stopped or job cap")
        self.used += 1
        append(self.progress,[dict(phase=phase,gs=period,attempt=self.used,event="start",tail=tail)])

    def end(self,phase,period,seconds):
        append(self.progress,[dict(phase=phase,gs=period,attempt=self.used,event="complete",seconds=seconds)])


def checkpoint(job, actor, gate, opt, value_opt, offset, updates):
    path = job.folder/f"D{updates}.pt"
    publish(path,dict(actor=actor.state_dict(),gate=gate.state_dict(),optimizer=opt.state_dict(),
        value_optimizer=value_opt.state_dict(),offset=offset,updates=updates,seed=job.seed,arm=job.arm))
    return dict(path=path.as_posix(),sha256=mature.sha(path),actor=mature.digest(actor.state_dict()))


class RecordedActorObservation:
    """Supply the already evaluated mean for the legacy recorded-step opening log."""
    features = staticmethod(PlannedPlacementPolicy.features)

    def __init__(self, mean):
        self.mean = mean.detach()

    def mean_from_features(self, *unused):
        return self.mean


def rollout(job, case, protocol, actor, gate, scheduler, replay, cfg, phase, updates, optimizers=None,
            *, algorithm_arm=None, world_factory=mature._world, reference=None, smoke_check=None,
            decode_action=decode, objective=None, checkpoint_step=None, smoke_at=1):
    train = optimizers is not None
    policy_arm = job.arm if algorithm_arm is None else algorithm_arm
    cost_head = getattr(actor,"cost_head",None)
    component_values = getattr(objective,"components",None)
    if train:
        opt,value_opt,offset = optimizers
    env = world_factory(case,protocol["candidate"])
    ctx, sim, rows, logs = physics.context(),None,[],[]
    end = case["slots"]
    old_dispatch = np.zeros((env.K,env.N),dtype=np.int64)
    credit, releases, baselines, previous, cohort = [],[],[],None,None
    s_actions = scheduler.actions
    s_before = mature.digest(scheduler.state_dict())
    d_before = mature.digest(actor.state_dict())
    clock = time.perf_counter()
    for period in range(1,end+1):
        step_time = time.perf_counter()
        env.w.t = (period-1)*24
        if sim is not None:
            env.old = sim.deployment.copy()
            sim.refresh_pressure()
        demand = env.w.node_demand()
        shadow = (reference.step(env,sim,ctx,case,phase,period,previous,cohort,demand)
                  if reference is not None and train and sim is not None else None)
        inference = time.perf_counter()
        with torch.set_grad_enabled(train):
            mu = mean(actor,env,sim,previous)
            if train:
                # A/B/C use identical first-92 noise; C uses a separate factor stream.
                common = np.random.default_rng(seed_for(job.seed,phase,period,"actor")).normal(size=92)
                factors = np.random.default_rng(seed_for(job.seed,phase,period,"factor")).normal(size=120)
                noise=np.r_[common,factors] if policy_arm=="C" else common
                if cost_head is not None:
                    noise=np.r_[noise,np.random.default_rng(seed_for(job.seed,phase,period,"optional-cost")).normal()]
                z,lp = draw(mu,noise,cfg.sigma)
                state=at.macro_state(env,sim,demand,ctx["previous"],period-1,end)
                value=gate(state)[1] if component_values is None else component_values(state)
            else:
                z,lp = mu.detach(),None
        inference = time.perf_counter()-inference
        require(bool(torch.isfinite(z).all()) and (lp is None or bool(torch.isfinite(lp))),"Nonfinite latent")
        decoder = case["decoder"]
        t = time.perf_counter()
        latent = z.numpy()
        placement = decode_action(cfg,env,policy_arm,latent,decoder)
        decode_seconds = time.perf_counter()-t
        prepared = dict(candidate=placement.matrix,x=None,audit=None,demand=demand,decode_seconds=decode_seconds)
        job.start(phase,period,8 if period==end else 0)
        physical = time.perf_counter()
        physical_models = (replace(cfg,freeze_ds=True),RecordedActorObservation(mu),scheduler,gate)
        sim,row,current = physics.step(env,sim,ctx,period,case,physical_models,prepared,1,finalize=period==end)
        require(row["candidate_matrix"]==row["active_matrix"] and sim.now==period*24+(8 if period==end else 0),
                "Uninstalled candidate or noncontinuous clock")
        counts = sim.dispatch_counts-old_dispatch
        old_dispatch = sim.dispatch_counts.copy()
        require(int(counts.sum())==row["s_decisions"]+row.get("drain_decisions",0)
                and not counts[~sim.deployment].any(),"Frozen legal S dispatch")
        row.update(dispatch_counts_by_stage_node=counts.tolist(), d_latent=latent.tolist(),
            d_mean=mu.detach().tolist(),d_logp=float(lp.detach()) if lp is not None else None,
            d_update_at_action=updates, inference_seconds=inference,decode_seconds=decode_seconds,
            physical_seconds=time.perf_counter()-physical,coverage_fallback=placement.coverage_fallback,
            inventory_reroutes=placement.inventory_reroutes,
            request_sha256=fp(row["arriving_users"]), decoder_seed=decoder)
        require(row["epsilon"]==0,"Frozen S exploration was not zero")
        if cost_head is not None:
            row["cost_action"]=dict(mean=float(mu[-1].detach()),latent=float(latent[-1]),
                                    coefficient=max(0.,float(latent[-1])),sigma=cfg.sigma,
                                    original_global_redundancy=float(latent[4]))
        if previous is not None:
            physics.settle(env,previous,cohort)
            append(job.folder/f"{phase}.scored.jsonl",[previous])
        if period==end:
            append(job.folder/f"{phase}.scored.jsonl",[row])
        rho, _, _ = release_credit(row,previous,period==end,cfg.gamma)
        row["d_causal_credit"] = rho
        if shadow is not None:
            require(shadow["request_sha256"]==row["request_sha256"],"Counterfactual exogenous identity")
            row["counterfactual"] = shadow | dict(factual_release=rho,local_release_difference=rho-shadow["keep_release"])
        rows.append(row)
        previous,cohort = row,current
        job.end(phase,period,time.perf_counter()-step_time)
        if train:
            credit.append((None,lp,value))
            releases.append(rho if objective is None else objective.observe(row, rows[-2] if len(rows)>1 else None,
                                                                            period==end, sim.now))
            if reference is not None:
                baselines.append(float(value.detach()) if shadow is None else shadow["baseline"])
            if period % 8 == 0:
                update_clock = time.perf_counter()
                with torch.no_grad():
                    state=None if period==end else at.macro_state(env,sim,env.w.node_demand(),demand,period,end)
                    if component_values is None:
                        bootstrap=0. if state is None else float(gate(state)[1])
                    else:
                        bootstrap=value.new_zeros(2) if state is None else component_values(state)
                value_loss,component_audit=None,None
                if component_values is None:
                    targets=bootstrap_returns(releases,cfg.gamma,bootstrap)
                else:
                    credit,targets,value_loss,component_audit=objective.prepare_update(actor,credit,bootstrap)
                    bootstrap=bootstrap.tolist()
                alternate = targets.new_tensor(baselines) if reference is not None else None
                audit = (reference.audit(actor,credit,targets,alternate,offset,cfg.gamma,rows[-8:])
                         if reference is not None else None)
                cost_before=at.parameters(cost_head).clone() if cost_head is not None else None
                gradients = at.update(cfg,actor,scheduler,opt,replay,gate,value_opt,rows[-8:],credit,[],updates+1,updates,
                    period_updates=SimpleNamespace(online_start=at.parameters(scheduler.online),
                        target_start=at.parameters(scheduler.target),cursor=0,metrics=[],budget=0),
                    d_credit_offset=offset,return_targets=targets,actor_baseline=alternate,value_loss=value_loss)
                require(gradients["d_samples"]==8 and gradients["d_change"]>0 and all(
                    bool(torch.isfinite(q).all()) for q in actor.parameters()),"Missing or invalid actor update")
                updates += 1
                after_clip = torch.cat([p.grad.flatten() for p in actor.parameters() if p.grad is not None]).norm()
                factors = {key:float(torch.cat([x.grad.flatten() for x in getattr(actor,key).parameters()]).norm())
                           for key in ("factor_a","factor_b")} if policy_arm=="C" else None
                gradients.update(update=updates,phase=phase,period=period,bootstrap=bootstrap,
                    physical_microseconds=sim.now,d_gradient_after_clip=float(after_clip),factor_gradient=factors)
                if audit is not None:
                    gradients["paired_baseline_audit"] = audit
                if cost_before is not None:
                    gradients["cost_head"]=dict(
                        gradient_after_clip=float(torch.cat([p.grad.flatten() for p in cost_head.parameters()]).norm()),
                        parameter_change=float((at.parameters(cost_head)-cost_before).norm()))
                if objective is not None:
                    gradients["constraint"]=objective.advance()
                if component_audit is not None:
                    gradients["components"]=component_audit
                gradients["update_wall_seconds"] = time.perf_counter()-update_clock
                logs.append(gradients)
                append(job.folder/"updates.jsonl",[gradients])
                credit.clear()
                releases.clear()
                baselines.clear()
                if updates==smoke_at:
                    require(mature.digest(scheduler.state_dict())==s_before,"Smoke updated frozen S")
                    if smoke_check is None:
                        earlier = frozen.legacy.rows_read(STUDY/f"{job.seed}.{job.arm}"/"train0.scored.jsonl")
                        fields = ("request_sha256","active_matrix","reward_raw","e2e_completed","d_latent")
                        require(len(earlier)==7 and all(all(a[k]==b[k] for k in fields)
                                for a,b in zip(earlier,rows[:7],strict=True)),"Run-in differs from original failed smoke")
                    else:
                        smoke_check(rows,gradients)
                    write(job.folder/"smoke.json",dict(phase=phase,gs=8,included_in_training=True,
                        actor_change=gradients["d_change"],seconds_per_gs=(time.perf_counter()-clock)/8,
                        **({"predecessor_physical_scores_equal":7} if smoke_check is None else {})))
                    print(f"Smoke {job.seed}.{job.arm}: {(time.perf_counter()-clock)/8:.3f} sec/GS",flush=True)
                if checkpoint_step is not None:
                    checkpoint_step(updates)
                elif updates==16:
                    write(job.folder/"checkpoint16.json",checkpoint(job,actor,gate,opt,value_opt,offset,16))
    ledger = frozen.legacy.timing.ds.attach_real_completions(rows,sim)
    for x,r in zip(ledger,sim.requests,strict=True):
        x["user"] = r.arrival.user
    actual = sum(cfg.gamma**i*r["d_causal_credit"] for i,r in enumerate(rows))
    objective = sum(cfg.gamma**i*r["reward_raw"] for i,r in enumerate(rows))
    require(np.isclose(actual,objective,rtol=1e-9,atol=1e-8),"Causal reward reconciliation")
    scheduler.actions = s_actions
    s_after = mature.digest(scheduler.state_dict())
    d_after = mature.digest(actor.state_dict())
    require(s_before==s_after and (train or d_before==d_after),"Frozen network or optimizer changed")
    result = dict(case=case,phase=phase,rows=rows,ledger=ledger,updates=logs,training=train,
        metrics=frozen.legacy.timing.statistics(rows,ledger,sim.active_requests),d_updates=updates,
        s_before=s_before,s_after=s_after,d_before=d_before,d_after=d_after,seconds=time.perf_counter()-clock,
        causal_reward_error=actual-objective,all_requests_hash=fp(frozen.request_ids(ledger)))
    write(job.folder/f"{phase}.json",result)
    return updates


def worker(seed,arm):
    seal = mature.read(ROOT/"seal.json")
    require(seed in SEEDS and arm in ARMS and seal["source_sha"]==frozen.head(),"Worker identity")
    job = Job(seed,arm)
    physics.ForkableMeasuredSimulator = ExecutionFeedbackSimulator
    p = mature.read(mature.ROOT/"protocol.json")
    scheduler,replay,cfg,_ = s_model(seed,p)
    require(mature.digest(scheduler.state_dict())==seal["checks"][str(seed)]["mature_s_digest"],"S changed")
    actor,gate = instantiate(seed,arm)
    opt = torch.optim.Adam(actor.parameters(),lr=cfg.d_lr)
    value_opt = torch.optim.Adam(gate.value.parameters(),lr=.001)
    offset = torch.zeros(8)
    arms = seal["cases"][str(seed)]
    checkpoints = {"0":checkpoint(job,actor,gate,opt,value_opt,offset,0)}
    updates=0
    try:
        # Save checkpoint 16 inside the first episode without interrupting its queues.
        for idx, case in enumerate(arms["train"]):
            updates = rollout(job,case,p,actor,gate,scheduler,replay,cfg,f"train{idx}",updates,(opt,value_opt,offset))
        require(updates==32,"Training update count")
        checkpoints["32"] = checkpoint(job,actor,gate,opt,value_opt,offset,32)
        for n in (0,16,32):
            saved = torch.load(job.folder/f"D{n}.pt",map_location="cpu",weights_only=False)
            actor.load_state_dict(saved["actor"])
            gate.load_state_dict(saved["gate"])
            for i,case in enumerate(arms["eval"]):
                rollout(job,case,p,actor,gate,scheduler,replay,cfg,f"eval{n}.{i}",n)
        checkpoints["16"] = mature.read(job.folder/"checkpoint16.json")
        require(mature.digest(mature.replay_snapshot(replay))==seal["checks"][str(seed)]["frozen_replay_digest"],
                "Frozen S replay changed")
        require(job.used==PER_JOB,"Physical quota count")
        write(job.folder/"done.json",dict(seed=seed,arm=arm,gs=job.used,updates=updates,checkpoints=checkpoints))
    except Exception:
        write(job.folder/"failure.json",dict(traceback=traceback.format_exc(),attempted=job.used))
        raise


def supervise():
    seal=mature.read(ROOT/"seal.json")
    require(seal["source_sha"]==frozen.head() and not frozen.git("status","--porcelain","--untracked-files=no")
            and seal["total_gs"]==LIMIT and seal["per_job"]==PER_JOB,"Run identity or budget")
    require(not (ROOT/"started.json").exists(),"Already started, no replacement run")
    for p,sha in (seal["inputs"] | seal["source_sha256"]).items():
        require(mature.sha(p)==sha,f"Sealed input changed {p}")
    start=mature.now()
    eta=[(start+timedelta(seconds=s)).isoformat() for s in seal["eta_seconds"]]
    write(ROOT/"started.json",dict(at=start.isoformat(),eta=eta,source_sha=seal["source_sha"]))
    print(f"Formal evaluation budget {LIMIT} GS. Estimated completion {eta}",flush=True)
    env=os.environ|{k:"1" for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS")}
    active={}
    failed=[]
    try:
        for seed in SEEDS:
            for arm in ARMS:
                key=f"{seed}.{arm}"
                log=(ROOT/f"{key}.log").open("xb")
                proc=subprocess.Popen([sys.executable,"-u","-m","scripts.dst_graph_d","worker",str(seed),arm],
                    stdout=log,stderr=subprocess.STDOUT,env=env,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
                active[key]=proc,log
        while active:
            for key,(proc,log) in list(active.items()):
                code=proc.poll()
                if code is None:
                    continue
                log.close()
                del active[key]
                if code:
                    failed.append(key)
                    (ROOT/"STOP_REQUESTED").touch()
                print(f"Worker {key} exited code={code}",flush=True)
            if active:
                time.sleep(1)
    finally:
        if active:
            (ROOT/"STOP_REQUESTED").touch()
            for proc,log in active.values():
                proc.wait()
                log.close()
        budgets = [r for seed in SEEDS for arm in ARMS for r in
                   frozen.legacy.rows_read(ROOT/f"{seed}.{arm}"/"attempts.jsonl")]
        attempted=sum(x["event"]=="start" for x in budgets)
        completed=sum(x["event"]=="complete" for x in budgets)
        finish=mature.now()
        write(ROOT/"completion.json",dict(source_sha=seal["source_sha"],failed=failed,attempted=attempted,
            completed=completed,wall_seconds=(finish-start).total_seconds(),finished=finish.isoformat(),
            physical_tails=sum(r.get("tail",0) for r in budgets)))
    require(not failed and attempted==completed==LIMIT,"Incomplete fixed budget; trajectories retained")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("preflight","run","all","report","worker"))
    parser.add_argument("seed",type=int,nargs="?")
    parser.add_argument("arm",nargs="?")
    args=parser.parse_args()
    torch.set_num_threads(1)
    ROOT.mkdir(parents=True,exist_ok=True)
    if args.phase=="worker":
        worker(args.seed,args.arm)
        return
    with run_lock(ROOT):
        if args.phase in ("preflight","all"):
            preflight()
        if args.phase in ("run","all"):
            supervise()
        if args.phase in ("run","all","report"):
            from scripts.dst_graph_d_report import report
            report()


if __name__=="__main__":
    main()
