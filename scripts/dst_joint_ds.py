"""Six sealed, from-scratch D/S experiments on the original event engine."""
import argparse
from dataclasses import asdict,replace
from datetime import timedelta
import gzip
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from types import SimpleNamespace

import numpy as np
import torch

from comparison.scenarios.learning import DeterministicScheduler
from edge_d.world import stable_seed
from edge_joint.adaptive_physics import footprint
from edge_joint.adaptive_storage import append,publish,run_lock
from edge_joint.deployment_constraint import CostDelayScale,DeploymentConstraint,MultiplierGate
from edge_joint.inventory_joint import scheduler_for
from edge_joint.scheduling_credit import Charge,Decision,GlobalCredit,scoring_charge
from edge_s.agent import SReplay
from edge_s.system_agent import SystemSchedulingAgent
from scripts import dst_graph_d as graph, exp093_run, exp112_training_safety as safety


ROOT=Path("runs/results/DST_JOINT_DS")
DOC=Path("research/DST_JOINT_DS")
BASE="da5d80f5b7107a446bab2996229b26791ac572b6"
SEEDS=graph.SEEDS
ARMS=("A","B","C")
LIMIT=4176
CHECKPOINTS=(0,168,504)
PER_JOB=dict(train=504,eval=192)
SCALE=CostDelayScale(.029711367829068105,510.880859375,.4)
INITIAL=10*SCALE.target/SCALE.cost
DUAL_LR=INITIAL/4.
mature,physics,require,write,fp=graph.mature,graph.physics,graph.require,graph.write,graph.fp
frozen,at=graph.frozen,graph.at
PROTOCOL=mature.ROOT/"protocol.json"
RESOURCE=Path("runs/results/EXP114/resource_tables.json")

EVENT_DTYPE=np.dtype([("time","<f8"),("step","<u2"),("request","<u4"),("stage","u1"),("node","u1"),
    ("eligible","<u4"),("s_version","<u2"),("dual_version","<u2"),("context","<f4",(4,)),
    ("cpu_inflight_route_bottleneck","<f4",(32,4))])


def training_cases(seed):
    def case(label,i,mode,slots,train):
        def key(stream):
            return stable_seed("DST_JOINT_DS.v1",seed,label,i,stream)
        return dict(id=f"DST_JOINT_DS.{seed}.{label}.{i}",seed=seed,part="T" if train else "test",index=i,slots=slots,
            training_start=0,split="train" if train else "holdout",
            lifecycle=dict(plan_seed=key("plan"),mode=mode,offset=0),
            **{k:key(k) for k in ("population","scene","decoder","traffic")})
    return dict(train=[case("train",i,"fluctuate",168,True) for i in range(3)],
                eval=[case("eval",i,mode,32,False) for i,mode in enumerate(("grow","decline"))])


def world(case,p):
    return mature._world(case,p["candidate"],asset_root=ROOT/"external")


class JointSimulator(graph.ExecutionFeedbackSimulator):
    """Only C adds context and a passive global dispatch-order recording."""

    def __init__(self,*args,context,**kwargs):
        super().__init__(*args,**kwargs)
        self.joint_context=context
        self.decisions_this_window=[]

    def observation(self,request):
        obs,mask=super().observation(request)
        c=self.joint_context
        if c.arm=="C":
            columns=np.array([np.log1p(self.active_requests/32.),c.holding,
                              max(0.,(c.end-self.now)/c.end),c.period_phase],dtype=np.float32)
            obs=np.concatenate((obs,np.broadcast_to(columns,(len(obs),4))),axis=1)
            self.last_observation=obs,mask
        return obs,mask

    def ready(self,request,previous=None):
        super().ready(request,previous)
        c=self.joint_context
        if c.arm=="C" and c.train:
            obs,mask=self.last_observation
            stage=self.c.services[request.arrival.service][request.index]
            self.decisions_this_window.append(Decision(self.now,obs,mask,request.destination,request.id,stage,
                                                       c.gs,self.version,c.dual_version))


def save_dispatches(stream,decisions):
    records=np.empty(len(decisions),dtype=EVENT_DTYPE)
    powers=np.left_shift(np.uint32(1),np.arange(32,dtype=np.uint32))
    for i,d in enumerate(decisions):
        records[i]=(d.time,d.collection_step,d.request,d.stage,d.action,
                   (powers*d.mask).sum(dtype=np.uint32),d.version,d.dual_version,d.obs[0,24:],d.obs[:,16:20])
    stream.write(records.tobytes())


class Learners:
    def __init__(self,seed,arm):
        self.arm=arm
        self.cfg=exp093_run.settings(seed)
        self.d,self.gate=graph.instantiate(seed,"C")
        self.gate=MultiplierGate(self.gate,INITIAL)
        self.dopt=torch.optim.Adam(self.d.parameters(),lr=self.cfg.d_lr)
        self.gopt=torch.optim.Adam(self.gate.value.parameters(),lr=.001)
        self.offset=torch.zeros(8)
        if arm=="A":
            self.s=DeterministicScheduler()
            self.replay=None
        else:
            self.s=scheduler_for(self.cfg) if arm=="B" else SystemSchedulingAgent(seed,INITIAL)
            self.replay=SReplay(self.cfg.replay_capacity,self.cfg.replay_age)
        self.d_updates=0
        self.constraint=DeploymentConstraint(SCALE,self.gate,self.cfg.gamma,DUAL_LR)

    def identity(self):
        return dict(d=mature.digest(self.d.state_dict()),gate=mature.digest(self.gate.state_dict()),
            s=mature.digest(self.s.state_dict()) if self.replay is not None else "LoadAwareHeuristic",
            d_opt_entries=len(self.dopt.state),gate_opt_entries=len(self.gopt.state),dual=self.gate.multiplier,
            s_opt_entries=len(self.s.optimizer.state) if self.replay is not None else 0,
            replay_entries=len(self.replay) if self.replay is not None else 0,d_updates=self.d_updates,s_updates=self.s.updates)

    def state(self):
        return dict(d=self.d.state_dict(),gate=self.gate.state_dict(),dopt=self.dopt.state_dict(),
            gopt=self.gopt.state_dict(),offset=self.offset,dual=self.gate.multiplier,d_updates=self.d_updates,
            s=self.s.state_dict() if self.replay is not None else None,
            s_actions=self.s.actions,replay=self.replay)

    def restore(self,state):
        self.d.load_state_dict(state["d"])
        self.gate.load_state_dict(state["gate"])
        self.dopt.load_state_dict(state["dopt"])
        self.gopt.load_state_dict(state["gopt"])
        self.offset=state["offset"]
        self.gate.multiplier=state["dual"]
        self.d_updates=state["d_updates"]
        if state["s"] is not None:
            self.s.load_state_dict(state["s"])
        self.s.actions=state["s_actions"]
        self.replay=state["replay"]


def registered_inputs():
    p=mature.read(PROTOCOL)
    inputs={x.as_posix():mature.sha(x) for x in (PROTOCOL,RESOURCE)}
    require(inputs[RESOURCE.as_posix()]==p["resource_table_sha"],"Frozen resource table")
    cases={str(seed):training_cases(seed) for seed in SEEDS}
    previous=list(p["cases"])
    for document in ("DST_CF_D","DST_COST_D","DST_CONSTRAINED","DST_FEASIBLE_D"):
        record=mature.read(Path("research")/document/"verification.json")
        record=record.get("seal",record)
        for sets in record["cases"].values():
            previous.extend(sets["eval"])
            training=sets["train"]
            previous.extend(training if isinstance(training,list) else [training])
    new=[c for splits in cases.values() for group in splits.values() for c in group]
    for key in (lambda c:c["lifecycle"]["plan_seed"],*(lambda c,k=k:c[k] for k in ("traffic","scene","decoder","population"))):
        require(len({key(c) for c in new})==len(new) and not {key(c) for c in new}&{key(c) for c in previous},
                "Independent demand and physical stream identities")
    for case in new:
        world(case,p)
        for kind in ("plans","plan_identities"):
            path=ROOT/"external"/kind/f"{case['lifecycle']['plan_seed']}.json"
            inputs[path.as_posix()]=mature.sha(path)
    return cases,inputs


def initialize_audit():
    checks={}
    for seed in SEEDS:
        a,b,c=(Learners(seed,arm) for arm in ARMS)
        states=[x.identity() for x in (a,b,c)]
        require(len({x["d"] for x in states})==1 and len({x["gate"] for x in states})==1
                and all(not x[k] for x in states for k in ("d_opt_entries","gate_opt_entries","s_opt_entries","replay_entries")),
                "Independent empty optimizers and common D")
        for learner in (b,c):
            require(mature.digest(learner.s.online.state_dict())==mature.digest(learner.s.target.state_dict()),
                    "Target initialized from current online network")
        s0=b.s.online.encoder[0]
        s1=c.s.online.encoder[0]
        require(torch.equal(s0.weight,s1.weight[:,:24]) and torch.equal(s0.bias,s1.bias),"Common S encoder")
        with torch.no_grad():
            x=torch.rand(8,32,24)
            x[:,:,7]=(x[:,:,7]>.5).float()
            stimulus=torch.cat((x,torch.ones(8,32,4)),dim=-1)
            q=c.s.q_components(stimulus)
            torch.testing.assert_close(-q[:,:,0]-INITIAL*q[:,:,1],b.s.team_q(x),atol=2e-6,rtol=1e-5)
        checks[str(seed)]={arm:state for arm,state in zip(ARMS,states,strict=True)}
    return checks


def register():
    require(not (ROOT/"seal.json").exists() and not frozen.git("status","--porcelain","--untracked-files=no"),"Seal committed source once")
    protected=("comparison","configs","edge_d","edge_s/agent.py","edge_joint/adaptive_physics.py",
               "edge_joint/joint_timing.py","edge_joint/graph_placement.py",
               "research/DST_DYNAMIC","research/DST_GRAPH_D","research/DST_CF_D","research/DST_COST_D",
               "research/DST_CONSTRAINED","research/DST_FEASIBLE_D","research/EXP128")
    require(not frozen.git("diff",BASE,"HEAD","--name-only","--",*protected),"Protected code or evidence changed")
    cases,inputs=registered_inputs()
    sources={x:mature.sha(x) for x in ("scripts/dst_joint_ds.py","scripts/dst_joint_ds_report.py",
        "edge_joint/scheduling_credit.py","edge_s/system_agent.py","research/DST_JOINT_DS/PROTOCOL.md",
        "scripts/exp112_training_safety.py","edge_joint/adaptive_training.py","edge_d/_engine/edge_rl/physics.py")}
    seal=dict(source=frozen.head(),base=BASE,cases=cases,inputs=inputs,sources=sources,budget=LIMIT,
        per_job=PER_JOB,init=initialize_audit(),safety=safety.checks(),scale=asdict(SCALE),lambda_initial=INITIAL,
        dual_lr=DUAL_LR,gates=dict(p99_ms=10.,stop_window=16),event_dtype=EVENT_DTYPE.descr,
        configurations={str(seed):asdict(exp093_run.settings(seed)) for seed in SEEDS},
        time=mature.now().isoformat())
    write(ROOT/"seal.json",seal)
    print(f"Sealed {LIMIT} GS and six cold-start jobs",flush=True)


def one_step(env,sim,previous,case,p,L,deploy,mu,context,epsilon,collect,recorded):
    cfg=replace(L.cfg,periods=p,freeze_ds=not collect,freeze_s=not collect)
    original=graph.RecordedActorObservation(mu)
    def factory(*args,**kwargs):
        return JointSimulator(*args,context=context,**kwargs)
    external=at.ExternalCollection(context.gs,case["slots"],previous,recorded) if collect else None
    if sim is not None: sim.decisions_this_window.clear()
    captured=[]
    def boundary(env,sim,period,when):
        if when=="end":
            captured.append(sim)
    rows,_,transitions=at.episode(cfg,env,original,L.s,L.gate,case["scene"],case["split"],case["index"]+1,
        recorded_matrices=[None]*(p-1)+[deploy],continuation=(p-1,sim) if sim is not None else None,
        control=at.RolloutControl(environment_seed=case["population"],sample_d=False,epsilon=epsilon,
                                  fixed_decoder_key=case["decoder"],observe_period=1),
        boundary=boundary,profile=True,simulator_factory=factory,finalize=p==case["slots"],external_collection=external)
    require(len(rows)==len(captured)==1,"One physical GS")
    return captured[0],rows[0],transitions


def rollout(job,case,protocol,L,phase,start,train,design=None):
    env=world(case,protocol) if design is None else design.world(case,protocol)
    sim,previous,cohort=None,None,None
    context=SimpleNamespace(arm=L.arm,train=train,end=24*case["slots"],gs=start,holding=0.,period_phase=0.,
                            dual_version=L.d_updates)
    credit=GlobalCredit(.99,24.) if train and L.arm=="C" else None
    updater=at.PeriodUpdates(L.cfg,L.s,L.replay,case["scene"]) if train and L.replay is not None else None
    if updater is not None and design is not None:
        updater.rng=design.replay_rng(case)
    stub=SimpleNamespace(cursor=0,budget=0,metrics=[],online_start=torch.empty(0),target_start=torch.empty(0))
    rows,updates,actor_batch,releases=[],[],[],[]
    old_dispatch=np.zeros((28,32),dtype=int)
    recorded=0
    stop=None
    clock=time.perf_counter()
    first=L.identity()
    stream_path=job.folder/f"{phase}.dispatch.bin.gz"
    stream=gzip.open(stream_path,"xb",compresslevel=1) if credit is not None else None
    try:
        for p in range(1,case["slots"]+1):
            tick=time.perf_counter()
            terminal=p==case["slots"]
            gs=start+p
            env.w.t=(p-1)*24
            if sim is not None:
                env.old=sim.deployment.copy()
                sim.refresh_pressure()
            demand=env.w.node_demand()
            if L.arm=="C": L.s.multiplier=L.gate.multiplier
            state=at.macro_state(env,sim,demand,previous,p-1,case["slots"])
            with torch.set_grad_enabled(train):
                if design is None:
                    mu=graph.mean(L.d,env,sim,rows[-1] if rows else None)
                else:
                    obs=graph.observe(env,sim,rows[-1] if rows else None)
                    mu=design.mean(L,obs)
                if train or case.get("sample_policy",False):
                    rng=(np.random.default_rng(stable_seed("DST_JOINT_DS.v1",job.seed,case["id"],p,"D"))
                         if design is None else design.action_rng(case,p))
                    latent,lp=graph.draw(mu,rng.normal(size=212),L.cfg.sigma)
                    if train:
                        value=L.gate(state)[1] if design is None else design.capture(L,obs,state,mu)
                else:
                    latent=mu.detach()
            pose=graph.decode(L.cfg,env,"C",latent.numpy(),case["decoder"])
            context.gs,context.dual_version=gs,L.d_updates
            context.holding=env.cost["holding_weight"]*footprint(env,pose.matrix)/SCALE.cost
            context.period_phase=1.-(p-1)/case["slots"]
            epsilon=max(.05,.25-.20*(gs-1)/(L.cfg.epsilon_steps-1)) if train and L.arm!="A" else 0.
            collect=train and L.arm=="B"
            job.begin(phase,p,8 if terminal else 0)
            sim,row,local=one_step(env,sim,previous,case,p,L,pose.matrix,mu,context,epsilon,collect,recorded)
            arrivals=[r for r in sim.requests[-len(row["arriving_users"]):]] if row["arriving_users"] else []
            require(sim.now==p*24+(8 if terminal else 0) and not np.any(sim.deployment!=pose.matrix),"Physical boundary or deployment")
            counts=sim.dispatch_counts-old_dispatch
            old_dispatch=sim.dispatch_counts.copy()
            require(int(counts.sum())==row["s_decisions"]+row.get("drain_decisions",0) and not counts[~sim.deployment].any(),
                    "Stage-to-node conservation")
            row.update(gs=gs,dispatch_counts_by_stage_node=counts.tolist(),d_update=L.d_updates,s_update=L.s.updates,
                       candidate_matrix=row["active_matrix"],d_latent=latent.tolist(),d_mean=mu.detach().tolist(),
                       lambda_used=L.gate.multiplier,case=case["id"])
            prev=rows[-1] if rows else None
            if prev is not None: physics.settle(env,prev,cohort)
            if terminal:physics.settle(env,row,arrivals)
            rho,_,_=graph.release_credit(row,prev,terminal,L.cfg.gamma)
            row["d_causal_credit"]=rho
            rows.append(row)
            cohort,previous=arrivals,demand
            job.end(phase,p,time.perf_counter()-tick)

            if train:
                stop=safety.persistent_failure([x for x in rows if "score_deadline" in x][-(17 if terminal else 16):])
                stage_batch=local
                if credit is not None:
                    invoice=Charge(row["start"],row["start"],(row["holding_cost"]+row["switch_cost"])/SCALE.cost,
                                   0.,("cost",p),True)
                    matured=[x for x in (prev,row if terminal else None) if x is not None]
                    charges=[invoice]+[scoring_charge(x,SCALE,sim.now) for x in matured]
                    events=sim.decisions_this_window
                    require(len(events)==int(counts.sum()),"One recorded decision per actual S dispatch")
                    stage_batch=credit.advance(events,charges,sim.now,terminal)
                    save_dispatches(stream,events)
                    row["global_credit"]=credit.audit()|dict(period_charges=[asdict(c) for c in charges],
                        intervals=len(stage_batch),nonzero_intervals=sum(t.cost!=0. or t.residual!=0. for t in stage_batch))
                if updater is not None and not stop:
                    prior_s=at.parameters(L.s.online)
                    row["s_learning"]=updater.advance(stage_batch,gs)
                    row["s_learning"]["parameter_change"]=float((at.parameters(L.s.online)-prior_s).norm())
                    updater.cursor=0
                if collect:
                    recorded+=len(local)
                    local.clear()
                utility=L.constraint.observe(row,prev,terminal,sim.now)
                releases.append(utility)
                actor_batch.append((None,lp,value))
                if p%8==0 and not stop:
                    with torch.no_grad():
                        nxt=0. if terminal else float(L.gate(at.macro_state(env,sim,env.w.node_demand(),demand,p,case["slots"]))[1])
                    targets=graph.bootstrap_returns(releases,L.cfg.gamma,nxt)
                    if L.replay is not None:
                        stub.online_start=at.parameters(L.s.online)
                        stub.target_start=at.parameters(L.s.target)
                    if design is None:
                        log=at.update(L.cfg,L.d,L.s,L.dopt,L.replay,L.gate,L.gopt,rows[-8:],actor_batch,[],L.d_updates+1,L.d_updates,
                            period_updates=stub,d_credit_offset=L.offset,return_targets=targets)
                    else:
                        log=design.update(job,L,env,sim,rows[-8:],actor_batch,targets,stub,terminal,demand,case)
                    L.d_updates+=1
                    require(log["d_change"]>0 and log["d_samples"]==8 and all(torch.isfinite(w).all() for w in L.d.parameters()),
                            "Real finite D optimizer step required")
                    log.update(d_updates=L.d_updates,s_updates=L.s.updates,gs=gs,dual=L.constraint.advance())
                    updates.append(log)
                    append(job.folder/"updates.jsonl",[log])
                    releases.clear()
                    actor_batch.clear()
                    if gs==8:job.smoke(rows,log,time.perf_counter()-clock)
            if prev is not None:append(job.folder/f"{phase}.scored.jsonl",[prev])
            if terminal:append(job.folder/f"{phase}.scored.jsonl",[row])
            if stop:
                break
    finally:
        if stream is not None:stream.close()
    ledger=frozen.legacy.timing.ds.attach_real_completions(rows,sim)
    for x,r in zip(ledger,sim.requests,strict=True): x["user"]=r.arrival.user
    scored=[r for r in rows if "score_deadline" in r]
    finished=len(scored)==case["slots"]
    if credit is not None:
        audit=credit.audit()
        require(not finished or (audit["transitions"]==sim.decisions and audit["charges"]==2*case["slots"]),
                "Complete terminal S transition and charge ledger")
        if finished:
            components=np.asarray([((r["holding_cost"]+r["switch_cost"])/SCALE.cost,
                                     SCALE.residual(*SCALE.totals(r))) for r in rows])
            macro=(.99**np.arange(len(rows)))@components
            require(np.allclose(macro,audit["actual"],rtol=1e-11,atol=1e-10),"Independent D/S fact reconciliation")
            audit["macro"]=macro.tolist()
    else:audit=None
    if finished:
        require(np.isclose(sum(.99**i*r["d_causal_credit"] for i,r in enumerate(rows)),
                           sum(.99**i*r["reward_raw"] for i,r in enumerate(rows)),atol=1e-8),"Raw causal Reward")
    last=L.identity()
    require(train or first==last,"Evaluation changed learner state")
    stats=frozen.legacy.timing.statistics(rows,ledger,sim.active_requests) if finished else None
    result=dict(rows=rows,ledger=ledger,training=train,case=case,phase=phase,updates=updates,metrics=stats,
        stop=stop,finished=finished,scored_gs=len(scored),s_choices=sim.decisions,credit=audit,before=first,after=last,
        seconds=time.perf_counter()-clock,all_requests_hash=fp(frozen.request_ids(ledger)))
    write(job.folder/f"{phase}.json",result)
    if design is not None:
        design.finish()
    return stop


class Job:
    def __init__(self,seed,arm,root=ROOT,budget=None,all_learn_s=False):
        self.seed,self.arm=seed,arm
        self.root=root
        self.budget=PER_JOB if budget is None else budget
        self.all_learn_s=all_learn_s
        self.folder=root/f"{seed}.{arm}"
        self.folder.mkdir()
        self.log=self.folder/"attempts.jsonl"
        self.used=dict.fromkeys(self.budget,0)

    def begin(self,phase,p,tail):
        category="train" if phase.startswith("train") else ("random" if phase.startswith("random") else "eval")
        require(not (self.root/"STOP").exists() and self.used[category]<self.budget[category],"Budget or supervised stop")
        self.used[category]+=1
        append(self.log,[dict(event="start",category=category,phase=phase,gs=p,tail=tail)])

    def end(self,phase,p,seconds):
        append(self.log,[dict(event="complete",phase=phase,gs=p,seconds=seconds)])

    def smoke(self,rows,log,seconds):
        require(len(rows)==8 and log["d_updates"]==1 and
                (log["s_updates"]>0 if self.all_learn_s or self.arm!="A" else log["s_updates"]==0),
                "Cold start exercised actual update path")
        write(self.folder/"ready.json",dict(seconds_per_gs=seconds/8,
            common_first_draw=fp(rows[0]["d_latent"]),requests=[fp(r["arriving_users"]) for r in rows],
            d_updates=log["d_updates"],s_updates=log["s_updates"]))
        until=time.perf_counter()+240.
        while not (self.root/"proceed.json").exists():
            require(time.perf_counter()<until and not (self.root/"STOP").exists(),"Smoke gate aborted")
            time.sleep(.25)


def worker(seed,arm):
    seal=mature.read(ROOT/"seal.json")
    require((ROOT/"started.json").exists() and seal["source"]==frozen.head() and seed in SEEDS and arm in ARMS,"Worker seal")
    job=Job(seed,arm)
    try:
        p=mature.read(PROTOCOL)
        L=Learners(seed,arm)
        initial=L.identity()
        require(initial==seal["init"][str(seed)][arm],"Cold start identity")
        checkpoints={}
        def checkpoint(n):
            path=job.folder/f"GS{n}.pt"
            publish(path,L.state())
            checkpoints[str(n)]=dict(path=path.as_posix(),sha256=mature.sha(path),identity=L.identity())
        checkpoint(0)
        cases=seal["cases"][str(seed)]
        stopped=None
        for i,case in enumerate(cases["train"]):
            result=rollout(job,case,p,L,f"train{i}",168*i,True)
            if result:
                stopped=result
                path=job.folder/"stopped.pt"
                publish(path,L.state())
                break
            if (i+1)*168 in CHECKPOINTS:checkpoint((i+1)*168)
        if not stopped:
            require(L.d_updates==63 and (arm=="A" or L.s.updates==504*L.cfg.s_updates_per_gs),"Full online update budget")
        for n,x in checkpoints.items():
            candidate=Learners(seed,arm)
            candidate.restore(torch.load(x["path"],map_location="cpu",weights_only=False))
            require(candidate.identity()==x["identity"],"Own checkpoint and optimizer restore")
            for i,e in enumerate(cases["eval"]):
                rollout(job,e,p,candidate,f"eval{n}.{i}",int(n),False)
        write(job.folder/"done.json",dict(initial=initial,final=L.identity(),checkpoints=checkpoints,
            attempted=job.used,stop=stopped))
    except Exception:
        write(job.folder/"failure.json",dict(attempted=job.used,traceback=traceback.format_exc()))
        raise


def run(root=ROOT,module="scripts.dst_joint_ds"):
    seal=mature.read(root/"seal.json")
    require(not (root/"started.json").exists() and seal["source"]==frozen.head()
            and not frozen.git("status","--porcelain","--untracked-files=no"),"One sealed execution")
    for path,checksum in (seal["inputs"]|seal["sources"]).items():
        require(mature.sha(path)==checksum,f"Sealed input changed {path}")
    start=mature.now()
    write(root/"started.json",dict(time=start.isoformat()))
    env=os.environ|{k:"1" for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS")}
    children,failed={},[]
    smoke_passed=False
    try:
        for seed in SEEDS:
            for arm in ARMS:
                name=f"{seed}.{arm}"
                stream=(root/f"{name}.log").open("xb")
                process=subprocess.Popen([sys.executable,"-u","-m",module,"worker",str(seed),arm],
                    stdout=stream,stderr=subprocess.STDOUT,env=env,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
                children[name]=(process,stream)
        while children:
            for name,(process,stream) in list(children.items()):
                status=process.poll()
                if status is not None:
                    stream.close()
                    del children[name]
                    print(f"{name} exited {status}",flush=True)
                    if status:
                        failed.append(name)
                        if not smoke_passed:(root/"STOP").touch()
            if not smoke_passed and not failed:
                paths=[root/f"{seed}.{arm}"/"ready.json" for seed in SEEDS for arm in ARMS]
                if all(p.exists() for p in paths):
                    checks=[mature.read(p) for p in paths]
                    for k in (0,3):
                        comparable=checks[k:k+3]
                        require(all(q["common_first_draw"]==comparable[0]["common_first_draw"] and
                                    q["requests"]==comparable[0]["requests"] for q in comparable),"Paired cold-start streams")
                    rates=[x["seconds_per_gs"] for x in checks]
                    if seal.get("common_exogenous"):
                        require(all(x["requests"]==checks[0]["requests"] for x in checks),"Cross-initialization exogenous smoke")
                    estimates=[(mature.now()+timedelta(seconds=(sum(seal["per_job"].values())-8)*max(rates)*k+30)).isoformat()
                               for k in (.85,1.3)]
                    write(root/"proceed.json",dict(jobs=checks,eta=estimates))
                    smoke_passed=True
                    print(f"Six independent cold-start smoke jobs passed, seconds/GS {rates}, ETA {estimates}",flush=True)
            time.sleep(.5)
    except Exception:
        failed.append("supervisor")
        raise
    finally:
        if children:
            (root/"STOP").touch()
            for process,stream in children.values():
                process.wait()
                stream.close()
        totals=dict.fromkeys(seal["per_job"],0)
        complete,tail=0,0
        for path in root.glob("20*/attempts.jsonl"):
            for row in frozen.legacy.rows_read(path):
                if row["event"]=="start":
                    totals[row["category"]]+=1
                    tail+=row["tail"]
                else:complete+=1
        require(sum(totals.values())<=seal["budget"],"Global physical budget")
        write(root/"completion.json",dict(source=seal["source"],attempted=totals,completed=complete,tail_seconds=tail,
            failed=failed,smoke_passed=smoke_passed,seconds=(mature.now()-start).total_seconds()))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("all","register","run","report","worker"))
    parser.add_argument("seed",type=int,nargs="?")
    parser.add_argument("arm",nargs="?")
    args=parser.parse_args()
    torch.set_num_threads(1)
    if args.phase=="worker":
        worker(args.seed,args.arm)
        return
    with run_lock(ROOT):
        if args.phase in ("register","all"):register()
        if args.phase in ("run","all"):run()
        if args.phase in ("report","run","all"):
            from scripts.dst_joint_ds_report import report
            report()


if __name__=="__main__":
    main()
