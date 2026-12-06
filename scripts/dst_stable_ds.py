"""Common-demand, from-scratch graph Actor–Critic comparison."""
import argparse
from dataclasses import asdict,replace
from pathlib import Path
import traceback

import numpy as np
import torch

from edge_d.world import stable_seed
from edge_joint.adaptive_physics import footprint
from edge_joint.adaptive_storage import publish,run_lock
from edge_joint.graph_value import ConditionedPlacement,GraphValue,legacy_components,mix,returns
from scripts import dst_graph_d as graph,dst_joint_ds as joint

ROOT=Path("runs/results/DST_STABLE_DS")
DOC=Path("research/DST_STABLE_DS")
BASE="f9956fcdd85a04b9d29eb631a76e09e3fbb3377c"
PRIOR="ef44f6da6d7ff7f5e45688890d7a41a203927c95"
SEEDS,ARMS=joint.SEEDS,joint.ARMS
SCALE,INITIAL,DUAL_LR=joint.SCALE,joint.INITIAL,joint.DUAL_LR
PROTOCOL,RESOURCE=joint.PROTOCOL,joint.RESOURCE
PER_JOB=dict(train=504,eval=224,random=32)
LIMIT=4560
require,write,mature,frozen,fp=joint.require,joint.write,joint.mature,joint.frozen,joint.fp


def shared_cases():
    def case(part,i,mode,slots):
        def key(stream):
            return stable_seed("DST_STABLE_DS.v1",part,i,stream)
        return dict(id=f"DST_STABLE_DS.{part}.{i}",part="T" if part=="train" else "test",index=i,slots=slots,
            training_start=0,split="train" if part=="train" else "holdout",
            lifecycle=dict(plan_seed=key("plan"),mode=mode,offset=0),
            **{k:key(k) for k in ("population","scene","decoder","traffic")})
    return dict(train=[case("train",i,"fluctuate",168) for i in range(3)],
                eval=[case("eval",i,mode,32) for i,mode in enumerate(("grow","decline","fluctuate"))])


def world(case,protocol):
    return mature._world(case,protocol["candidate"],asset_root=ROOT/"external")


class Learners(joint.Learners):
    def __init__(self,seed,arm):
        # The original B scheduler and local transition path are used by every arm.
        super().__init__(seed,"B")
        self.variant=arm
        self.critic=None
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(stable_seed("DST_STABLE_DS.v1",seed,"independent-critic"))
            if arm!="A":
                self.critic=GraphValue()
                self.gopt=torch.optim.Adam(self.critic.parameters(),lr=.001)
            if arm=="C":
                self.d=ConditionedPlacement(self.d,INITIAL)
                self.dopt=torch.optim.Adam(self.d.parameters(),lr=self.cfg.d_lr)

    def identity(self):
        return super().identity()|dict(critic=mature.digest(self.critic.state_dict()) if self.critic is not None else None,
            s_online=mature.digest(self.s.online.state_dict()),s_target=mature.digest(self.s.target.state_dict()),
            actor_common=mature.digest({k:v for k,v in self.d.state_dict().items() if k!="lambda_direction"}),
            actor_count=sum(p.numel() for p in self.d.parameters()),
            critic_count=sum(p.numel() for p in (self.critic or self.gate).parameters() if p.requires_grad))

    def state(self):
        return super().state()|dict(critic=self.critic.state_dict() if self.critic is not None else None,variant=self.variant)

    def restore(self,state):
        require(state["variant"]==self.variant,"Own model architecture")
        super().restore(state)
        if self.critic is not None:self.critic.load_state_dict(state["critic"])


def cosine(a,b):
    denom=a.norm()*b.norm()
    return float((a@b)/denom) if denom else None


class Design:
    def __init__(self,job,phase,history):
        self.job,self.phase,self.history=job,phase,history
        self.states=[]
        self.terminal_panel=None

    world=staticmethod(world)

    @staticmethod
    def replay_rng(case):
        return np.random.default_rng(stable_seed("DST_STABLE_DS.v1",case["id"],"S-replay"))

    @staticmethod
    def action_rng(case,p):
        return np.random.default_rng(stable_seed("DST_STABLE_DS.v1",case["id"],p,"D-noise"))

    @staticmethod
    def mean(learner,obs,multiplier=None):
        if learner.variant=="C":
            return learner.d(obs,learner.gate.multiplier if multiplier is None else multiplier)
        return learner.d(obs)

    @staticmethod
    def value(learner,obs,macro):
        return legacy_components(learner.gate,macro) if learner.critic is None else learner.critic(obs,macro)

    def capture(self,L,obs,macro,mu):
        components=self.value(L,obs,macro)
        self.states.append((obs,macro,mu.detach(),components))
        return L.gate(macro)[1] if L.critic is None else mix(components,L.gate.multiplier)

    def update(self,job,L,env,sim,rows,credit,legacy_target,stub,terminal,demand,case):
        p=rows[-1]["period"]
        multiplier=L.gate.multiplier
        with torch.no_grad():
            macro=joint.at.macro_state(env,sim,env.w.node_demand(),demand,p,case["slots"])
            if terminal:
                tail=torch.zeros(2)
            elif L.critic is None:
                tail=legacy_components(L.gate,macro)
            else:
                old=env.old
                env.old=sim.deployment
                next_observation=graph.observe(env,sim,rows[-1])
                env.old=old
                tail=L.critic(next_observation,macro)
            targets=returns(rows,L.cfg.gamma,tail)
            immediate=returns(rows,L.cfg.gamma,torch.zeros(2))
        values=torch.stack([x[3] for x in self.states])
        advantages=targets-values.detach()
        terms=torch.stack([x[1] for x in credit])*L.cfg.gamma**torch.arange(len(credit))
        params=tuple(L.d.parameters())
        def vector(loss):
            return torch.cat([v.flatten() for v in torch.autograd.grad(loss,params,retain_graph=True)])
        cost_direction=vector((terms*advantages[:,0]).mean())
        constraint_direction=vector((terms*advantages[:,1]).mean())
        offset=L.offset.detach().clone() if L.critic is None else None
        if L.critic is None:
            scalar_target=legacy_target
            scalar_values=torch.stack([x[2].detach() for x in credit])
            actual_adv=scalar_target-scalar_values-offset
            pre=vector(-(terms*actual_adv).mean())
            value_loss=None
            component_loss=None
            cfg=L.cfg
        else:
            scalar_target=mix(targets,multiplier)
            pre=cost_direction+multiplier*constraint_direction
            value_loss,component_loss=L.critic.loss(values,targets)
            cfg=replace(L.cfg,d_advantage_calibration=False)
        before=joint.at.parameters(L.critic) if L.critic is not None else None
        # One audit state and decoder identity before and after the actual optimizer update.
        old=env.old
        env.old=sim.deployment
        with torch.no_grad():
            probe=graph.observe(env,sim,rows[-1])
            reference=self.mean(L,probe).numpy()
        decoder=case["decoder"]
        reference_layout=graph.decode(L.cfg,env,"C",reference,decoder).matrix
        env.old=old
        z=joint.at.update(cfg,L.d,L.s,L.dopt,L.replay,L.gate,L.gopt,rows,credit,[],L.d_updates+1,L.d_updates,
            period_updates=stub,d_credit_offset=L.offset if L.critic is None else None,return_targets=scalar_target,
            value_loss=value_loss,value_module=L.critic)
        after=torch.cat([x.grad.detach().flatten() for x in params])
        require(torch.isclose(pre.norm(),torch.tensor(z["d_gradient"]),rtol=2e-4,atol=2e-4),
                "Audited gradient must match actual Actor loss")
        with torch.no_grad():
            movement=torch.stack([self.mean(L,x[0])-x[2] for x in self.states])
            next_mean=self.mean(L,probe).numpy()
        env.old=sim.deployment
        next_layout=graph.decode(L.cfg,env,"C",next_mean,decoder).matrix
        env.old=old
        residual=values.detach()-targets
        physical_units=residual*residual.new_tensor([SCALE.cost,SCALE.target*SCALE.requests])
        groups={}
        for name in ("global_controls","stage_controls","factor_a","factor_b"):
            groups[name]=float(torch.cat([v.grad.flatten() for v in getattr(L.d,name).parameters()]).norm())
        if L.variant=="C":groups["lambda_direction"]=float(L.d.lambda_direction.grad.norm())
        z["stability"]=dict(values=values.detach().tolist(),targets=targets.tolist(),released_returns=immediate.tolist(),
            bootstrap_contribution=(targets-immediate).tolist(),advantages=advantages.tolist(),
            critic_mae_physical=physical_units.abs().mean(0).tolist(),
            critic_rmse_physical=physical_units.square().mean(0).sqrt().tolist(),
            critic_component_loss=component_loss.detach().tolist() if component_loss is not None else None,
            critic_change=float((joint.at.parameters(L.critic)-before).norm()) if before is not None else z["value_change"],
            gradient_before=z["d_gradient"],gradient_after=float(after.norm()),
            cost_gradient=float(cost_direction.norm()),constraint_gradient=float(constraint_direction.norm()),
            component_cosine=cosine(cost_direction,constraint_direction),
            consecutive_cosine=cosine(pre,self.history["previous"]) if self.history.get("previous") is not None else None,
            kl=float(movement.square().sum(1).mean()/(2*L.cfg.sigma**2)),
            action_mean_delta=movement.mean(0).tolist(),action_rms_per_dimension=movement.square().mean(0).sqrt().tolist(),
            postclip_head_gradient=groups,probe_flipped=int(np.count_nonzero(reference_layout!=next_layout)),
            probe_holding_before=footprint(env,reference_layout)*env.cost["holding_weight"],
            probe_holding_after=footprint(env,next_layout)*env.cost["holding_weight"])
        self.history["previous"]=pre.detach()
        if terminal and L.variant=="A":
            self.terminal_panel=dict(states=[(o,m) for o,m,*_ in self.states],
                                     finite=immediate,source_multiplier=multiplier)
        self.states.clear()
        return z

    def finish(self):
        if self.terminal_panel is not None:
            publish(self.job.folder/f"{self.phase}.panel.pt",self.terminal_panel)


def audit_initialization():
    plans={}
    for seed in SEEDS:
        models={arm:Learners(seed,arm) for arm in ARMS}
        identities={arm:x.identity() for arm,x in models.items()}
        require(len({v["actor_common"] for v in identities.values()})==1 and
                len({v["s_online"] for v in identities.values()})==1 and
                identities["B"]["critic"]==identities["C"]["critic"] and all(
                    i["s_target"]==i["s_online"] and all(not i[k] for k in
                    ("s_opt_entries","d_opt_entries","gate_opt_entries","replay_entries")) for i in identities.values()),
                "Independent cold starts and common model parts")
        plans[str(seed)]=identities
    return plans


def register():
    require(not (ROOT/"seal.json").exists() and not frozen.git("status","--porcelain","--untracked-files=no"),"Commit source before the physical seal")
    original=Path("research/DST_JOINT_DS")
    old=mature.read(original/"verification.json")
    require(old["completion"]["source"]==PRIOR,"Actual reconstructed reference source")
    protected=("comparison","configs","edge_d","edge_s","edge_joint/adaptive_physics.py",
        "edge_joint/deployment_constraint.py","research/DST_JOINT_DS",
        "research/DST_FEASIBLE_D","research/DST_CONSTRAINED","research/DST_COST_D","research/DST_CF_D",
        "research/DST_GRAPH_D","research/DST_DYNAMIC","research/EXP128")
    require(not frozen.git("diff",BASE,"HEAD","--name-only","--",*protected),"Protected source or data drift")
    p=mature.read(PROTOCOL)
    inputs={x.as_posix():mature.sha(x) for x in (PROTOCOL,RESOURCE,original/"verification.json",original/"manifest.json")}
    require(inputs[RESOURCE.as_posix()]==p["resource_table_sha"],"Original physical resource identity")
    cases=shared_cases()
    known=list(p["cases"])
    for doc in ("DST_CF_D","DST_COST_D","DST_CONSTRAINED","DST_FEASIBLE_D","DST_JOINT_DS"):
        prior=mature.read(Path("research")/doc/"verification.json")
        for s in prior.get("seal",prior)["cases"].values():
            old_train=s["train"]
            known+=s["eval"]+(old_train if isinstance(old_train,list) else [old_train])
    fresh=cases["train"]+cases["eval"]
    for key in (lambda c:c["lifecycle"]["plan_seed"],*(lambda c,k=k:c[k] for k in ("population","scene","decoder","traffic"))):
        require(len({key(c) for c in fresh})==len(fresh) and not {key(c) for c in fresh}&{key(c) for c in known},
                "Shared but historically independent demand identities")
    for c in fresh:
        world(c,p)
        for sub in ("plans","plan_identities"):
            x=ROOT/"external"/sub/f"{c['lifecycle']['plan_seed']}.json"
            inputs[x.as_posix()]=mature.sha(x)
    historical=mature.read(original/"manifest.json")
    probes=[]
    for seed in SEEDS:
        b=historical[str(seed)]["B"]
        for gs,demand in ((168,0),(504,1)):
            check=b["checkpoints"][str(gs)]
            archive=b["trajectories"][f"eval{gs}.{demand}"]
            for e in (check,archive):
                require(mature.sha(e["path"])==e["sha256"],"Frozen physical probe input identity")
                inputs[e["path"]]=e["sha256"]
            probes.append(dict(seed=seed,gs=gs,open_period=2,checkpoint=check,reference=archive))
    sources={x:mature.sha(x) for x in ("scripts/dst_stable_ds.py","scripts/dst_stable_probe.py",
        "scripts/dst_stable_ds_report.py","scripts/dst_joint_ds.py","edge_joint/graph_value.py",
        "edge_joint/graph_placement.py","edge_joint/adaptive_training.py","research/DST_STABLE_DS/PROTOCOL.md")}
    write(ROOT/"seal.json",dict(source=frozen.head(),source_files=sources,sources=sources,inputs=inputs,
        common_exogenous=True,cases=cases,init=audit_initialization(),probes=probes,budget=LIMIT,per_job=PER_JOB,
        diagnostic_budget=dict(prefix=4,direct=40),scale=asdict(SCALE),lambda_initial=INITIAL,dual_lr=DUAL_LR,
        time=mature.now().isoformat()))
    print("Sealed six cold-start workers, 4560 formal GS and 44 historical diagnostic GS",flush=True)


def worker(seed,arm):
    seal=mature.read(ROOT/"seal.json")
    require((ROOT/"started.json").exists() and seal["source"]==frozen.head() and seed in SEEDS and arm in ARMS,
            "Sealed worker identity")
    job=joint.Job(seed,arm,ROOT,PER_JOB,all_learn_s=True)
    try:
        p=mature.read(PROTOCOL)
        L=Learners(seed,arm)
        initial=L.identity()
        require(initial==seal["init"][str(seed)][arm],"Cold start identity")
        checkpoints,history={},{}
        def checkpoint(n):
            path=job.folder/f"GS{n}.pt"
            publish(path,L.state())
            checkpoints[str(n)]=dict(path=path.as_posix(),sha256=mature.sha(path),identity=L.identity())
        checkpoint(0)
        cases=seal["cases"]
        stop=None
        for i,c in enumerate(cases["train"]):
            phase=f"train{i}"
            stop=joint.rollout(job,c,p,L,phase,168*i,True,Design(job,phase,history))
            if stop:
                publish(job.folder/"stopped.pt",L.state())
                break
            if i in (0,2):checkpoint((i+1)*168)
        if not stop:
            require(L.d_updates==63 and L.s.updates==4032,"Actual complete D/S update counts")
        for n,entry in checkpoints.items():
            copy=Learners(seed,arm)
            copy.restore(torch.load(entry["path"],map_location="cpu",weights_only=False))
            require(copy.identity()==entry["identity"],"Restore own cold-start lineage")
            for i,c in enumerate(cases["eval"] if n=="504" else cases["eval"][:2]):
                phase=f"eval{n}.{i}"
                joint.rollout(job,c,p,copy,phase,int(n),False,Design(job,phase,{}))
            if n=="504":
                phase="random504.0"
                joint.rollout(job,cases["eval"][0]|dict(sample_policy=True),p,copy,phase,504,False,Design(job,phase,{}))
        write(job.folder/"done.json",dict(initial=initial,final=L.identity(),checkpoints=checkpoints,attempted=job.used,stop=stop))
    except Exception:
        write(job.folder/"failure.json",dict(attempted=job.used,traceback=traceback.format_exc()))
        raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("all","register","run","probe","report","worker"))
    parser.add_argument("seed",type=int,nargs="?")
    parser.add_argument("arm",nargs="?")
    args=parser.parse_args()
    torch.set_num_threads(1)
    if args.phase=="worker":
        worker(args.seed,args.arm)
        return
    with run_lock(ROOT):
        if args.phase in ("all","register"):register()
        if args.phase in ("all","probe"):
            from scripts.dst_stable_probe import diagnose
            diagnose()
        if args.phase in ("all","run"):joint.run(ROOT,"scripts.dst_stable_ds")
        if args.phase in ("all","run","report"):
            from scripts.dst_stable_ds_report import report
            report()


if __name__=="__main__":
    main()
