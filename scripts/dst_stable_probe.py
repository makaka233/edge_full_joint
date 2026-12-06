"""Frozen mean, full Gaussian, and low-rank Gaussian on restored physical openings."""
from types import SimpleNamespace

import numpy as np
import torch

from edge_d.world import stable_seed
from edge_joint.adaptive_storage import append
from edge_joint.graph_placement import preference
from scripts import dst_cf_d as cf,dst_graph_d as graph,dst_joint_ds as joint,dst_stable_ds as run


ARMS=("mean","full1","full2","rank1","rank2")


def arrays(matrix):
    return np.unpackbits(np.frombuffer(bytes.fromhex(matrix),dtype=np.uint8)).reshape(28,32).astype(bool)


@torch.no_grad()
def diagnose():
    seal=run.mature.read(run.ROOT/"seal.json")
    require=run.require
    require(seal["source"]==run.frozen.head(),"Historical diagnostic execution seal")
    path=run.ROOT/"probe_attempts.jsonl"
    require(not path.exists(),"Historical physical probes already attempted")
    protocol=run.mature.read(run.PROTOCOL)
    counts=dict(prefix=0,direct=0)
    samples=[]

    def step(kind,arm,item,env,sim,prev,case,period,L,placement,mu,context):
        require(counts[kind]<seal["diagnostic_budget"][kind],"Historical probe budget")
        counts[kind]+=1
        payload=dict(category=kind,arm=arm,seed=item["seed"],checkpoint=item["gs"],period=period,
                     tail=8 if period==case["slots"] else 0)
        append(path,[payload|dict(event="start")])
        result=joint.one_step(env,sim,prev,case,period,L,placement,mu,context,0.,False,0)
        append(path,[payload|dict(event="complete")])
        return result

    for item in seal["probes"]:
        seed=item["seed"]
        archive=run.mature.read(item["reference"]["path"])
        case=archive["case"]
        env=joint.world(case,protocol)
        L=joint.Learners(seed,"B")
        original=torch.load(item["checkpoint"]["path"],map_location="cpu",weights_only=False)
        L.d.load_state_dict(original["d"])
        L.s.load_state_dict(original["s"])
        L.gate.load_state_dict(original["gate"])
        L.gate.multiplier=original["dual"]
        frozen=L.identity()
        context=SimpleNamespace(arm="B",train=False)
        hist=archive["rows"]
        sim,previous,_=step("prefix","recovery",item,env,None,None,case,1,L,arrays(hist[0]["active_matrix"]),
                             torch.tensor(hist[0]["d_mean"]),context)
        for key in ("active_matrix","trace_sha256","cpu","wired","wireless","backlog_out"):
            require(previous[key]==hist[0][key],f"Historical physical prefix mismatch {key}")
        demand=env.w.node_demand()
        env.old=sim.deployment.copy()
        sim.refresh_pressure()
        counts_s=sim.dispatch_counts.copy()
        previous["dispatch_counts_by_stage_node"]=counts_s.tolist()
        cohort=list(sim.requests)
        opener=cf.physical_fingerprint(env,sim,{})
        mean=graph.mean(L.d,env,sim,previous)
        base=graph.decode(L.cfg,env,"C",mean.numpy(),case["decoder"]).matrix
        require(np.array_equal(base,arrays(hist[1]["active_matrix"])),"Exact archived mean deployment")
        frozen_cases=[]
        for arm in ARMS:
            key=stable_seed("DST_STABLE_DS.probe.v1",seed,item["gs"],arm)
            shock=np.random.default_rng(key).normal(size=212)
            if arm.startswith("rank"):shock[:92]=0.
            if arm=="mean":shock[:]=0.
            drawn,_=graph.draw(mean,shock,L.cfg.sigma)
            e,q,_,prior,_=cf.CopyState().opening(env,sim,{},cohort)
            require(cf.physical_fingerprint(e,q,{})==opener,"Forked physical state identity")
            chosen=graph.decode(L.cfg,e,"C",drawn.numpy(),case["decoder"]).matrix
            two=case|dict(slots=3)
            physical,first,_=step("direct",arm,item,e,q,demand,two,2,L,chosen,mean,context)
            current=physical.requests[len(prior):]
            recovered=dict(previous)
            joint.physics.settle(e,recovered,prior)
            require(all(recovered[k]==hist[0][k] for k in ("reward_raw","p99","censored","e2e_penalized"))
                    if arm=="mean" else True,"Mean recovered original scoring deadline")
            physical,second,_=step("direct",arm,item,e,physical,e.w.node_demand(),two,3,L,chosen,mean,context)
            joint.physics.settle(e,first,current)
            full=physical.requests[len(prior)+len(current):]
            joint.physics.settle(e,second,full)
            w=np.concatenate([first["penalized_delays"],second["penalized_delays"]])
            frozen_cases.append(dict(arm=arm,key=key,rows=[first,second],first92=drawn[:92].tolist(),
                full_latent=drawn.tolist(),hamming=int(np.count_nonzero(chosen!=base)),replicas=int(chosen.sum()),
                rank_residual_delta=float(np.linalg.norm(preference(drawn.numpy())-preference(mean.numpy()))),
                holding=first["holding_cost"]+second["holding_cost"],switch=first["switch_cost"],
                first_mean_penalized_ms=first["e2e_penalized"]*1000,
                paired_e2e_ms=float(w.mean()*1000),p99_ms=float(np.quantile(w,.99)*1000),
                cpu_peak=max(sum(x["work_pending"] for x in r["cpu"]) for r in (first,second)),
                link_peak=max(sum(x["work_pending"] for x in r["wired"]) for r in (first,second)),
                censored=first["censored"]+second["censored"]))
        require(cf.physical_fingerprint(env,sim,{})==opener and L.identity()==frozen,"No fork or model mutation")
        fingerprints=[[r["trace_sha256"] for r in x["rows"]] for x in frozen_cases]
        require(all(x==fingerprints[0] for x in fingerprints),"Paired request generation")
        out=run.ROOT/f"probe.{seed}.{item['gs']}.json"
        run.write(out,dict(seed=seed,gs=item["gs"],opening=opener,results=frozen_cases))
        samples.append(dict(seed=seed,gs=item["gs"],path=out.as_posix(),sha256=run.mature.sha(out),
                            metrics=[{k:v for k,v in x.items() if k not in ("rows","full_latent","first92")}
                                     for x in frozen_cases]))
    require(counts==seal["diagnostic_budget"],"Complete diagnostic physical budget")
    run.write(run.ROOT/"probe.json",dict(completed=counts,samples=samples))
    print("Historical same-state diagnostics complete: 40 direct GS, 4 verified prefix GS",flush=True)
