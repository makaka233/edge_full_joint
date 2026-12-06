"""Execute exactly the registered eight two-step comparisons and their prefixes."""
from dataclasses import replace
import time

import numpy as np
import torch

from edge_joint.adaptive_storage import append
from scripts import dst_cf_d as run


FIELDS=("active_matrix","arriving_users","holding_cost","switch_cost","cpu","wired","wireless",
        "s_dispatch_counts","backlog_in","backlog_out","events","s_decisions")
SCORES=("reward_raw","e2e_penalized","e2e_completed","p99","censored")


def mechanism():
    root=run.ROOT/"mechanism"
    root.mkdir(exist_ok=True)
    ledger=root/"attempts.jsonl"
    seal=run.mature.read(run.ROOT/"seal.json")
    run.require(not ledger.exists() and seal["source_sha"]==run.frozen.head(),"Mechanism already attempted or source changed")
    for p,h in (seal["inputs"]|seal["sources"]).items():
        run.require(run.mature.sha(p)==h,f"Mechanism identity drift {p}")
    run.physics.ForkableMeasuredSimulator=run.graph.ExecutionFeedbackSimulator
    p=run.mature.read(run.PROTOCOL)
    done=dict(direct=0,prefix=0)
    spent=dict(direct=0,prefix=0)
    measurements, all_steps, all_copies=[],[],[]
    carried=seal["carried_mechanism_failure"]

    def tick(kind,seed,anchor,arm,period,*model_args):
        cap=seal["prefix_gs"] if kind=="prefix" else seal["direct_gs"]
        run.require(spent[kind]<cap,"Mechanism budget")
        spent[kind]+=1
        stamp=dict(kind=kind,seed=seed,anchor=anchor,arm=arm,gs=period)
        append(ledger,[stamp|dict(event="start")])
        t=time.perf_counter()
        value=run.window(*model_args[:4],period,*model_args[4:])
        secs=time.perf_counter()-t
        append(ledger,[stamp|dict(event="complete",seconds=secs)])
        done[kind]+=1
        all_steps.append(secs)
        return value

    for seed in run.SEEDS:
        record=run.mature.read(run.reference_file(seed))
        case=record["case"]
        e=run.world(case,p["candidate"])
        scheduler,_,cfg,_=run.graph.s_model(seed,p)
        s_cf=run.deepcopy(scheduler)
        s_action_before=scheduler.actions
        s_before=run.mature.digest(scheduler.state_dict())
        _,gate=run.graph.instantiate(seed,"C")
        primary=(replace(cfg,freeze_ds=True),scheduler,gate)
        shadow=(primary[0],s_cf,gate)
        limited=seal["mechanism"][str(seed)]
        anchors={int(k):v for k,v in limited["anchors"].items()}
        copier=run.CopyState()
        sim,ctx,prev,cohort=None,run.physics.context(),None,None
        for period in range(1,limited["prefix_gs"]+2):
            expected=record["rows"][period-1]
            latent=torch.tensor(expected["d_mean"],dtype=torch.float32)
            action_matrix=run.matrix(expected["active_matrix"])
            if sim is not None:
                e.w.t=(period-1)*24
                e.old=sim.deployment.copy()
                sim.refresh_pressure()
            if period in anchors and (seed,period)!=(carried["seed"],carried["gs"]):
                model_before=run.mature.digest(gate.state_dict())
                before=run.physical_fingerprint(e,sim,ctx)
                with torch.no_grad():
                    probe_value=float(gate(run.graph.at.macro_state(e,sim,e.w.node_demand(),
                                                                    ctx["previous"],period-1,168))[1])
                run.require(np.isfinite(probe_value),"Predecision diagnostic scale")
                s_mark=scheduler.actions
                no_effect=anchors[period]=="steady"
                branches={}
                for label,action in (("KEEP",0),("REDEPLOY",1)):
                    cf,q,c,prior,copy_time=copier.opening(e,sim,ctx,cohort)
                    all_copies.append(copy_time)
                    run.require(run.physical_fingerprint(cf,q,c)==before,"Restored complete decision not identical")
                    opening=q.deployment.copy()
                    selected=opening if no_effect or not action else action_matrix
                    scored_prev=dict(prev)
                    original_demand=cf.w.node_demand()
                    q,row,requests=tick("direct",seed,period,label,period,cf,q,c,case,
                                        shadow,selected,action,168,torch.zeros(212))
                    run.physics.settle(cf,scored_prev,prior)
                    rho,_,_=run.graph.release_credit(row,scored_prev,False,cfg.gamma)
                    with torch.no_grad():
                        v=float(gate(run.graph.at.macro_state(cf,q,cf.w.node_demand(),original_demand,period,168))[1])
                    q,next_row,_=tick("direct",seed,period,label,period+1,cf,q,c,case,shadow,
                                      q.deployment.copy(),0,168,torch.zeros(212))
                    run.physics.settle(cf,row,requests)
                    rho_next,_,_=run.graph.release_credit(next_row,row,False,cfg.gamma)
                    branches[label]=dict(opening=before,copy_seconds=copy_time,previous=scored_prev,row=row,next_row=next_row,
                        release=rho,next_release=rho_next,two_step=rho+cfg.gamma*rho_next,reference_value=rho+cfg.gamma*v,
                        hamming=int(np.count_nonzero(q.deployment!=opening)),
                        first_cpu_pending=sum(r["work_pending"] for r in row["cpu"]),
                        first_link_pending=sum(r["work_pending"] for r in row["wired"]))
                k,n=branches["KEEP"],branches["REDEPLOY"]
                run.require(all(k[f]["arriving_users"]==n[f]["arriving_users"] for f in ("row","next_row")),
                            "Mechanism shared requests")
                run.require(run.physical_fingerprint(e,sim,ctx)==before and scheduler.actions==s_mark and
                            run.mature.digest(gate.state_dict())==model_before,"Branch changed main queue, S or critic")
                if no_effect:
                    run.require(all(k[label][field]==n[label][field] for label in ("row","next_row") for field in FIELDS)
                                and all(k[label][field]==n[label][field] for label in ("row","previous") for field in SCORES)
                                and k["reference_value"]==n["reference_value"],"Same-layout branch diverged")
                elif n["hamming"]==0:
                    run.require(k["two_step"]==n["two_step"],"Identical historical candidate differs")
                # The value used by KEEP never accepts a candidate or an actor object.
                physical_delta=(n["two_step"]-k["two_step"])
                metrics=dict(seed=seed,gs=period,motif=anchors[period],no_op=no_effect,hamming=n["hamming"],
                    online_advantage=expected["d_credit"]["actor_advantage"],
                    two_step_causal_delta=physical_delta,one_step_causal_delta=n["release"]-k["release"],
                    scored_cohort_reward_delta=n["row"]["reward_raw"]-k["row"]["reward_raw"],
                    penalized_e2e_delta_ms=1000*(n["row"]["e2e_penalized"]-k["row"]["e2e_penalized"]),
                    holding_delta=n["row"]["holding_cost"]-k["row"]["holding_cost"],
                    switch_delta=n["row"]["switch_cost"]-k["row"]["switch_cost"],
                    cpu_pending_delta=n["first_cpu_pending"]-k["first_cpu_pending"],
                    wired_pending_delta=n["first_link_pending"]-k["first_link_pending"],
                    keep_one_step_bootstrap=k["reference_value"],
                    initialized_critic_predecision_value=probe_value,
                    original_cpu_load=expected["offered_cpu_load"])
                path=root/f"{seed}.gs{period}.json"
                run.write(path,dict(metrics=metrics,branches=branches))
                measurements.append(metrics|dict(path=path.as_posix(),sha256=run.mature.sha(path)))
            if period>limited["prefix_gs"]:
                break
            sim,row,request=tick("prefix",seed,None,"ARCHIVED",period,e,sim,ctx,case,primary,
                                 action_matrix,1,168,latent)
            run.require(all(row[key]==expected[key] for key in FIELDS),"Prefix did not recreate archived actual physics")
            if prev is not None:
                run.physics.settle(e,prev,cohort)
                archived_prev=record["rows"][period-2]
                run.require(all(prev[key]==archived_prev[key] for key in SCORES),"Prefix scored requests differ from archive")
            prev,cohort=row,request
        scheduler.actions=s_action_before
        run.require(run.mature.digest(scheduler.state_dict())==run.mature.digest(s_cf.state_dict())==s_before,
                    "Mechanism scheduler changed")
    effective=[x for x in measurements if not x["no_op"] and x["hamming"]>0]
    run.require(done==spent==dict(direct=28,prefix=seal["prefix_gs"]) and len(measurements)==7 and
                any(x["penalized_e2e_delta_ms"]!=0 for x in effective),"Mechanism comparison incomplete")
    run.write(run.ROOT/"mechanism.json",dict(passed=True,direct=done["direct"]+4,prefix=done["prefix"]+1,
        quantified_direct=done["direct"],quantified_anchors=len(measurements),exhausted_anchor=carried,samples=measurements,
        measured=dict(step_median=float(np.median(all_steps)),copy_median=float(np.median(all_copies)),
                      step_max=max(all_steps),copy_max=max(all_copies)),
        ledger=ledger.as_posix(),ledger_sha256=run.mature.sha(ledger)))
    print(f"Mechanism verified: {done}, {len(effective)} changed layouts",flush=True)
