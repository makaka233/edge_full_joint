"""Three fixed cost levels from eight restored physical states."""
from dataclasses import replace
import time

import numpy as np
import torch

from edge_joint.adaptive_storage import append
from scripts import dst_cost_d as run
from scripts.dst_cf_mechanism import FIELDS,SCORES


def mechanism():
    seal=run.mature.read(run.ROOT/"seal.json")
    run.verify_seal(seal)
    root=run.ROOT/"mechanism"
    root.mkdir(exist_ok=True)
    budget=root/"attempts.jsonl"
    run.require(not budget.exists(),"Prior diagnostic attempt")
    caps=seal["mechanism"]
    starts=dict(prefix=0,direct=0)
    ends=dict(prefix=0,direct=0)
    step_times=[]
    samples=[]
    p=run.mature.read(run.PROTOCOL)
    run.physics.ForkableMeasuredSimulator=run.graph.ExecutionFeedbackSimulator

    def step(kind,seed,anchor,level,env,sim,ctx,case,period,models,chosen,action,latent):
        run.require(starts[kind]<caps[kind],"Physics cap")
        starts[kind]+=1
        payload=dict(kind=kind,seed=seed,anchor=anchor,level=level,gs=period)
        append(budget,[payload|dict(event="start")])
        t=time.perf_counter()
        z=run.cf.window(env,sim,ctx,case,period,models,chosen,action,168,latent)
        wall=time.perf_counter()-t
        append(budget,[payload|dict(event="complete",seconds=wall)])
        ends[kind]+=1
        step_times.append(wall)
        return z

    for seed in run.SEEDS:
        aid=str(seed)
        source=run.mature.read(seal["reused"][aid]["A"]["results"]["train0"]["path"])
        case=source["case"]
        e=run.world(case,p["candidate"])
        s,_,cfg,_=run.graph.s_model(seed,p)
        branch_s=run.cf.deepcopy(s)
        identity=run.mature.digest(s.state_dict())
        _,g=run.graph.instantiate(seed,"C")
        cfg=replace(cfg,freeze_ds=True)
        copy=run.cf.CopyState()
        sim,c,prev,cohort=None,run.physics.context(),None,None
        registration=seal["anchors"][aid]
        anchors=registration["states"]
        for gs in range(1,registration["prefix"]+2):
            expected=source["rows"][gs-1]
            mu=torch.tensor(expected["d_mean"],dtype=torch.float32)
            latent=np.asarray(expected["d_latent"],dtype=np.float32)
            actual=run.cf.matrix(expected["active_matrix"])
            if sim is not None:
                e.old=sim.deployment.copy()
                e.w.t=(gs-1)*24
                sim.refresh_pressure()
            if str(gs) in anchors:
                opening=run.cf.physical_fingerprint(e,sim,c)
                original_actions=s.actions
                branches=[]
                fees=run.holding_components(e)
                for level in seal["levels"]:
                    shadow,q,x,prior,copy_time=copy.opening(e,sim,c,cohort)
                    run.require(run.cf.physical_fingerprint(shadow,q,x)==opening,"Complete start state")
                    chosen=run.cost_decode(cfg,shadow,"C",np.r_[latent,np.float32(level)],expected["decoder_seed"],
                                           ref=seal["h_ref"]).matrix
                    if level==0.:
                        run.require(np.array_equal(actual,chosen),"Same latent/decoder must reproduce archived placement")
                    q,row,rs=step("direct",seed,gs,level,shadow,q,x,case,gs,(cfg,branch_s,g),chosen,1,mu)
                    prior_score=dict(prev)
                    run.physics.settle(shadow,prior_score,prior)
                    rho,_,_=run.graph.release_credit(row,prior_score,False,cfg.gamma)
                    q,second,_=step("direct",seed,gs,level,shadow,q,x,case,gs+1,(cfg,branch_s,g),chosen,0,mu)
                    run.physics.settle(shadow,row,rs)
                    next_rho,_,_=run.graph.release_credit(second,row,False,cfg.gamma)
                    expected_fee=fees[chosen].sum(axis=0)
                    run.require(np.isclose(expected_fee.sum(),row["holding_cost"],rtol=1e-14),"Actual holding fee")
                    branch=dict(level=level,first=row,second=second,prior_score=prior_score,
                        two_window_causal=rho+cfg.gamma*next_rho,holding_ram=float(expected_fee[0]),
                        holding_ssd=float(expected_fee[1]),copy_seconds=copy_time,active=chosen)
                    if branches:
                        require_equal(branches[0],branch)
                    branches.append(branch)
                run.require(run.cf.physical_fingerprint(e,sim,c)==opening and s.actions==original_actions,
                            "Counterpart changed main state")
                base=branches[0]
                d=[]
                for z in branches:
                    a,b=base["first"],z["first"]
                    n0,n=int(base["active"].sum()),int(z["active"].sum())
                    avg0,avg=a["holding_cost"]/n0,b["holding_cost"]/n
                    d.append(dict(level=z["level"],replicas=n,holding=b["holding_cost"],ram=z["holding_ram"],
                        ssd=z["holding_ssd"],switch=b["switch_cost"],hamming=int(np.count_nonzero(base["active"]!=z["active"])),
                        added=int((z["active"]&~base["active"]).sum()),removed=int((base["active"]&~z["active"]).sum()),
                        holdings_quantity=(n-n0)*(avg0+avg)/2,holdings_placement_mix=(n+n0)*(avg-avg0)/2,
                        penalized_ms_diff=1000*(b["e2e_penalized"]-a["e2e_penalized"]),p99_ms_diff=1000*(b["p99"]-a["p99"]),
                        first_reward_diff=b["reward_raw"]-a["reward_raw"],
                        two_window_causal_diff=z["two_window_causal"]-base["two_window_causal"],
                        matched_count=abs(n-n0)<=max(seal["match"]["replica_min_abs"],seal["match"]["replica_rel"]*n0),
                        matched_cost=abs(b["holding_cost"]-a["holding_cost"])<=seal["match"]["holding_rel"]*a["holding_cost"]))
                for z in branches:
                    del z["active"]
                path=root/f"{seed}.gs{gs}.json"
                run.write(path,dict(seed=seed,gs=gs,opening=opening,branches=branches,deltas=d))
                samples.append(dict(seed=seed,gs=gs,motif=anchors[str(gs)],deltas=d,path=path.as_posix(),sha256=run.mature.sha(path)))
            if gs>registration["prefix"]:
                break
            sim,row,rs=step("prefix",seed,None,None,e,sim,c,case,gs,(cfg,s,g),actual,1,mu)
            run.require(all(row[k]==expected[k] for k in FIELDS),"Historical prefix state mismatch")
            if prev is not None:
                run.physics.settle(e,prev,cohort)
                run.require(all(prev[k]==source["rows"][gs-2][k] for k in SCORES),"Historical prefix score mismatch")
            prev,cohort=row,rs
        run.require(run.mature.digest(s.state_dict())==run.mature.digest(branch_s.state_dict())==identity,
                    "S changed during physical diagnostic")
    run.require(starts==ends==caps and len(samples)==8 and any(d["hamming"] for a in samples for d in a["deltas"]),
                "Incomplete mechanism verification")
    run.write(run.ROOT/"mechanism.json",dict(counts=ends,samples=samples,step_median_seconds=float(np.median(step_times)),
        attempt_log=budget.as_posix(),attempt_sha256=run.mature.sha(budget)))
    print(f"Physical mechanism passed: {ends}",flush=True)


def require_equal(base,branch):
    for slot in ("first","second"):
        run.require(base[slot]["arriving_users"]==branch[slot]["arriving_users"],"External requests not paired")
    if np.array_equal(base["active"],branch["active"]):
        run.require(all(base[slot][k]==branch[slot][k] for slot in ("first","second") for k in FIELDS),
                    "Same installed matrix produced different dynamics")
