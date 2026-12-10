"""Verify the paired checkpoint trajectories, write raw training data and plot training and holdouts."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean, median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .evaluation_fleet import jobs
from .timeline import timeline, contiguous_physical_segments


SEEDS = tuple(range(20261113, 20261118))
MEASURES = dict(mean_ms=("task_penalized",1000), p99_ms=("p99",1000), reward=("reward",1),
                holding=("holding",1), switching=("switch",1), cost=("total",1), changes=("changes",1),
                dropped=("dropped",1), censored=("censored",1), terminal=("terminal",1), severe=("severe",1))


def write_csv(path, rows):
    with path.open("w",encoding="utf-8",newline="") as out:
        writer=csv.DictWriter(out,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


def trajectory_rows(train, seeds, last, continuation=None):
    rows=[]
    for arm in ("native","location"):
        for seed in seeds:
            extra=(continuation/arm,) if continuation is not None else ()
            data=timeline(train/arm, seed, *extra)
            if [row["gs"] for row in data][:last] != list(range(1,last+1)):
                raise ValueError(f"Incomplete training trace: {arm}/{seed}")
            for row in data[:last]:
                rows.append(dict(arm=arm,seed=seed,**row))
    return rows


def checkpoint_rows(evals, train, seeds, checkpoints, cases, continuation=None):
    rows=[]
    signatures={}
    for arm,gs,seed,case in jobs(seeds,checkpoints,cases):
        path = evals/arm/str(seed)/str(gs)/case
        receipt=json.loads((path/"complete.json").read_bytes())
        v, reg=receipt["metrics"],receipt["registration"]
        source="location" if arm=="location_head_off" else arm
        suffix=Path(source)/"snapshots"/str(seed)/f"{gs}.json"
        snap_path=train/suffix
        if not snap_path.is_file() and continuation is not None:
            snap_path=continuation/suffix
        snap=json.loads(snap_path.read_bytes())
        if ((reg["seed"],reg["gs"],reg["case"],reg["periods"],reg["train"]) != (seed,gs,case,168,False)
                or reg["network_hashes"] != snap["hashes"] or reg["checkpoint_sha256"] != snap["checkpoint_sha256"]
                or receipt["final_head_sha256"] != reg["head_sha256"]
                or (arm=="location") != (reg["head_sha256"] is not None)):
            raise ValueError(f"Snapshot or policy mismatch: {path}")
        if arm=="location" and reg["head_sha256"] != snap["head_sha256"]:
            raise ValueError("Different learned location parameters")
        if case in signatures and signatures[case] != receipt["flow"]:
            raise ValueError("Unmatched per-request or per-window external arrivals")
        signatures[case]=receipt["flow"]
        if receipt["flow"][0]!=v["requests"]:
            raise ValueError("Request count mismatch")
        metrics={out:v[key]*scale for out,(key,scale) in MEASURES.items()}
        rawperiods=[json.loads(l) for l in (path/"periods.jsonl").read_bytes().splitlines()]
        if (len(rawperiods)!=168 or sum(r["requests"] for r in rawperiods)!=v["requests"]
                or abs(mean(r["reward_raw"] for r in rawperiods)-metrics["reward"])>1e-10):
            raise ValueError(f"Incomplete settlement: {path}")
        rows.append(dict(arm=arm,gs=gs,seed=seed,case=case,requests=v["requests"],**metrics,
                         head_changed_windows=receipt["different_proposals"],
                         altered_replicas_in_proposals=receipt["relocated_proposal_replicas"],
                         D_updates=snap["counts"]["D"],S_updates=snap["counts"]["S"],
                         T_updates=snap["counts"]["T"],location_updates=snap.get("position_updates",0)))
    for seed in seeds:
        for case in cases:
            pair=[json.loads((evals/arm/str(seed)/"0"/case/"complete.json").read_bytes()) for arm in ("native","location")]
            if (pair[0]["registration"]["signature"]!=pair[1]["registration"]["signature"]
                    or pair[1]["different_proposals"]!=0 or pair[0]["metrics"]!=pair[1]["metrics"]):
                raise ValueError(f"Arms did not start from the same effective policy: {seed}/{case}")
    return rows


def grouped(rows):
    groups={}
    for row in rows:
        groups.setdefault((row["arm"],row["gs"],row["case"]),[]).append(row)
    return {f"{arm}-{gs}-{case}":{key:mean(r[key] for r in values) for key in (*MEASURES,"requests","head_changed_windows")}
            for (arm,gs,case),values in groups.items()}


def head_pathways(evaluations, seeds, checkpoints, cases):
    rows=[]
    for gs in dict.fromkeys((368,checkpoints[-1])):
        if gs not in checkpoints:
            continue
        for case in cases:
            for seed in seeds:
                def periods(arm):
                    path=evaluations/arm/str(seed)/str(gs)/case/"periods.jsonl"
                    return [json.loads(line) for line in path.read_bytes().splitlines()]
                location,control=periods("location"),periods("location_head_off")
                if [r["period"] for r in location] != [r["period"] for r in control]:
                    raise ValueError("Timing control and deployment did not share a simulation clock")
                pairs=list(zip(location,control,strict=True))
                rows.append(dict(seed=seed,gs=gs,case=case,windows=len(pairs),
                                 different_candidate_windows=sum(a["candidate_matrix"]!=b["candidate_matrix"] for a,b in pairs),
                                 different_active_windows=sum(a["active_matrix"]!=b["active_matrix"] for a,b in pairs),
                                 different_timing_decisions=sum(a["action"]!=b["action"] for a,b in pairs),
                                 installs_location=sum(a["action"]!="KEEP" for a in location),
                                 installs_head_off=sum(b["action"]!="KEEP" for b in control)))
    return rows


def paired(rows,seeds,checkpoints,cases):
    index={(r["arm"],r["gs"],r["seed"],r["case"]):r for r in rows}
    comparisons=[]
    detail=[]
    for case in cases:
        for gs in checkpoints:
            trials=[]
            if gs:
                trials.append(("trained_vs_GS0","location",gs,"location",0))
                trials.append(("trained_vs_previous","location",gs,"location",checkpoints[checkpoints.index(gs)-1]))
            if ("native",gs,seeds[0],case) in index:
                trials.append(("same_budget_location_vs_native","location",gs,"native",gs))
            if gs in (368, checkpoints[-1]):
                trials.append(("within_checkpoint_location_vs_head_off","location",gs,"location_head_off",gs))
            for kind,arm,step,other,refstep in trials:
                batch=[]
                for seed in seeds:
                    x,y=index[arm,step,seed,case],index[other,refstep,seed,case]
                    vals={k:x[k]-y[k] for k in MEASURES}
                    batch.append(vals)
                    detail.append(dict(comparison=kind,case=case,gs=step,reference_gs=refstep,seed=seed,**vals))
                comparisons.append(dict(comparison=kind,case=case,gs=step,reference_gs=refstep,
                                        median_delta_mean_ms=median(r["mean_ms"] for r in batch),
                                        median_delta_reward=median(r["reward"] for r in batch),
                                        min_delta_mean_ms=min(r["mean_ms"] for r in batch),
                                        max_delta_mean_ms=max(r["mean_ms"] for r in batch),
                                        mean_wins=sum(r["mean_ms"]<0 for r in batch),
                                        reward_wins=sum(r["reward"]>0 for r in batch),
                                        **{k:mean(r[k] for r in batch) for k in MEASURES}))
    return comparisons,detail


def plot_physical(rows,seeds,output):
    colors={"native":"#737c87","location":"#006477"}
    fig,axes=plt.subplots(len(seeds),2,figsize=(13,2.2*len(seeds)),sharex=True,squeeze=False)
    for i,seed in enumerate(seeds):
        for j,(key,label) in enumerate((("raw_reward","Original reward"),("penalized_e2e_ms","Penalized E2E (ms)"))):
            ax=axes[i,j]
            for arm in colors:
                subset=[r for r in rows if r["seed"]==seed and r["arm"]==arm]
                # A GS index is a training-budget index, not proof of physical
                # continuity. Never draw a connecting line through a D/S reset
                # or through T periods separated by an independent episode.
                for index, segment in enumerate(contiguous_physical_segments(subset)):
                    ax.plot([r["gs"] for r in segment],[r[key] for r in segment],
                            color=colors[arm],lw=.8,alpha=.84,marker=".",ms=1.6,
                            label=arm if index==0 else None)
            ax.set_ylabel(label)
            ax.set_title(str(seed),loc="left",fontsize=9)
            ax.grid(True,alpha=.2)
    axes[0,0].legend(ncol=2,fontsize=8,loc="best")
    for ax in axes[-1]:ax.set_xlabel("Physical training window (GS)")
    fig.suptitle("Unsmoothed training observations; gaps mark separate physical trajectories")
    fig.tight_layout()
    fig.savefig(output/"raw_training.png",dpi=155)
    plt.close(fig)


def plot_frozen(rows,seeds,cases,checkpoints,output):
    for lower,name in ((0,"frozen_all"),(checkpoints[1],"frozen_after_handover")):
        fig,axes=plt.subplots(len(cases),3,figsize=(12,3.6*len(cases)),squeeze=False)
        for i,case in enumerate(cases):
            for j,(metric,label) in enumerate((("reward","Original reward"),("mean_ms","Mean E2E (ms)"),("p99_ms","P99 E2E (ms)"))):
                ax=axes[i,j]
                handles=[]
                for arm,color,style in (("location","#006477","-"),("native","#95521b","--")):
                    scores={}
                    for seed in seeds:
                        part=sorted((r for r in rows if r["case"]==case and r["arm"]==arm and r["seed"]==seed and r["gs"]>=lower),key=lambda r:r["gs"])
                        for r in part:scores.setdefault(r["gs"],[]).append(r[metric])
                        ax.plot([r["gs"] for r in part],[r[metric] for r in part],style,color=color,alpha=.22,lw=.7,marker=".",ms=2)
                    x=sorted(scores)
                    handle,=ax.plot(x,[mean(scores[k]) for k in x],style,marker="o",color=color,lw=1.6,label=arm)
                    handles.append(handle)
                if i==0 and j==0:ax.legend(handles=handles,loc="best",fontsize=8)
                ax.set_title(f"Population {case} — {label}",fontsize=10)
                ax.set_xlabel("Checkpoint (training GS)")
                ax.set_xticks([g for g in checkpoints if g>=lower]);ax.grid(True,alpha=.23)
        fig.suptitle("Frozen 168-window evaluation: individual seeds and equal-weight mean")
        fig.tight_layout()
        fig.savefig(output/f"{name}.png",dpi=155)
        plt.close(fig)


def main(args):
    out=args.output
    out.mkdir(parents=True,exist_ok=True)
    train=trajectory_rows(args.train,args.seeds,args.checkpoints[-1],args.continuation)
    rows=checkpoint_rows(args.evaluations,args.train,args.seeds,args.checkpoints,args.cases,args.continuation)
    comparisons,detail=paired(rows,args.seeds,args.checkpoints,args.cases)
    stability=[]
    for arm in ("location","native"):
        for seed in args.seeds:
            for first,last in [(1,368)]+([(369,args.checkpoints[-1])] if args.checkpoints[-1]>368 else []):
                records=[r for r in train if r["arm"]==arm and r["seed"]==seed and first<=r["gs"]<=last]
                stability.append(dict(arm=arm,seed=seed,first=first,last=last,physical_windows=len(records),
                                      minimum_raw_reward=min(r["raw_reward"] for r in records),
                                      mean_reward=mean(r["raw_reward"] for r in records),
                                      largest_period_mean_ms=max(r["penalized_e2e_ms"] for r in records),
                                      request_weighted_mean_ms=sum(r["penalized_e2e_ms"]*r["requests"] for r in records)/sum(r["requests"] for r in records),
                                      censored=sum(r["censored"] for r in records),dropped=sum(r["dropped"] for r in records),
                                      largest_boundary_backlog=max(r["backlog_out"] for r in records)))
    write_csv(out/"physical_training_safety.csv",stability)
    write_csv(out/"raw_training.csv",train)
    write_csv(out/"per_seed_checkpoint.csv",rows)
    write_csv(out/"paired_effects.csv",comparisons)
    write_csv(out/"paired_per_seed.csv",detail)
    write_csv(out/"head_pathways.csv",head_pathways(args.evaluations,args.seeds,args.checkpoints,args.cases))
    sensitivity=[]
    for c in args.cases:
        for gs in args.checkpoints:
            sub=[r for r in rows if r["arm"]=="location" and r["case"]==c and r["gs"]==gs]
            stable=[r for r in sub if r["seed"] not in (20261113,20261117)]
            deltas=[r for r in detail if r["case"]==c and r["gs"]==gs
                    and r["comparison"]=="trained_vs_GS0"]
            stable_deltas=[r for r in deltas if r["seed"] not in (20261113,20261117)]
            sensitivity.append(dict(case=c,gs=gs,median_mean_ms=median(r["mean_ms"] for r in sub),
                                    median_reward=median(r["reward"] for r in sub),
                                    median_p99_ms=median(r["p99_ms"] for r in sub),
                                    stable_start_seeds=len(stable),
                                    stable_start_mean_ms=mean(r["mean_ms"] for r in stable) if stable else None,
                                    stable_start_reward=mean(r["reward"] for r in stable) if stable else None,
                                    median_paired_delta_mean_ms=median(r["mean_ms"] for r in deltas) if deltas else 0,
                                    median_paired_delta_reward=median(r["reward"] for r in deltas) if deltas else 0,
                                    stable_paired_delta_mean_ms=mean(r["mean_ms"] for r in stable_deltas) if stable_deltas else 0,
                                    stable_paired_delta_reward=mean(r["reward"] for r in stable_deltas) if stable_deltas else 0))
    write_csv(out/"cold_start_sensitivity.csv",sensitivity)
    holdout=[]
    for c in args.cases:
        for gs in args.checkpoints[1:]:
            sub=[r for r in detail if r["case"]==c and r["gs"]==gs and r["comparison"]=="trained_vs_GS0"]
            for excluded in args.seeds:
                leave=[r for r in sub if r["seed"]!=excluded]
                if leave:
                    holdout.append(dict(case=c,gs=gs,excluded_seed=excluded,
                                        delta_mean_ms=mean(r["mean_ms"] for r in leave),
                                        delta_reward=mean(r["reward"] for r in leave)))
    if holdout:
        write_csv(out/"leave_one_seed_out.csv",holdout)
    (out/"summary.json").write_text(json.dumps(grouped(rows),indent=2)+"\n",encoding="utf-8")
    plot_physical(train,args.seeds,out)
    plot_frozen(rows,args.seeds,args.cases,args.checkpoints,out)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--train",type=Path,required=True)
    cli.add_argument("--evaluations",type=Path,required=True)
    cli.add_argument("--continuation",type=Path,help="Verified resumed training logs stored in a separate root")
    cli.add_argument("--output",type=Path,required=True)
    cli.add_argument("--seeds",type=int,nargs="+",default=SEEDS)
    cli.add_argument("--checkpoints",type=int,nargs="+",default=[0,96,192,368])
    cli.add_argument("--cases",nargs="+",default=["A","B"])
    main(cli.parse_args())
