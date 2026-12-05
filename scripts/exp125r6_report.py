"""Reduce physical ledgers without smoothing, then publish final evidence."""
from collections import Counter
import gzip
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np

from scripts.exp125r6_parallel import ROOT, DOC, SEEDS, CHECKPOINTS, HARD_CAP, sha, read, write


def training_points(path):
    with path.open(encoding="utf8") as stream:
        for record in map(json.loads,stream):
            # Only the settled version of each period enters the curves. At
            # terminal both the penultimate and true terminal row are settled.
            for row in (record["previous_scored"],record["row"]):
                if row is None or "reward_raw" not in row:
                    continue
                yield point(row)


def point(row):
    out={k:row[k] for k in ("period","global_gs","reward_raw","e2e_completed","e2e_penalized",
        "p95","p99","censored","requests","completed","action","active_matrix","D_candidate_matrix",
        "active_replicas","holding_cost","switch_cost","backlog_out","world","D_version","S_version","T_version")}
    out.update(cpu_pending=sum(x["work_pending"] for x in row["cpu"]),
        wired_pending=sum(x["work_pending"] for x in row["wired"]),
        rho_CPU=row["D_capacity_audit"]["rho_with_committed"],Q_difference=row["q_macro"][1]-row["q_macro"][0],
        changed=row["old_matrix"]!=row["active_matrix"])
    return out


def lines(path):
    with path.open(encoding="utf8") as stream:
        return list(map(json.loads,stream))


def stage_counts(path):
    by_stage=Counter()
    legal=Counter()
    with gzip.open(path,"rt",encoding="utf8") as stream:
        for row in map(json.loads,stream):
            if row["action"] not in row["legal"]:
                raise ValueError("Illegal scheduling action")
            by_stage[(row["stage"],row["action"])]+=1
            legal[len(row["legal"])]+=1
    return dict(legal_counts=legal,stage_node=[[s,n,c] for (s,n),c in sorted(by_stage.items())])


PLOT_KEYS=("reward_raw","e2e_completed","e2e_penalized","p95","p99","cpu_pending","wired_pending",
           "censored","backlog_out","holding_cost","switch_cost","rho_CPU")
EVAL_KEYS=("reward_sum","task_e2e","task_penalized","p95","p99","censored","holding","switch")


def study(seed):
    root=ROOT/f"seed{seed}"
    train=list(training_points(root/"raw_steps/train.jsonl"))
    if [p["global_gs"] for p in train]!=list(range(1,5041)):
        raise ValueError(f"Missing or duplicated settled training periods for {seed}")
    evaluations={}
    fixed_identity=None
    for name in [*(f"gs{gs}" for gs in CHECKPOINTS),"test"]:
        data=read(root/"evaluation"/(name+".json"))
        if name!="test":
            fixed_identity=fixed_identity or data["request_identity"]
            assert data["request_identity"]==fixed_identity
        else:
            assert data["request_identity"]!=fixed_identity
        metrics=data["metrics"]
        raw=[point(r) for r in data["rows"]]
        evaluations[name]=dict(metrics=metrics,checkpoint_sha256=data["checkpoint_sha256"],
            request_identity=data["request_identity"],rows=raw,
            CPU_peak=max(x["cpu_pending"] for x in raw),link_peak=max(x["wired_pending"] for x in raw))
    done=read(root/"done.json")
    budget=done["budget"]
    assert budget["attempted"]==budget["completed"]==5390
    assert budget["D"]==budget["T"]==630
    intervals=[]
    last=None
    for row in train:
        if row["action"]=="BOOTSTRAP":
            last=row["global_gs"]
        elif row["changed"]:
            intervals.append(row["global_gs"]-last)
            last=row["global_gs"]
    models={p.name:dict(path=p.as_posix(),bytes=p.stat().st_size,sha256=sha(p))
            for p in sorted((root/"models").glob("*.pt"))}
    returns=dict(train=train,evaluations=evaluations,done=done,models=models,
        D_T_updates=lines(root/"updates/train.jsonl"),S_updates=lines(root/"s_updates/train.jsonl"),
        train_action_distribution=Counter(r["action"] for r in train),
        actual_redeployment_intervals_GS=intervals,scheduling=stage_counts(root/"stage_decisions/train.jsonl.gz"))
    return returns


def array(rows,key):
    return np.asarray([np.nan if x[key] is None else x[key] for x in rows],dtype=float)


def plots(results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    destination=DOC/"figures"
    destination.mkdir(exist_ok=True)
    for seed,data in results.items():
        x=range(1,5041)
        fig,axes=plt.subplots(4,3,sharex=True,figsize=(16,12))
        for ax,key in zip(axes.flat,PLOT_KEYS):
            ax.plot(x,array(data["train"],key),lw=.45)
            ax.set_ylabel(key)
        fig.suptitle(f"Seed {seed}: raw training decision periods")
        fig.supxlabel("Global training GS")
        fig.tight_layout()
        fig.savefig(destination/f"seed{seed}_raw.png",dpi=135)
        plt.close(fig)
    fig,axes=plt.subplots(4,2,sharex=True,figsize=(12,12))
    for ax,key in zip(axes.flat,EVAL_KEYS):
        values=np.asarray([[row["evaluations"][f"gs{gs}"]["metrics"].get(key) for gs in CHECKPOINTS]
                           for row in results.values()],dtype=float)
        for seed,v in zip(results,values):
            ax.plot(CHECKPOINTS,v,"o-",ms=2,lw=.7,alpha=.62,label=str(seed))
        ax.plot(CHECKPOINTS,np.nanmean(values,axis=0),"o-",lw=1.6,color="black",label="Mean")
        ax.set_ylabel(key)
    axes.flat[0].legend(ncol=3,fontsize=7)
    fig.supxlabel("Training GS at frozen evaluation")
    fig.tight_layout()
    fig.savefig(destination/"fixed_evaluation.png",dpi=150)
    plt.close(fig)


def aggregate(results):
    def summarize(values, maximize):
        valid={k:float(v) for k,v in values.items() if v is not None and np.isfinite(v)}
        if not valid:
            return dict(n=0,mean=None,sd=None,worst_seed=None,worst_value=None)
        choose=min if maximize else max
        worst=choose(valid,key=valid.get)
        return dict(n=len(valid),mean=float(np.mean(list(valid.values()))),
            sd=float(np.std(list(valid.values()),ddof=1)) if len(valid)>1 else None,
            worst_seed=worst,worst_value=valid[worst])
    return {name:{key:summarize({s:r["evaluations"][name]["metrics"].get(key) for s,r in results.items()},
                              key=="reward_sum") for key in EVAL_KEYS}
            for name in [*(f"gs{gs}" for gs in CHECKPOINTS),"test"]}


def aggregate_training(results):
    """No temporal smoothing. Each point is across seeds at the same global GS."""
    seeds=list(results)
    result={}
    for key in PLOT_KEYS:
        values=np.stack([array(results[s]["train"],key) for s in seeds])
        points=[]
        for gs,column in enumerate(values.T,1):
            keep=np.flatnonzero(np.isfinite(column))
            if not len(keep):
                points.append(dict(gs=gs,n=0,mean=None,sd=None,worst_seed=None,worst_value=None))
                continue
            sample=column[keep]
            worst=int(keep[np.argmin(sample) if key=="reward_raw" else np.argmax(sample)])
            points.append(dict(gs=gs,n=len(keep),mean=float(sample.mean()),
                sd=float(sample.std(ddof=1)) if len(keep)>1 else None,
                worst_seed=seeds[worst],worst_value=float(column[worst])))
        result[key]=points
    return result


def verify_history():
    manifest=Path("research/EXP125R5/evidence/summary.json")
    records=read(manifest)["model_and_raw_files"]
    for name,r in records.items():
        p=Path(name)
        if p.stat().st_size!=r["bytes"] or sha(p)!=r["sha256"]:
            raise ValueError(f"R5 artifact changed: {p}")
    return len(records)


def finish():
    results={seed:study(seed) for seed in SEEDS}
    assert sum(s["done"]["budget"]["attempted"] for s in results.values())==HARD_CAP
    evidence=DOC/"evidence"
    evidence.mkdir(exist_ok=True)
    plots(results)
    stats=aggregate(results)
    compact={seed:{k:v for k,v in r.items() if k not in ("train","D_T_updates","S_updates")}
             for seed,r in results.items()}
    for r in compact.values():
        r["evaluations"]={name:{k:v for k,v in e.items() if k!="rows"} for name,e in r["evaluations"].items()}
    write(evidence/"final_summary.json",dict(seeds=compact,across_seeds=stats,budget=HARD_CAP,
        historical_R5_files_verified=verify_history()))
    for seed,result in results.items():
        with gzip.open(evidence/f"seed{seed}_raw_series.json.gz","wt",encoding="utf8") as stream:
            # Raw stage ledgers and models are local, with SHA recorded separately.
            json.dump(result,stream,allow_nan=False)
    rows=["# EXP125R6 五种子联合训练","",
          "正式预算 26,950 GS 已完成。训练曲线保留逐 GS 原值，固定评价和最终测试分别记录。",
          "", "| 种子 | 固定评价 Reward 0→5040 | 完成 E2E ms 0→5040 | P99 ms 0→5040 | 截尾 0→5040 | 奖励最高检查点 |",
          "|---|---:|---:|---:|---:|---:|"]
    for seed,r in results.items():
        a=r["evaluations"]["gs0"]["metrics"]
        b=r["evaluations"]["gs5040"]["metrics"]
        def pair(key,scale=1):
            vals=[m.get(key) for m in (a,b)]
            return " → ".join("无" if v is None else f"{v*scale:.3f}" for v in vals)
        rows.append(f"| {seed} | {pair('reward_sum')} | {pair('task_e2e',1000)} | {pair('p99',1000)} | {pair('censored')} | {r['done']['best_fixed_evaluation_gs']} |")
    for seed,r in results.items():
        fixed=[r["evaluations"][f"gs{gs}"]["metrics"] for gs in CHECKPOINTS]
        early=max(e["reward_sum"] for e in fixed[:-1])
        final=fixed[-1]["reward_sum"]
        rows+=["",f"Seed {seed} 最终固定评价 Reward 较此前最高点变化 {final-early:.3f}。"
            f"D 裁剪 {sum(x['D_clipped'] for x in r['D_T_updates'])}/630，实际部署间隔和 S 合法节点分布见证据。"]
    rows+=["","是否具备稳定、可复现的长期收益，应结合中后期的五种子走势、最差种子和尾部风险。"
           "独立最终测试固定使用 GS5040。当前协议未执行八场景五方案对比，不能由相对初始化改善推出优于其他方案。",
           "", "best/last 及全部检查点保持在对应种子目录，包含模型身份与校验值。"]
    (DOC/"AI_RESEARCH_REVIEW.md").write_text("\n".join(rows)+"\n",encoding="utf8")
    with gzip.open(evidence/"cross_seed_training.json.gz","wt",encoding="utf8") as stream:
        json.dump(aggregate_training(results),stream,allow_nan=False)
    if subprocess.check_output(["git","branch","--show-current"],text=True).strip()!="research/exp125r6-five-seed-joint":
        raise RuntimeError("Refusing to publish to another branch")
    if subprocess.check_output(["git","diff","--cached","--name-only"],text=True).strip():
        raise RuntimeError("Preserve unrelated staged files")
    subprocess.run(["git","add","--",DOC.as_posix()],check=True)
    if subprocess.run(["git","diff","--cached","--quiet"]).returncode:
        subprocess.run(["git","commit","-m","EXP125R6: archive five-seed training and evaluation evidence"],check=True)
    subprocess.run(["git","push"],check=True)
