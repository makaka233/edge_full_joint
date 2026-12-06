"""Read-only AST-free report generation for the same-batch physical comparison."""
import shutil

import numpy as np
from scipy.stats import spearmanr

from scripts import dst_cf_d as run
from scripts import dst_graph_d_report as old


def use(rows,env):
    footprint=(env.cost["holding_weight"]*env.cost["resource_normalizer"]/env.N*
               (env.spec[:,None,:]/env.capacity[None,:,:]).sum(2))
    duration=np.zeros((28,32),int)
    used=np.zeros((28,32),int)
    for row in rows:
        active=run.matrix(row["active_matrix"])
        count=np.asarray(row["dispatch_counts_by_stage_node"])
        run.require(not count[~active].any(),"Uninstalled destination in ledger")
        duration+=active
        used+=count
    never=(duration>0)&(used==0)
    return dict(never_selected_stage_nodes=int(never.sum()),
                never_selected_holding=float(np.sum(footprint*duration*never)),stage_dispatch=used.sum(axis=1).tolist())


def mechanism_summary(data):
    samples=[x for x in data["samples"] if not x["no_op"] and x["hamming"]>0]
    rows=[]
    for x in samples:
        rows.append((x["online_advantage"],x["two_step_causal_delta"]))
    a,b=np.array(rows).T
    c=spearmanr(a,b).statistic
    return dict(n=len(rows),sign_matches=int(np.sum(np.sign(a)==np.sign(b))),
                spearman=float(c) if np.isfinite(c) else None)


def gradient_plots(seed,paired,folder):
    fig,axes=old.plt.subplots(3,1,figsize=(11,9),layout="constrained")
    names=("Original V","KEEP baseline")
    for i,key in enumerate(("original_advantage","keep_advantage")):
        gs=[z for row in paired for z in row[key]]
        axes[0].plot(range(1,len(gs)+1),gs,label=names[i],lw=.85,alpha=.9)
        var=[row[("original_variance","keep_variance")[i]] for row in paired]
        axes[1].plot(range(1,len(paired)+1),var,label=names[i],lw=1)
        grad=[row[("gradient_original","gradient_keep")[i]] for row in paired]
        axes[2].plot(range(1,len(paired)+1),grad,label=names[i],lw=1)
    axes[0].axvline(168.5,ls=":",color="#666")
    for ax in axes[1:]:
        ax.axvline(21.5,ls=":",color="#666")
        ax.set_xlabel("Optimizer block")
    axes[0].set_xlabel("Main training GS")
    for ax, label in zip(axes,("Same-sample advantage","Within-block variance","Preclip gradient norm"),strict=True):
        ax.set_ylabel(label)
        ax.grid(alpha=.2)
        ax.legend(loc="upper right")
    axes[-1].axhline(5.,ls="--",color="#555",lw=.8)
    fig.suptitle(f"Seed {seed} | B trajectories, identical samples and returns")
    old.save(fig,folder/f"{seed}-paired-gradients.png")


def report():
    seal,end,mechanism=(run.mature.read(run.ROOT/f"{x}.json") for x in ("seal","completion","mechanism"))
    run.require(end["attempted"]==run.FORMAL and end["completed"]==sum(run.FORMAL.values()) and not end["failed"],
                "Formal results incomplete")
    p=run.mature.read(run.PROTOCOL)
    output=run.ROOT/"publication"
    figs=output/"figures"
    figs.mkdir(parents=True,exist_ok=True)
    summary,manifest,raw,diag={}, {}, {}, {}
    old.run.ARMS="AB"  # The reused plotting entry is limited to this report process.
    for seed in run.SEEDS:
        sid=str(seed)
        summary[sid],manifest[sid],raw[sid]={},{},{}
        tokens={}
        initialized={}
        first={}
        for arm in run.ARMS:
            jobdir=run.ROOT/f"{seed}.{arm}"
            completed=run.mature.read(jobdir/"done.json")
            run.require(completed["updates"]==32,"Actual update count")
            initialized[arm]=completed["checkpoints"]["0"]["actor"]
            model=dict(train=[],eval={str(n):[] for n in (0,16,32)},updates=[],
                       smoke=run.mature.read(jobdir/"smoke.json"))
            curves={key:[] for key in old.TRAIN}
            eval_curves={}
            datafiles={}
            cf_stats=[]
            for phase in ("train0","train1",*(f"eval{n}.{i}" for n in (0,16,32) for i in (0,1))):
                path=jobdir/f"{phase}.json"
                z=run.mature.read(path)
                env=run.world(z["case"],p["candidate"])
                rows=z["rows"]
                scope=phase if phase.startswith("train") else "evaluation:"+phase[-1]
                run.require(tokens.setdefault(scope,z["all_requests_hash"])==z["all_requests_hash"]
                            and z["s_before"]==z["s_after"] and (z["training"] or z["d_before"]==z["d_after"]),
                            "Pair trajectory/frozen state identity")
                if phase=="train0":
                    first[arm]=[(r["active_matrix"],r["request_sha256"],r["d_latent"]) for r in rows[:8]]
                if phase.startswith("eval0"):
                    checksum=run.fp([z["metrics"][k] for k in old.METRICS])
                    run.require(tokens.setdefault(phase,checksum)==checksum,"Identical initial model differs in evaluation")
                m=old.extract(z)|use(rows,env)
                datafiles[phase]=dict(path=path.as_posix(),sha256=run.mature.sha(path))
                trace={k:[sum(r["active_replicas"]) if k=="replicas" else r[k] for r in rows] for k in old.TRAIN}
                if phase.startswith("train"):
                    model["train"].append(m)
                    model["updates"].extend(z["updates"])
                    for k in curves:
                        curves[k].extend(trace[k])
                    cf_stats.extend(dict(phase=phase,period=r["period"],**r["counterfactual"])
                                    for r in rows if "counterfactual" in r)
                else:
                    model["eval"][phase[4:].split(".")[0]].append(m)
                    eval_curves[phase]=trace
            run.require([u["update"] for u in model["updates"]]==list(range(1,33)),"D update ledger")
            summary[sid][arm]=model
            raw[sid][arm]=dict(train=curves,eval=eval_curves,counterfactual=cf_stats)
            manifest[sid][arm]=dict(results=datafiles,checkpoints=completed["checkpoints"],
                attempts=dict(path=(jobdir/"attempts.jsonl").as_posix(),sha256=run.mature.sha(jobdir/"attempts.jsonl")))
        run.require(initialized["A"]==initialized["B"] and first["A"]==first["B"], "First training batch diverged")
        paired=[u["paired_baseline_audit"] for u in summary[sid]["B"]["updates"]]
        cf=raw[sid]["B"]["counterfactual"]
        run.require(len(cf)==254,"B counterfactual count")
        diag[sid]=dict(paired=paired,original_mean_within_block_variance=float(np.mean([x["original_variance"] for x in paired])),
            keep_mean_within_block_variance=float(np.mean([x["keep_variance"] for x in paired])),
            lower_variance_updates=sum(x["keep_variance"]<x["original_variance"] for x in paired),
            original_clip=sum(x["gradient_original"]>5 for x in paired),keep_clip=sum(x["gradient_keep"]>5 for x in paired),
            clone_seconds=float(np.sum([x["copy_seconds"] for x in cf])),shadow_seconds=float(np.sum([x["step_seconds"] for x in cf])),
            clone_median_seconds=float(np.median([x["copy_seconds"] for x in cf])),
            shadow_median_seconds=float(np.median([x["step_seconds"] for x in cf])))
        old.plots(seed,raw[sid],summary[sid],figs)
        gradient_plots(seed,paired,figs)
    comparisons=old.promote(summary,"B","A",seal["thresholds"])
    association=mechanism_summary(mechanism)
    for name,value in dict(comparison=comparisons,metrics=summary,raw_series=raw,manifest=manifest,
                           diagnostics=diag,mechanism=mechanism|dict(association=association),
                           verification=dict(formal=end,seal=seal)).items():
        run.write(output/f"{name}.json",value)
    lines=["# Agent-D 同状态 KEEP 基线对照", "",
           f"执行提交 {seal['source_sha']}。正式推进 {end['completed']} GS，耗时 {end['seconds']:.1f} 秒。"
           f"其中主训练 {run.FORMAL['main']} GS，反事实 {run.FORMAL['counterfactual']} GS，评价 {run.FORMAL['evaluation']} GS。"
           f"另有 {mechanism['prefix']} GS 原状态前缀及 {mechanism['direct']} GS 同状态机制对照。"
           "每组每种子 32 次 D 更新。保持 EXP116 正式基准和冻结成熟 S，固定 2 小时部署。[协议及数学](PROTOCOL.md)","",
           "## 逐需求独立评价", "",
           "| 种子 | 组 | 更新 | 需求 | 累计 Reward | 完成 E2E (ms) | 惩罚 E2E (ms) | P95 (ms) | P99 (ms) | 持有费 | 总部署费 | 截尾／丢弃／严重 |",
           "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for seed,arms in summary.items():
        for arm,model in arms.items():
            for n,cases in model["eval"].items():
                for j,x in enumerate(cases):
                    lines.append(f"| {seed} | {arm} | {n} | {('增长','区域波动')[j]} | {x['reward_sum']:.3f} | "
                      +" | ".join(f"{x[k]*1000:.3f}" for k in ("task_e2e","task_penalized","p95","p99"))+
                      f" | {x['holding']:.4f} | {x['total']:.4f} | {x['censored']}／{x['dropped']}／{x['severe']} |")
    lines.extend(["","## 预登记门槛","",
        "| 种子 | B−A 惩罚 E2E (ms) | B−A P99 (ms) | 持有费降低 | 累计 Reward 差 | B 相对初始化 Reward 差 | 通过 |",
        "|---|---:|---:|---:|---:|---:|---|"])
    for seed,x in comparisons.items():
        a,b=(", ".join(f"{v:+.3f}" for v in x[k]) for k in ("e2e_delta_ms","p99_delta_ms"))
        lines.append(f"| {seed} | {a} | {b} | {x['holding_reduction_pct']:+.2f}% | {x['reward_delta']:+.3f} | "
                     f"{x['change_since_init_reward']:+.3f} | {'是' if x['pass_gate'] else '否'} |")
    lines.extend(["","## 原始曲线及机器证据",""])
    for seed in run.SEEDS:
        lines.append(f"- {seed} [主训练](figures/{seed}-training.png) · [冻结评价](figures/{seed}-evaluation.png) · "
                     f"[同批优势与梯度](figures/{seed}-paired-gradients.png)")
    lines.extend(["","[指标、持有成本、更新及梯度](metrics.json) · [同批诊断](diagnostics.json) · "
                  "[机制对照](mechanism.json) · [物理计费及封存](verification.json) · "
                  "[原始数据及检查点位置和 SHA256](manifest.json) · [原始曲线样本](raw_series.json)",""])
    (output/"AI_RESEARCH_REVIEW.md").write_text("\n".join(lines),encoding="utf8")
    shutil.copytree(output,run.DOC,dirs_exist_ok=True)
    print("Published A/B results and original plots",flush=True)
