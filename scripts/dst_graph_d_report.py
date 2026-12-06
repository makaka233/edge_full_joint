"""Read-only analysis and publication of the fixed-S graph-D experiment."""
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

from scripts import dst_graph_d as run


METRICS = ("reward_sum","reward","task_e2e","task_penalized","holding","switch","total","p95","p99",
           "censored","dropped","terminal","severe","cpu_peak","link_peak","requests","completed")
TRAIN = ("reward_raw","e2e_completed","e2e_penalized","holding_cost","replicas")
EVAL = ("reward","task_penalized","holding")
COLORS = dict(A="#245698",B="#b25622",C="#27734d")


def extract(z):
    m = {k:z["metrics"][k] for k in METRICS}
    rows=z["rows"]
    m.update(inference_ms=float(np.median([r["inference_seconds"]*1000 for r in rows])),
        decode_ms=float(np.median([r["decode_seconds"]*1000 for r in rows])),
        physical_ms=float(np.median([r["physical_seconds"]*1000 for r in rows])),
        cover_fallback=sum(r["coverage_fallback"] for r in rows),
        replica_mean=float(np.mean([sum(r["active_replicas"]) for r in rows])),
        dispatched=sum(sum(map(sum,r["dispatch_counts_by_stage_node"])) for r in rows),
        zero_selected_replica_gs=sum(sum(1 for k,n in np.argwhere(np.unpackbits(
            np.frombuffer(bytes.fromhex(r["active_matrix"]),dtype=np.uint8)).reshape(28,32)) if
            r["dispatch_counts_by_stage_node"][k][n]==0) for r in rows),
        phase=z["phase"],requests_hash=z["all_requests_hash"],causal_reward_error=z["causal_reward_error"],
        physical_work_error=max(r["conservation_error"] for r in rows),capacity_error=max(r["capacity_error"] for r in rows),
        frozen_s=z["s_before"]==z["s_after"], frozen_d=(z["d_before"]==z["d_after"]) if not z["training"] else None,
        seconds=z["seconds"])
    return m


def promote(summary,arm,reference,gates):
    verdict={}
    for seed in run.SEEDS:
        arms=summary[str(seed)]
        base,current=arms[reference]["eval"]["32"],arms[arm]["eval"]["32"]
        init=arms[arm]["eval"]["0"]
        delta_ms=[1000*(a["task_penalized"]-b["task_penalized"]) for a,b in zip(current,base)]
        p99=[1000*(a["p99"]-b["p99"]) for a,b in zip(current,base)]
        hold=100*(1-sum(m["holding"] for m in current)/sum(m["holding"] for m in base))
        reward=sum(m["reward_sum"] for m in current)-sum(m["reward_sum"] for m in base)
        learning=sum(m["reward_sum"] for m in current)-sum(m["reward_sum"] for m in init)
        safe=all(all(a[k]<=b[k] for k in ("censored","dropped","terminal","severe")) for a,b in zip(current,base))
        verdict[str(seed)]=dict(e2e_delta_ms=delta_ms,p99_delta_ms=p99,holding_reduction_pct=hold,reward_delta=reward,
            change_since_init_reward=learning, no_additional_failures=safe,
            pass_gate=max(delta_ms)<=gates["e2e_tolerance_ms"] and max(p99)<=gates["p99_tolerance_ms"] and
                      hold>=gates["holding_reduction_pct"] and reward>0 and learning>0 and safe)
    return verdict


def save(fig,path):
    fig.savefig(path,dpi=145)
    plt.close(fig)


def plots(seed,raw,metrics,folder):
    fig,axes=plt.subplots(5,1,figsize=(12,12),sharex=True,layout="constrained")
    labels=("Raw Reward","Completed E2E (ms)","Penalized E2E (ms)","RAM/SSD holding","Active replicas")
    for i,(ax,label,key) in enumerate(zip(axes,labels,TRAIN,strict=True)):
        for arm in run.ARMS:
            z=raw[arm]["train"]
            values=np.array(z[key],dtype=float)*(1000 if i in (1,2) else 1)
            ax.plot(range(1,169),values[:168],color=COLORS[arm],label=arm if i==0 else None,lw=.85)
            ax.plot(range(169,257),values[168:],color=COLORS[arm],lw=.85)
        ax.axvline(168.5,color="#555555",ls=":",lw=.9)
        ax.set_ylabel(label)
        ax.grid(alpha=.18)
    axes[0].legend(ncol=3)
    axes[-1].set_xlabel("Training GS")
    fig.suptitle(f"Seed {seed} | original training windows")
    save(fig,folder/f"{seed}-training.png")
    fig,axes=plt.subplots(3,2,figsize=(11,9),sharex=True,layout="constrained")
    for row,(key,label) in enumerate(zip(EVAL,("Raw mean Reward","Penalized E2E (ms)","RAM/SSD holding"),strict=True)):
        for j in range(2):
            ax=axes[row,j]
            for arm in run.ARMS:
                vals=[metrics[arm]["eval"][str(k)][j][key]*(1000 if row==1 else 1) for k in (0,16,32)]
                ax.plot([0,16,32],vals,color=COLORS[arm],marker="o",label=arm)
            ax.set_ylabel(label)
            ax.grid(alpha=.18)
            if row==0:
                ax.set_title(("Growth","Regional fluctuation")[j])
                ax.legend(ncol=3)
    for ax in axes[-1]:
        ax.set(xticks=[0,16,32],xlabel="Actual D optimizer steps")
    fig.suptitle(f"Seed {seed} | held-out physical evaluation")
    save(fig,folder/f"{seed}-evaluation.png")


def report():
    seal, completion=(run.mature.read(run.ROOT/f"{name}.json") for name in ("seal","completion"))
    run.require(completion["attempted"]==completion["completed"]==run.LIMIT and not completion["failed"],"Incomplete experiment")
    raw, summary, manifest={}, {}, {}
    staging=run.ROOT/"publication"
    figures=staging/"figures"
    figures.mkdir(parents=True,exist_ok=True)
    for seed in run.SEEDS:
        raw[str(seed)],summary[str(seed)],manifest[str(seed)]={},{},{}
        paired={}
        for arm in run.ARMS:
            folder=run.ROOT/f"{seed}.{arm}"
            done=run.mature.read(folder/"done.json")
            run.require(done["gs"]==run.PER_JOB and done["updates"]==32,"Job incomplete")
            records={"train":[],"eval":{str(n):[] for n in (0,16,32)}}
            timeline={k:[] for k in TRAIN}
            raw_eval={}
            updates=[]
            files={}
            for phase in ["train0","train1",*(f"eval{n}.{i}" for n in (0,16,32) for i in (0,1))]:
                path=folder/f"{phase}.json"
                z=run.mature.read(path)
                label=phase if phase.startswith("train") else "eval."+phase[-1]
                trace=z["all_requests_hash"]
                run.require(paired.setdefault(label,trace)==trace,"Exogenous history differs in paired arms/checkpoints")
                values=extract(z)
                files[phase]=dict(path=path.as_posix(),sha256=run.mature.sha(path))
                t={k:[(sum(r["active_replicas"]) if k=="replicas" else r[k]) for r in z["rows"]] for k in TRAIN}
                if phase.startswith("train"):
                    records["train"].append(values)
                    updates.extend(z["updates"])
                    for k in TRAIN:
                        timeline[k].extend(t[k])
                else:
                    records["eval"][phase[4:].split(".")[0]].append(values)
                    raw_eval[phase]=t
            run.require([x["update"] for x in updates]==list(range(1,33)),"Optimizer count")
            summary[str(seed)][arm]=records|dict(updates=updates,smoke=run.mature.read(folder/"smoke.json"))
            raw[str(seed)][arm]=dict(train=timeline,eval=raw_eval)
            manifest[str(seed)][arm]=dict(results=files,checkpoints=done["checkpoints"],
                attempt_path=(folder/"attempts.jsonl").as_posix(),attempt_sha256=run.mature.sha(folder/"attempts.jsonl"))
        plots(seed,raw[str(seed)],summary[str(seed)],figures)
    comparisons={f"{a}/{b}":promote(summary,a,b,seal["thresholds"]) for a,b in (("B","A"),("C","B"),("C","A"))}
    for key,val in dict(comparison=comparisons,metrics=summary,manifest=manifest,raw_series=raw,verification=dict(seal=seal,completion=completion)).items():
        run.write(staging/f"{key}.json",val)
    lines=["# Agent-D 图编码与秩 2 部署动作实测","",
           f"EXP116 为唯一正式基准。执行源提交 {seal['source_sha']}。新增 {completion['completed']} GS，墙钟 {completion['wall_seconds']:.1f} 秒。"
           "每组每种子真实更新 D 32 次。冻结对应 EXP115 成熟 last 的 S，固定 2 小时部署，T 不参与学习或控制。"
           "[协议、网络与推导](PROTOCOL.md)","",
           "## 独立评价","",
           "每行是一条 32 GS 外生轨迹。原始 Reward 为累计值，时延为请求计权的毫秒。两个种子分开。",
           "","| 种子 | 组 | D 更新 | 需求 | 原始 Reward | 完成 E2E | 惩罚 E2E | P95 | P99 | 持有费 | 总费用 | 截尾／丢弃／严重 |",
           "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for seed,models in summary.items():
        for arm,d in models.items():
            for n,case in d["eval"].items():
                for j,m in enumerate(case):
                    dn="增长" if j==0 else "区域波动"
                    lines.append(f"| {seed} | {arm} | {n} | {dn} | {m['reward_sum']:.3f} | "
                                 + " | ".join(f"{m[k]*1000:.3f}" for k in ("task_e2e","task_penalized","p95","p99"))
                                 + f" | {m['holding']:.4f} | {m['total']:.4f} | {m['censored']}／{m['dropped']}／{m['severe']} |")
    lines.extend(["","## 预登记门槛","","| 比较 | 种子 | 惩罚 E2E 差（ms） | P99 差（ms） | 持有费减少 | 累计 Reward 差 | 本组相对初始化 Reward 差 | 通过 |",
        "|---|---|---:|---:|---:|---:|---:|---|"])
    for label,vals in comparisons.items():
        for seed,v in vals.items():
            ea,p99=(", ".join(f"{x:+.3f}" for x in v[k]) for k in ("e2e_delta_ms","p99_delta_ms"))
            lines.append(f"| {label} | {seed} | {ea} | {p99} | {v['holding_reduction_pct']:+.2f}% | "
                         f"{v['reward_delta']:+.3f} | {v['change_since_init_reward']:+.3f} | {'是' if v['pass_gate'] else '否'} |")
    lines.extend(["","## 原始曲线与复核",""])
    for seed in run.SEEDS:
        lines.append(f"- {seed} 的 256 GS 原始训练曲线与逐条冻结评价。[训练](figures/{seed}-training.png) · [独立评价](figures/{seed}-evaluation.png)")
    lines.extend(["","[指标、更新时间和梯度](metrics.json) · [门槛明细](comparison.json) · [原始曲线数据](raw_series.json) · "
                  "[预算、检查和执行封存](verification.json) · [本地账本与检查点 SHA256](manifest.json)",""])
    (staging/"AI_RESEARCH_REVIEW.md").write_text("\n".join(lines),encoding="utf-8")
    shutil.copytree(staging,run.DOC,dirs_exist_ok=True)
    print("Generated fixed-S D architecture research report",flush=True)
