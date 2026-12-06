"""Summarize matched D64 continuations without changing the physical outputs."""
from collections import deque
from pathlib import Path
import shutil

import numpy as np

from edge_joint.deployment_constraint import CostDelayScale
from scripts import dst_cost_report as cost, dst_feasible_d as run, dst_graph_d_report as plot


def result(path,scale,protocol,history=None):
    data=run.mature.read(path)
    env=run.world(data["case"],protocol["candidate"])
    m,series=cost.dimensions(env,data)
    rows=data["rows"]
    p,n=np.asarray([scale.totals(r) for r in rows]).T
    residual=(p-scale.target*n)/(scale.target*scale.requests)
    m.update(request_weighted_ms=1000*float(p.sum()/n.sum()),target=bool(residual.sum()<=0.),
             holding_unused_pct=100*m["never_selected_holding"]/m["holding"])
    run.require(np.isclose(p.sum()/n.sum(),m["task_penalized"]) and m["frozen_s"] and
                (data["training"] or m["frozen_d"]),"Request-weighted or frozen evaluation audit")
    series["physical_g"]=residual.tolist()
    series["switch_after_install"]=[r["switch_cost"] if r["action"]!="BOOTSTRAP" else 0. for r in rows]
    series["cpu_pending"]=[sum(x["work_pending"] for x in r["cpu"]) for r in rows]
    series["link_pending"]=[sum(x["work_pending"] for x in r["wired"]) for r in rows]
    if data["training"]:
        x=[r["constraint"] for r in rows]
        cohort=[u for r in x for u in r["released"]]
        gamma=.99
        causal=np.array([r["causal_g"] for r in x])
        run.require([r["period"] for r in cohort]==list(range(1,169)) and
                    abs((gamma**np.arange(len(rows)))@(causal-residual))<1e-10,"Causal cohort reconciliation")
        series.update(utility=[r["utility"] for r in x],multiplier=[r["lambda_used"] for r in x],
                      causal_g=causal.tolist())
        if history is not None:
            window=deque(history,maxlen=32)
            for i,r in enumerate(x):
                if i%8==0:
                    mean=sum(q["penalty_seconds"] for q in window)/sum(q["requests"] for q in window)
                    expected="cost" if mean<=scale.target else "constraint"
                run.require(r["actual_actor_mode"]==expected and
                            np.isclose(r["mode_evidence"]["mean"],mean),"Mode is based on pre-block data")
                window.extend(r["released"])
            observed=np.asarray([[r["c"],r["causal_g"]] for r in x])
            realized=np.empty_like(observed)
            v=np.zeros(2)
            for i in range(len(observed)-1,-1,-1):
                v=observed[i]+gamma*v
                realized[i]=v
            series.update(mode=[int(r["actual_actor_mode"]=="cost") for r in x],
                          window_ms=[1000*r["mode_evidence"]["mean"] for r in x],
                          hindsight_return=realized.tolist())
            for key in ("predictions","targets","advantages"):
                series[key]=[v for b in data["updates"] for v in b["components"][key]]
    return m,series,data


def verdict(models,gates):
    b=models["B"]["eval"]
    comps={}
    for arm in ("D64","A"):
        other=models[arm]["eval"]
        delta=[cost.differences(x,y) for x,y in zip(other,b,strict=True)]
        comps[arm]=dict(delta=delta,cost_reduction_pct=100*(1-sum(x["total"] for x in b)/sum(x["total"] for x in other)),
                       p99_ok=all(x["p99_ms"]<=gates["p99_increase_ms"] for x in delta),
                       reliability_ok=all(all(x[k]<=0 for k in ("censored","dropped","terminal","severe")) for x in delta))
    a,origin=comps["A"],comps["D64"]
    return dict(comparisons=comps,target=[r["target"] for r in b],
                lowers_cost_vs_start=origin["cost_reduction_pct"]>0.,
                passed=all(r["target"] for r in b) and a["cost_reduction_pct"]>=gates["cost_reduction_pct"]
                       and a["p99_ok"] and a["reliability_ok"] and origin["reliability_ok"])


def mechanism(traces,model):
    b=traces["B"]["train"]
    values=np.asarray(b["predictions"])
    realized=np.asarray(b["hindsight_return"])
    blocks=model["B"]["updates"]
    return dict(
        hindsight_scale="realized discounted causal component returns through the original terminal",
        mean_prediction=values.mean(0).tolist(),mean_realized=realized.mean(0).tolist(),
        hindsight_mae=np.abs(values-realized).mean(0).tolist(),
        negative_cost_prediction_gs=int(np.count_nonzero(values[:,0]<0)),
        window_ms=[float(min(b["window_ms"])),float(max(b["window_ms"]))],
        cost_blocks=sum(z["constraint"]["mode_used"]["mode"]=="cost" for z in blocks),
        first_last_32_holding=[float(np.mean(b["holding_cost"][:32])),float(np.mean(b["holding_cost"][-32:]))],
        median_component_gradient_cosine=float(np.median([z["components"]["gradient_cosine"] for z in blocks])),
        clipped={a:sum(z["d_gradient"]>5. for z in model[a]["updates"]) for a in ("A","B")},
        median_update_seconds={a:float(np.median([z["update_wall_seconds"] for z in model[a]["updates"]])) for a in ("A","B")},
        final_lambda={a:model[a]["updates"][-1]["constraint"]["lambda_after"] for a in ("A","B")})


def charts(seed,values,summary,folder):
    panels=(("reward_raw","Raw Reward"),("utility","Actual causal training utility"),
            ("e2e_completed","Completed E2E (ms)"),("e2e_penalized","Penalized E2E (ms)"),
            ("holding_cost","Holding cost"),("switch_after_install","Later switching cost"),
            ("replicas","Active replicas"),("mode","B mode (0 delay, 1 cost)"),
            ("multiplier","Multiplier (diagnostic only for B)"),("physical_g","Scored constraint residual"))
    fig,axes=plot.plt.subplots(len(panels),1,sharex=True,figsize=(12,18),layout="constrained")
    for ax,(key,label) in zip(axes,panels,strict=True):
        for arm in ("A","B"):
            t=values[arm]["train"]
            if key in t:
                ax.plot(range(1,169),np.asarray(t[key])*(1000 if key.startswith("e2e") else 1),
                        lw=.85,color=plot.COLORS[arm],label=arm,drawstyle="steps-post" if key=="mode" else "default")
        ax.set_ylabel(label)
        ax.grid(alpha=.2)
        if key=="e2e_penalized": ax.axhline(400.,color="#555",lw=.8,ls="--")
    axes[0].legend()
    axes[-1].set_xlabel("Continuation GS")
    fig.suptitle(f"{seed} | 168 GS continued training (D64 to D85)")
    plot.save(fig,folder/f"{seed}-training.png")

    fig,axes=plot.plt.subplots(3,1,figsize=(11,8),layout="constrained")
    b=values["B"]["train"]
    for i,label in enumerate(("Cost","Delay residual")):
        axes[0].plot(range(1,169),np.asarray(b["advantages"])[:,i],lw=.75,label=label)
        axes[1].plot(range(1,22),[x["components"]["gradient_norms"][i] for x in summary["B"]["updates"]],label=label)
    axes[2].plot(range(1,169),b["window_ms"],color=plot.COLORS["B"],drawstyle="steps-post")
    axes[2].axhline(400.,color="#555",ls="--",lw=.8)
    for ax,label in zip(axes,("B pre-update advantage","B gradient norm before clip","B pre-block E2E (ms)"),strict=True):
        ax.set_ylabel(label)
        ax.grid(alpha=.2)
    axes[0].legend()
    axes[1].legend()
    axes[1].set_xlabel("Continuation optimizer update")
    axes[2].set_xlabel("Continuation GS")
    plot.save(fig,folder/f"{seed}-components.png")

    fig,axes=plot.plt.subplots(4,2,figsize=(9,10),layout="constrained")
    for j,name in enumerate(("Growth","Decline")):
        for i,(key,label) in enumerate((("reward_sum","Original Reward"),("task_penalized","Penalized E2E (ms)"),
                                       ("p99","P99 (ms)"),("total","Total deployment cost"))):
            ax=axes[i,j]
            order=("D64","A","B")
            ax.bar(order,[summary[a]["eval"][j][key]*(1000 if i in (1,2) else 1) for a in order],
                   color=["#777777",plot.COLORS["A"],plot.COLORS["B"]])
            ax.set_ylabel(label)
            ax.grid(axis="y",alpha=.2)
            if i==0: ax.set_title(name)
            if i==1: ax.axhline(400.,color="#555",ls="--")
    plot.save(fig,folder/f"{seed}-evaluation.png")

    fig,axes=plot.plt.subplots(3,1,sharex=True,figsize=(12,8),layout="constrained")
    for ax,(key,label) in zip(axes,(("reward_raw","Raw Reward"),("e2e_penalized","Penalized E2E (ms)"),
                                   ("holding_cost","Holding cost")),strict=True):
        start=1
        scale=1000 if key.startswith("e2e") else 1
        for data in values["history"]:
            vals=scale*np.asarray(data[key])
            ax.plot(range(start,start+len(vals)),vals,color="#666666",lw=.75,label="Shared history" if start==1 else None)
            start+=len(vals)
        for arm in ("A","B"):
            ax.plot(range(513,681),scale*np.asarray(values[arm]["train"][key]),color=plot.COLORS[arm],lw=.8,label=arm)
        for boundary in (168.5,336.5,504.5,512.5):
            ax.axvline(boundary,color="#555",ls="--" if boundary==512.5 else ":",lw=.8)
        ax.set_ylabel(label)
        ax.grid(alpha=.2)
    axes[0].legend()
    axes[-1].set_xlabel("Historical and continued training GS")
    fig.suptitle(f"{seed} | actual D64 lineage, phase change at GS 513")
    plot.save(fig,folder/f"{seed}-lineage.png")


def report():
    seal,end,smoke=(run.mature.read(run.ROOT/f"{s}.json") for s in ("seal","completion","proceed"))
    run.require(end["completed"]==run.LIMIT and end["attempted"]=={"train":672,"eval":384} and not end["failures"],
                "Physical budget or results incomplete")
    scale=CostDelayScale(**seal["scale"])
    p=run.mature.read(run.old.PROTOCOL)
    output=run.ROOT/"publication"
    folder=output/"figures"
    folder.mkdir(parents=True,exist_ok=True)
    summary,series,manifest,scores,diagnostics={},{},{},{},{}
    for seed in run.SEEDS:
        sid=str(seed)
        model={"D64":{"eval":[]}}
        traces={"history":[],"D64":{"eval":[]}}
        paired={}
        files=dict(history=seal["history"][sid],D64=seal["models"][sid]["checkpoint"],arms={})
        for entry in seal["history"][sid]:
            historical=run.mature.read(entry["path"])
            traces["history"].append({k:[r[k] for r in historical["rows"]]
                                      for k in ("reward_raw","e2e_penalized","holding_cost")})
        for arm in run.ARMS:
            job=run.ROOT/f"{seed}.{arm}"
            done=run.mature.read(job/"done.json")
            manifest_arm=dict(checkpoint=done["checkpoint"],attempts=cost.entry(job/"attempts.jsonl"),results={})
            files["arms"][arm]=manifest_arm
            model[arm]=dict(eval=[])
            traces[arm]=dict(eval=[])
            entries=[("train.continue",arm),*( (f"eval85.{i}",arm) for i in range(2))]
            if arm=="A": entries.extend((f"eval64.{i}","D64") for i in range(2))
            for file,model_key in entries:
                path=job/f"{file}.json"
                m,z,d=result(path,scale,p,seal["recent"][sid] if file.startswith("train") and arm=="B" else None)
                identity="train" if d["training"] else "holdout"+file[-1]
                run.require(paired.setdefault(identity,d["all_requests_hash"])==d["all_requests_hash"],"Paired request history")
                manifest_arm["results"][file]=cost.entry(path)
                if d["training"]:
                    run.require([u["update"] for u in d["updates"]]==list(range(65,86))
                                and d["d_before"]==seal["models"][sid]["checkpoint"]["actor"]
                                and d["d_after"]==done["actor"],"Continued optimizer lineage")
                    model[arm].update(train=m,updates=d["updates"])
                    traces[arm]["train"]=z
                else:
                    model[model_key]["eval"].append(m)
                    traces[model_key]["eval"].append(z)
        scores[sid]=verdict(model,seal["gates"])
        diagnostics[sid]=mechanism(traces,model)
        summary[sid],series[sid],manifest[sid]=model,traces,files
        charts(seed,traces,model,folder)
    for k,v in dict(metrics=summary,raw_series=series,comparison=scores,manifest=manifest,diagnostics=diagnostics,
                    verification=dict(seal=seal,completion=end,smoke=smoke)).items():
        run.write(output/f"{k}.json",v)
    review(output,seal,end,summary,scores)
    handoff=run.DOC/"AI_RESEARCH_REVIEW.md"
    shutil.copytree(output,run.DOC,dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns(handoff.name) if handoff.exists() else None)
    print("Published research/DST_FEASIBLE_D/AI_RESEARCH_REVIEW.md",flush=True)


def review(output,seal,end,summary,scores):
    lines=["# 可行性优先的部署费用继续训练","",
        f"执行提交 `{seal['source']}`。两个种子各自从同一个 D64 Actor 和 Adam 状态继续训练，"
        f"每组更新 21 次。完成 {end['completed']:,} GS，耗时 {end['seconds']:.1f} 秒，"
        f"原尾窗 {end['tail_seconds']} 秒。S 冻结，部署时机固定。EXP116 仍为正式基准。",
        "A 恢复原混合基线与乘子。B 分离费用及约束价值，并在每块开始前按最近已结算请求决定优化目标。"
        " [数学与预登记](PROTOCOL.md)","",
        "## 冻结评价","",
        "| 种子 | 模型 | 需求 | 原始 Reward | 完成 E2E ms | 惩罚 E2E ms | P95 ms | P99 ms | RAM | SSD | 初装 | 后续切换 | 总费用 | 截尾／丢弃／残留／严重 |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for seed,models in summary.items():
        for arm,m in models.items():
            for name,x in zip(("增加","下降"),m["eval"],strict=True):
                delay=" | ".join(f"{x[k]*1000:.2f}" for k in ("task_e2e","task_penalized","p95","p99"))
                fee=" | ".join(f"{x[k]:.4f}" for k in ("holding_ram","holding_ssd","initial","switch","total"))
                risk="/".join(str(x[k]) for k in ("censored","dropped","terminal","severe"))
                lines.append(f"| {seed} | {arm} | {name} | {x['reward_sum']:.3f} | {delay} | {fee} | {risk} |")
    lines.extend(["","## 经济性门槛","",
        "| 种子 | 两需求达到 400 ms | 费用降幅相对 A85 | 费用降幅相对共同 D64 | P99 增量相对 A85 ms | 通过 |",
        "|---|---|---:|---:|---|---|"])
    for seed,x in scores.items():
        a,o=x["comparisons"]["A"],x["comparisons"]["D64"]
        p99=", ".join(f"{d['p99_ms']:+.2f}" for d in a["delta"])
        target="／".join("是" if k else "否" for k in x["target"])
        lines.append(f"| {seed} | {target} | {a['cost_reduction_pct']:+.2f}% | {o['cost_reduction_pct']:+.2f}% | "
                     f"{p99} | {'是' if x['passed'] else '否'} |")
    lines.extend(["","## 真实更新和模式",""])
    for seed,m in summary.items():
        blocks=m["B"]["updates"]
        modes=[r["constraint"]["mode_used"]["mode"] for r in blocks]
        used_switches=sum(x!=y for x,y in zip(modes,modes[1:]))
        med=np.median([r["components"]["gradient_norms"] for r in blocks],axis=0)
        lines.append(f"- {seed} 的 B 组有 {modes.count('cost')} 次费用更新、{modes.count('constraint')} 次约束更新，"
                     f"实际切换 {used_switches} 次。两个组件的预裁剪梯度中位数为 {med[0]:.2f} 和 {med[1]:.2f}。"
                     f" [逐 GS 训练](figures/{seed}-training.png) · [组件与梯度](figures/{seed}-components.png) · "
                     f"[冻结评价](figures/{seed}-evaluation.png) · [真实继续训练衔接](figures/{seed}-lineage.png)")
    lines.extend(["","[逐轨迹及物理指标](metrics.json) · [原始逐 GS 数据](raw_series.json) · [对照与验收](comparison.json) · "
                  "[源码、启动封存和实际预算](verification.json) · [请求账本和检查点 SHA256](manifest.json)",""])
    (output/"AI_RESEARCH_REVIEW.md").write_text("\n".join(lines),encoding="utf8")
