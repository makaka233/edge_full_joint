"""Read-only publication of raw physical series, constraint traces and paired verdicts."""
import shutil

import numpy as np

from edge_joint.deployment_constraint import CostDelayScale
from scripts import dst_constrained as run
from scripts import dst_graph_d_report as plot


KEYS=("reward_raw","e2e_completed","e2e_penalized","holding_cost","switch_cost","replicas","p99",
      "cpu_pending","link_pending","n","p","g","utility","multiplier")
EVAL=("reward_sum","task_penalized","total")
NAMES=("Growth","Decline")


def entry(path):
    return dict(path=path.as_posix(),sha256=run.mature.sha(path))


def read_trace(data,scale,objective):
    rows=data["rows"]
    score=plot.extract(data)
    costs=np.array([row["holding_cost"]+row["switch_cost"] for row in rows])
    p,n=np.asarray([scale.totals(row) for row in rows]).T
    g=np.array([scale.residual(x,y) for x,y in zip(p,n,strict=True)])
    score.update(n=int(n.sum()),penalty_seconds=float(p.sum()),constraint_sum=float(g.sum()),
                 reached_target=bool(g.sum()<=0),initial=data["metrics"]["initial"],
                 cpu_end=data["metrics"]["cpu_end"],link_end=data["metrics"]["link_end"])
    run.require(np.isclose(p.sum()/n.sum(),score["task_penalized"],atol=1e-12,rtol=1e-12),"Request-weighted latency mismatch")
    score["max_raw_accounting_error"]=max(abs(r["reward_raw"]+r["delay_cost"]+c) for r,c in zip(rows,costs,strict=True))
    trace={k:[r[k] for r in rows] for k in KEYS[:5]+("p99",)}
    trace.update(replicas=[sum(r["active_replicas"]) for r in rows],n=n.astype(int).tolist(),p=p.tolist(),g=g.tolist(),
        cpu_pending=[sum(x["work_pending"] for x in r["cpu"]) for r in rows],
        link_pending=[sum(x["work_pending"] for x in r["wired"]) for r in rows])
    if objective:
        audit=[r["constraint"] for r in rows]
        released=[u for record in audit for u in record["released"]]
        run.require([r["period"] for r in released]==list(range(1,len(rows)+1)),"Missing or repeated matured cohort")
        gamma_discount=.99**np.arange(len(rows))
        residual=np.array([r["causal_g"] for r in audit])
        run.require(abs(gamma_discount@(g-residual))<1e-10,"Discounted cohort accounting")
        for index,block in enumerate(data["updates"]):
            b=block["constraint"]
            part=slice(index*8,(index+1)*8)
            weights=.99**np.arange(8)
            run.require(np.isclose(b["estimated_g"],np.average(residual[part],weights=weights))
                        and all(r["lambda_used"]==b["lambda_before"] for r in audit[part]),"Paired multiplier credit")
        trace.update(utility=[r["utility"] for r in audit],multiplier=[r["lambda_used"] for r in audit],
                     causal_g=residual.tolist())
    else:
        trace.update(utility=[r["d_causal_credit"] for r in rows] if data["training"] else None,
                     multiplier=None)
    return score,trace


def figures(seed,raw,summary,folder,target):
    train_panels=(("reward_raw","Raw Reward"),("utility","Causal training utility"),("e2e_completed","Completed E2E (ms)"),
                  ("e2e_penalized","Penalized E2E (ms)"),("holding_cost","Holding"),("switch_cost","Initial / switching"),
                  ("replicas","Replicas"),("multiplier","Multiplier"),("g","Scored cohort residual"))
    fig,axes=plot.plt.subplots(len(train_panels),1,sharex=True,figsize=(12,17),layout="constrained")
    for ax,(key,title) in zip(axes,train_panels,strict=True):
        for arm in run.ARMS:
            if key=="multiplier" and arm=="A":
                continue
            first=1
            for t in raw[arm]["train"]:
                y=np.asarray(t[key])*(1000 if key.startswith("e2e") else 1)
                ax.plot(range(first,first+len(y)),y,color=plot.COLORS[arm],lw=.8,label=arm if first==1 else None)
                first+=len(y)
        for boundary in (168.5,336.5,504.5):
            ax.axvline(boundary,color="#555555",ls=":",lw=.8)
        if key=="e2e_penalized":
            ax.axhline(target*1000,color="#555555",ls="--",lw=.8)
        elif key=="g":
            ax.axhline(0,color="#555555",lw=.8)
        ax.set_ylabel(title)
        ax.grid(alpha=.2)
    axes[0].legend()
    axes[-1].set_xlabel("Main training GS")
    fig.suptitle(f"{seed} | original training windows")
    plot.save(fig,folder/f"{seed}-training.png")

    fig,axes=plot.plt.subplots(3,2,sharex=True,figsize=(10,8),layout="constrained")
    for j,name in enumerate(NAMES):
        for i,(k,label) in enumerate(zip(EVAL,("Raw Reward sum","Penalized E2E (ms)","Total deployment cost"),strict=True)):
            ax=axes[i,j]
            for arm in run.ARMS:
                ax.plot(run.UPDATES,[summary[arm]["eval"][str(n)][j][k]*(1000 if i==1 else 1) for n in run.UPDATES],
                        "o-",color=plot.COLORS[arm],label=arm)
            ax.set(xticks=run.UPDATES,ylabel=label)
            ax.grid(alpha=.2)
            if i==0:
                ax.set_title(name)
                ax.legend()
            if i==1: ax.axhline(target*1000,color="#555555",ls="--")
            if i==2: ax.set_xlabel("Actual D optimizer updates")
    plot.save(fig,folder/f"{seed}-evaluation.png")

    fig,axes=plot.plt.subplots(1,2,figsize=(10,4.5),layout="constrained",sharey=True)
    for j,name in enumerate(NAMES):
        ax=axes[j]
        for arm in run.ARMS:
            for n in run.UPDATES:
                x=summary[arm]["eval"][str(n)][j]
                ax.scatter(x["total"],1000*x["task_penalized"],color=plot.COLORS[arm])
                ax.annotate(f"{arm}{n}",(x["total"],1000*x["task_penalized"]),xytext=(4,4),textcoords="offset points",fontsize=8)
        ax.axhline(target*1000,color="#555555",ls="--")
        ax.set(title=name,xlabel="Total deployment cost",ylabel="Penalized E2E (ms)")
        ax.grid(alpha=.2)
    plot.save(fig,folder/f"{seed}-tradeoff.png")


def verdict(arms,gates):
    a,b=(arms[arm]["eval"]["64"] for arm in run.ARMS)
    paired=[]
    for x,y in zip(a,b,strict=True):
        paired.append(dict(a_feasible=x["reached_target"],b_feasible=y["reached_target"],
            latency_delta_ms=1000*(y["task_penalized"]-x["task_penalized"]),
            p99_delta_ms=1000*(y["p99"]-x["p99"]),raw_reward_delta=y["reward_sum"]-x["reward_sum"],
            cost_delta=y["total"]-x["total"],holding_delta=y["holding"]-x["holding"],
            replica_delta=y["replica_mean"]-x["replica_mean"],
            cpu_peak_delta=y["cpu_peak"]-x["cpu_peak"],link_peak_delta=y["link_peak"]-x["link_peak"],
            no_new_failures=all(y[k]<=x[k] for k in ("censored","dropped","terminal","severe"))))
    reduction=100*(1-sum(x["total"] for x in b)/sum(x["total"] for x in a))
    passed=reduction>=gates["cost_reduction_pct"] and all(
        d["b_feasible"] and d["no_new_failures"] and d["p99_delta_ms"]<=gates["p99_increase_ms"] for d in paired)
    return dict(paired=paired,cost_reduction_pct=reduction,passed=passed)


def report():
    seal,end,smoke=(run.mature.read(run.ROOT/f"{s}.json") for s in ("seal","completion","proceed"))
    run.require(end["completed"]==run.LIMIT and not end["failures"],"No complete formal result")
    scale=CostDelayScale(**seal["scale"])
    output=run.ROOT/"publication"
    folder=output/"figures"
    folder.mkdir(parents=True,exist_ok=True)
    metrics,series,manifest,scores={},{},{},{}
    for seed in run.SEEDS:
        identity={}
        sid=str(seed)
        metrics[sid],series[sid],manifest[sid]={},{},{}
        for arm in run.ARMS:
            job=run.ROOT/f"{seed}.{arm}"
            done=run.mature.read(job/"done.json")
            metrics[sid][arm]=model=dict(train=[],eval={str(n):[] for n in run.UPDATES},updates=[])
            series[sid][arm]=raw=dict(train=[],eval={})
            manifest[sid][arm]=dict(checkpoints=done["checkpoints"],attempts=entry(job/"attempts.jsonl"),results={})
            for phase in [*(f"train{i}" for i in range(4)),*(f"eval{n}.{i}" for n in run.UPDATES for i in range(2))]:
                path=job/f"{phase}.json"
                z=run.mature.read(path)
                train=z["training"]
                label=phase if train else "holdout"+phase[-1]
                run.require(identity.setdefault(label,z["all_requests_hash"])==z["all_requests_hash"],"Paired exogenous history")
                score,trace=read_trace(z,scale,train and arm=="B")
                run.require(score["frozen_s"] and (train or score["frozen_d"]), "Frozen model audit")
                manifest[sid][arm]["results"][phase]=entry(path)
                if train:
                    model["train"].append(score)
                    model["updates"].extend(z["updates"])
                    raw["train"].append(trace)
                else:
                    model["eval"][phase[4:].split(".")[0]].append(score)
                    raw["eval"][phase]=trace
            run.require([x["update"] for x in model["updates"]]==list(range(1,65)),"Optimizer update ledger")
        for i in range(2):
            a,b=(metrics[sid][arm]["eval"]["0"][i] for arm in run.ARMS)
            run.require(all(a[k]==b[k] for k in ("reward_sum","task_penalized","total","p99")),"Initial frozen score mismatch")
        scores[sid]=verdict(metrics[sid],seal["gates"])
        figures(seed,series[sid],metrics[sid],folder,scale.target)
    for name,value in dict(metrics=metrics,raw_series=series,comparison=scores,manifest=manifest,
                           verification=dict(seal=seal,completion=end,smoke=smoke)).items():
        run.write(output/f"{name}.json",value)
    write_review(output,seal,end,scale,metrics,scores)
    handoff=run.DOC/"AI_RESEARCH_REVIEW.md"
    keep_review=shutil.ignore_patterns(handoff.name) if handoff.exists() else None
    shutil.copytree(output,run.DOC,dirs_exist_ok=True,ignore=keep_review)
    print("Published research/DST_CONSTRAINED/AI_RESEARCH_REVIEW.md",flush=True)


def write_review(folder,seal,end,scale,metrics,scores):
    lines=["# 统一部署费用与服务质量约束",
           "",
           f"执行源码 `{seal['source']}`。完成 {end['completed']:,} GS，原评分尾窗合计 {end['tail_seconds']} 秒，"
           f"墙钟 {end['seconds']:.1f} 秒。冻结 S、固定 2 小时部署，A/B 各种子从配对随机初始化执行 64 次 D 更新。"
           "EXP116 仍为正式基准。",
           "",
           "## 历史可行性与设计",
           "",
           f"成熟固定 2 小时记录提供了 400 ms 的真实可达证据。早期 D 的所有历史训练段均高于候选目标。"
           f"训练数据固定费用参考 {scale.cost:.8f}、请求参考 {scale.requests:.3f}，"
           f"初始乘子 {seal['initial_lambda']:.4f}、步长 {seal['dual_lr']:.4f}。"
           "原始 Reward 与新效用分别记录。可靠性保留独立验收。"
           " [推导、预登记、EXP093 和未来共享目标](PROTOCOL.md)",
           "",
           "## 冻结独立评价",
           "",
           "| 种子 | 组 | 更新次数 | 需求 | 原 Reward | 完成 E2E ms | 惩罚 E2E ms | P99 ms | 持有 | 初装 | 后续切换 | 截尾／丢弃／残留／严重 |",
           "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for seed,arms in metrics.items():
        for arm,model in arms.items():
            for n,rows in model["eval"].items():
                for name,x in zip(NAMES,rows,strict=True):
                    delay=" | ".join(f"{x[k]*1000:.2f}" for k in ("task_e2e","task_penalized","p99"))
                    fee=" | ".join(f"{x[k]:.4f}" for k in ("holding","initial","switch"))
                    risk="/".join(str(x[k]) for k in ("censored","dropped","terminal","severe"))
                    lines.append(f"| {seed} | {arm} | {n} | {name} | {x['reward_sum']:.3f} | {delay} | {fee} | {risk} |")
    lines.extend(["","## 逐种子决策","",
        "| 种子 | B 达到 400 ms（增长／下降） | B−A 时延 ms | B−A P99 ms | B 合计费用降幅 | 通过 |",
        "|---|---|---|---|---:|---|"])
    for seed,v in scores.items():
        values=[", ".join(f"{d[k]:+.2f}" for d in v["paired"]) for k in ("latency_delta_ms","p99_delta_ms")]
        attained="／".join("是" if d["b_feasible"] else "否" for d in v["paired"])
        lines.append(f"| {seed} | {attained} | {values[0]} | {values[1]} | {v['cost_reduction_pct']:+.2f}% | {'是' if v['passed'] else '否'} |")
    lines.append("")
    lines.append("两个种子均通过，下一阶段优先准备恢复 D/S 协同学习。" if all(x["passed"] for x in scores.values())
                 else "候选未通过双种子验收。当前结果不足以批准恢复联合训练。")
    for seed,arms in metrics.items():
        steps=[x["constraint"] for x in arms["B"]["updates"]]
        lines.append(f"- {seed} 的乘子由 {steps[0]['lambda_before']:.2f} 变为 {steps[-1]['lambda_after']:.2f}，"
                     f"正残差更新 {sum(x['estimated_g']>0 for x in steps)}/64 个。"
                     f" [训练逐 GS](figures/{seed}-training.png) · [冻结检查点](figures/{seed}-evaluation.png) · [费用时延](figures/{seed}-tradeoff.png)")
    lines.extend(["","[逐轨迹指标及更新](metrics.json) · [原始逐 GS 数据](raw_series.json) · [配对门槛](comparison.json) · "
                  "[预算、封存和历史可行性](verification.json) · [原始请求账本和检查点 SHA256](manifest.json)",""])
    (folder/"AI_RESEARCH_REVIEW.md").write_text("\n".join(lines),encoding="utf8")
