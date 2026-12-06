"""Publish original training traces, physical attribution and independent evaluation."""
import gzip
import shutil

import numpy as np

from scripts import dst_graph_d_report as plot, dst_joint_ds as run


def file_entry(path):
    return dict(path=path.as_posix(),sha256=run.mature.sha(path))


def timeline(data):
    rows=data["rows"]
    z={k:[r.get(k) for r in rows] for k in ("reward_raw","e2e_completed","e2e_penalized","p99","holding_cost",
                                           "switch_cost","s_update","d_update","lambda_used")}
    z.update(gs=[r["gs"] for r in rows],replicas=[sum(r["active_replicas"]) for r in rows],
        cpu_pending=[sum(x["work_pending"] for x in r["cpu"]) for r in rows],
        link_pending=[sum(x["work_pending"] for x in r["wired"]) for r in rows],
        utility=[r.get("constraint",{}).get("utility") for r in rows],
        s_steps=[r.get("s_learning",{}).get("optimizer_steps",0) for r in rows],
        s_draws=[r["s_decisions"]+r.get("drain_decisions",0) for r in rows],
        s_td_cost=[r.get("s_learning",{}).get("s_cost_td") for r in rows],
        s_td_delay=[r.get("s_learning",{}).get("s_constraint_td") for r in rows],
        s_nonzero_credit=[r.get("global_credit",{}).get("nonzero_intervals") for r in rows],
        s_interval_count=[r.get("global_credit",{}).get("intervals") for r in rows],
        s_gradients=[r.get("s_learning",{}).get("grad_norm") for r in rows])
    updates={d["gs"]:d["d_updates"] for d in data["updates"]}
    z["d_update"]=[updates.get(r["gs"],r["d_update"]) for r in rows]
    z["s_update"]=[r.get("s_learning",{}).get("optimizer_steps_total",r["s_update"]) for r in rows]
    done=np.asarray([r["dispatch_counts_by_stage_node"] for r in rows])
    placements=np.asarray([np.unpackbits(np.frombuffer(bytes.fromhex(r["active_matrix"]),dtype=np.uint8))
                           .reshape(28,32).astype(bool) for r in rows])
    run.require(not done[~placements].any(),"Original legal deployment for every dispatch")
    return z,dict(metrics=data["metrics"],finished=data["finished"],stop=data["stop"],scored_gs=data["scored_gs"],
        before=data["before"],after=data["after"],credit=data["credit"],s_choices=data["s_choices"],seconds=data["seconds"],
        phy_work_error=max(r["conservation_error"] for r in rows),capacity_error=max(r["capacity_error"] for r in rows),
        dispatch=done.sum(0).tolist(),mean_stage_replicas=placements.sum(2).mean(0).tolist(),
        never_selected_positions=int(np.count_nonzero(placements.any(0)&(done.sum(0)==0))),
        s_update_steps=sum(z["s_steps"]),
        max_cpu=max(z["cpu_pending"]),max_link=max(z["link_pending"]),request_hash=data["all_requests_hash"])


def draw(seed,data,metrics,folder):
    keys=("reward_raw","e2e_completed","e2e_penalized","p99","holding_cost","switch_cost","replicas",
          "cpu_pending","link_pending","d_update","s_update","lambda_used")
    labels=("Raw Reward","Completed E2E (ms)","Penalized E2E (ms)","P99 (ms)","Holding","Switching","Replicas",
            "CPU pending (CU)","Wired pending (Mbit)","D optimizer count","S optimizer count","Multiplier")
    fig,axes=plot.plt.subplots(len(keys),1,sharex=True,figsize=(12,21),layout="constrained")
    for ax,k,label in zip(axes,keys,labels,strict=True):
        for arm,z in data.items():
            for i,p in enumerate(z["train"]):
                ax.plot(p["gs"],np.asarray(p[k],dtype=float)*(1000 if k in ("e2e_completed","e2e_penalized","p99") else 1.),
                    label=arm if i==0 else None,color=plot.COLORS[arm],lw=.7)
        for marker in (168.5,336.5):
            ax.axvline(marker,color="#666",ls=":",lw=.8)
        ax.set_ylabel(label)
        ax.grid(alpha=.2)
        if k=="e2e_penalized":ax.axhline(400.,color="#777",ls="--",lw=.7)
    if any(z["train"] for z in data.values()): axes[0].legend()
    axes[-1].set_xlabel("Actual training GS")
    fig.suptitle(f"{seed} | unsmoothed continuous training")
    plot.save(fig,folder/f"{seed}-training.png")
    fig,axes=plot.plt.subplots(4,2,sharex=True,figsize=(10,10),layout="constrained")
    for i,(k,label) in enumerate((("reward_sum","Raw Reward sum"),("task_penalized","Penalized E2E (ms)"),
                                 ("p99","P99 (ms)"),("total","Total deployment cost"))):
        for j,title in enumerate(("Growth","Decline")):
            ax=axes[i,j]
            for arm,z in metrics.items():
                candidates=[(int(x),d[j]["metrics"][k]) for x,d in z["eval"].items() if len(d)==2]
                if candidates:
                    x,y=zip(*candidates,strict=True)
                    ax.plot(x,np.asarray(y)*(1000 if i in (1,2) else 1),label=arm,marker="o",color=plot.COLORS[arm])
            if i==0:
                ax.set_title(title)
                if ax.lines:ax.legend()
            if i==1:ax.axhline(400.,color="#777",ls="--",lw=.7)
            ax.set_ylabel(label)
            ax.set_xticks(run.CHECKPOINTS)
            ax.grid(alpha=.2)
    for ax in axes[-1]:ax.set_xlabel("Training GS at frozen checkpoint")
    plot.save(fig,folder/f"{seed}-evaluation.png")
    fig,axes=plot.plt.subplots(4,1,figsize=(11,8),sharex=True,layout="constrained")
    for arm in ("B","C"):
        if arm not in data:continue
        names=("s_draws","cpu_pending","link_pending","s_nonzero_credit")
        for i,k in enumerate(names):
            for j,p in enumerate(data[arm]["train"]):
                axes[i].plot(p["gs"],np.asarray(p[k],dtype=float),label=arm if j==0 else None,color=plot.COLORS[arm],lw=.8)
    for ax,label in zip(axes,("S dispatches","CPU pending (CU)","Wired pending (Mbit)","S intervals with a charge"),strict=True):
        ax.set_ylabel(label)
        ax.grid(alpha=.2)
    if axes[0].lines:axes[0].legend()
    axes[-1].set_xlabel("Actual training GS")
    plot.save(fig,folder/f"{seed}-s-credit.png")


def compare(groups):
    result={}
    for arm,z in groups.items():
        init,final=(z["eval"].get(str(n),[]) for n in (0,504))
        if len(init)==len(final)==2:
            result[arm]=[difference(i,f) for i,f in zip(init,final,strict=True)]
    if all(a in groups and len(groups[a]["eval"].get("504",[]))==2 for a in ("B","C")):
        result["C_vs_B"]=[difference(b,c) for b,c in zip(groups["B"]["eval"]["504"],groups["C"]["eval"]["504"],strict=True)]
    if all(a in groups and len(groups[a]["eval"].get("504",[]))==2 for a in ("A","B")):
        result["B_vs_A"]=[difference(a,b) for a,b in zip(groups["A"]["eval"]["504"],groups["B"]["eval"]["504"],strict=True)]
    return result


def difference(before,after):
    a,b=before["metrics"],after["metrics"]
    return {k:b[k]-a[k] for k in ("reward_sum","task_penalized","p99","holding","switch","total","censored","dropped",
                                  "terminal","severe","cpu_peak","link_peak")}


def stopped_forensics():
    result={}
    for seed in run.SEEDS:
        actual=run.ROOT/f"{seed}.C"
        if not actual.exists():continue
        matched=run.ROOT/f"{seed}.B"
        for path in sorted(actual.glob("train?.json")):
            c=run.mature.read(path)
            if not c["stop"]:continue
            b_path=matched/path.name
            if not b_path.exists():continue
            b=run.mature.read(b_path)
            rows=[r for r in c["rows"] if "score_deadline" in r]
            with gzip.open(actual/f"{path.stem}.dispatch.bin.gz","rb") as stream:
                events=np.frombuffer(stream.read(),dtype=run.EVENT_DTYPE)
            run.require(len(events)==c["s_choices"] and np.all((events["eligible"]>>events["node"])&1),
                        "Archived dispatch legal-mask audit")
            extremes=[]
            for row in rows:
                other=b["rows"][row["period"]-1]
                run.require(other["trace_sha256"]==row["trace_sha256"],"Cold-start paired prefix request identity")
                if row["reward_raw"]>-20 and not (row["censored"]>=10 and row["censored"]/max(1,row["requests"])>=.01):
                    continue
                node=int(np.argmax([x["work_pending"] for x in row["cpu"]]))
                weights=np.asarray(row["dispatch_counts_by_stage_node"])
                stage=int(weights[:,node].argmax())
                c_matrix=np.unpackbits(np.frombuffer(bytes.fromhex(row["active_matrix"]),dtype=np.uint8)).reshape(28,32)
                b_matrix=np.unpackbits(np.frombuffer(bytes.fromhex(other["active_matrix"]),dtype=np.uint8)).reshape(28,32)
                chosen=events[(events["step"]==row["gs"])&(events["stage"]==stage)&(events["node"]==node)]
                masks=((chosen["eligible"][:,None]>>np.arange(32,dtype=np.uint32))&1).astype(bool)
                masks[:,node]=False
                queue=np.expm1(chosen["cpu_inflight_route_bottleneck"][:,:,0])
                alternatives=np.min(np.where(masks,queue,np.inf),axis=1)
                alternatives=alternatives[np.isfinite(alternatives)]
                extremes.append(dict(gs=row["gs"],node=node,stage=stage,raw_reward_C=row["reward_raw"],raw_reward_B=other["reward_raw"],
                    censored_C=row["censored"],censored_B=other["censored"],
                    eligible_C=np.flatnonzero(c_matrix[stage]).tolist(),eligible_B=np.flatnonzero(b_matrix[stage]).tolist(),
                    dispatch_C=weights[stage].tolist(),dispatch_B=other["dispatch_counts_by_stage_node"][stage],
                    cpu_C=row["cpu"][node],cpu_B=other["cpu"][node],
                    observed_choice_cpu_queue_median=float(np.median(queue[:,node])) if len(queue) else None,
                    observed_other_cpu_queue_median=float(np.median(alternatives)) if len(alternatives) else None))
            result[str(seed)]=dict(reason=c["stop"],last_admitted_GS=c["rows"][-1]["gs"],scored_GS=c["scored_gs"],
                severe_windows=extremes,scored_prefix_charge=c["credit"])
    return result


def report():
    seal,end=(run.mature.read(run.ROOT/f"{x}.json") for x in ("seal","completion"))
    output=run.ROOT/"publication"
    folder=output/"figures"
    folder.mkdir(parents=True,exist_ok=True)
    metrics,series,manifest,comparison={},{},{},{}
    for seed in run.SEEDS:
        sid=str(seed)
        groups,raw,files,requests={},{},{},{}
        for arm in run.ARMS:
            job=run.ROOT/f"{seed}.{arm}"
            if not job.exists():continue
            z,y=dict(train=[],eval={}),dict(train=[],eval={})
            groups[arm],raw[arm]=z,y
            files[arm]=dict(trajectories={},attempts=file_entry(job/"attempts.jsonl")) if (job/"attempts.jsonl").exists() else dict(trajectories={})
            for path in sorted(job.glob("*.json")):
                name=path.stem
                if not name.startswith(("train","eval")):
                    if name in ("done","failure"):
                        z[name]=run.mature.read(path)
                        files[arm][name]=file_entry(path)
                        if name=="done":
                            files[arm]["checkpoints"]=z[name]["checkpoints"]
                    continue
                data=run.mature.read(path)
                t,m=timeline(data)
                files[arm]["trajectories"][name]=file_entry(path)
                if data["training"]:
                    z["train"].append(m)
                    y["train"].append(t)
                    stream=job/f"{name}.dispatch.bin.gz"
                    if stream.exists():files[arm][name+"_dispatch"]=file_entry(stream)
                else:
                    n=name[4:].split(".")[0]
                    z["eval"].setdefault(n,[]).append(m)
                    y["eval"].setdefault(n,[]).append(t)
                label="train."+name if data["training"] else "eval."+name[-1]
                if m["finished"]:
                    run.require(requests.setdefault(label,m["request_hash"])==m["request_hash"],"Paired exogenous request identity")
            stopped=job/"stopped.pt"
            if stopped.exists():files[arm]["stopped_checkpoint"]=file_entry(stopped)
        metrics[sid],series[sid],manifest[sid]=groups,raw,files
        comparison[sid]=compare(groups)
        draw(seed,raw,groups,folder)
    for k,v in dict(metrics=metrics,raw_series=series,manifest=manifest,comparison=comparison,cold_start=stopped_forensics(),
                    verification=dict(seal=seal,completion=end)).items():
        run.write(output/f"{k}.json",v)
    review(output,seal,end,metrics,comparison)
    handoff=run.DOC/"AI_RESEARCH_REVIEW.md"
    shutil.copytree(output,run.DOC,dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns(handoff.name) if handoff.exists() else None)
    print("Published research/DST_JOINT_DS/AI_RESEARCH_REVIEW.md",flush=True)


def review(output,seal,end,metrics,comparison):
    lines=["# 从零开始的 D/S 系统级信用实验",
        "",
        f"执行源码 `{seal['source']}`。实际完成 {end['completed']:,} GS，"
        f"墙钟 {end['seconds']:.1f} 秒，原末端评分尾窗计费 {end['tail_seconds']} 秒。"
        "D 采用统一的请求加权时延约束与部署费用。A 使用确定性调度，B 使用原局部信用，C 使用全局事件双组件信用。"
        "T 暂不参与。EXP116 继续作为正式基准。 [数学与封存协议](PROTOCOL.md)",
        "",
        "## 从零初始化及实际训练",
        "",
        "| 种子 | 组 | 实际计费训练 GS | 实际 D 更新 | 实际 S 更新 | 终止状态 |",
        "|---|---|---:|---:|---:|---|"]
    for sid,groups in metrics.items():
        for arm,z in groups.items():
            d=z.get("done",{})
            state=d.get("final",{})
            lines.append(f"| {sid} | {arm} | {d.get('attempted',z.get('failure',{}).get('attempted',{})).get('train','缺失')} | "
                         f"{state.get('d_updates','缺失')} | {state.get('s_updates','缺失')} | "
                         f"{d.get('stop') or ('完成' if d else '工程失败')} |")
    lines.extend(["","## 独立评价","",
        "| 种子 | 组 | 检查点 | 需求 | 原始 Reward | 完成 E2E ms | 惩罚 E2E ms | P99 ms | 持有 | 切换 | 总费 | 截尾／丢弃／残留／严重 |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|"])
    for sid,groups in metrics.items():
        for arm,z in groups.items():
            for n,es in z["eval"].items():
                for name,item in zip(("增长","下降"),es):
                    x=item["metrics"]
                    delay=" | ".join(f"{x[k]*1000:.2f}" if x[k] is not None else "缺失" for k in ("task_e2e","task_penalized","p99"))
                    fees=" | ".join(f"{x[k]:.4f}" for k in ("holding","switch","total"))
                    risk="/".join(str(x[k]) for k in ("censored","dropped","terminal","severe"))
                    lines.append(f"| {sid} | {arm} | {n} | {name} | {x['reward_sum']:.3f} | {delay} | {fees} | {risk} |")
    lines.extend(["","## 配对趋势与曲线",""])
    for sid,z in comparison.items():
        for label,d in z.items():
            rw=" / ".join(f"{x['reward_sum']:+.3f}" for x in d)
            e2e=" / ".join(f"{x['task_penalized']*1000:+.2f}" for x in d)
            lines.append(f"- {sid} {label}（组内为 GS504 相对 GS0）增长和下降的累计 Reward 差为 {rw}，惩罚 E2E 差为 {e2e} ms。")
        lines.append(f"- {sid} [逐 GS 原始训练](figures/{sid}-training.png) · [冻结评价](figures/{sid}-evaluation.png) · [调度与共享资源](figures/{sid}-s-credit.png)")
    lines.extend(["","[逐轨迹指标](metrics.json) · [逐 GS 原始点](raw_series.json) · [配对差值](comparison.json) · "
                  "[启动与预算封存](verification.json) · [两条停止前缀](cold_start.json) · [原始账本及检查点 SHA256](manifest.json)",""])
    (output/"AI_RESEARCH_REVIEW.md").write_text("\n".join(lines),encoding="utf8")
