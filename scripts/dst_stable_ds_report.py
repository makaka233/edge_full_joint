"""Publish frozen scorecards, actual updates, and shared-state value diagnostics."""
import shutil

import numpy as np
import torch

from edge_joint.graph_value import mix
from scripts import dst_graph_d_report as plot,dst_joint_ds_report as prior,dst_stable_ds as run


def graph_diagnostics(seed,updates,training,output):
    panels=(("critic_mae_physical",0,"Cost MAE (deployment fee)"),("critic_mae_physical",1,"Residual MAE (request seconds)"),
            ("gradient_before",None,"D gradient before clip"),("gradient_after",None,"D gradient after clip"),
            ("kl",None,"Gaussian KL"),("probe_flipped",None,"Audit deployment flipped bits"))
    fig,axes=plot.plt.subplots(len(panels),1,sharex=True,figsize=(11,12),layout="constrained")
    for ax,(field,component,label) in zip(axes,panels,strict=True):
        for arm,logs in updates.items():
            if not logs:continue
            a=[x["stability"][field] for x in logs]
            y=a if component is None else [x[component] for x in a]
            ax.plot([x["gs"] for x in logs],y,color=plot.COLORS[arm],label=arm,lw=.9)
        for x in (168.5,336.5):ax.axvline(x,color="#777",ls=":",lw=.8)
        ax.set_ylabel(label)
        ax.grid(alpha=.2)
    if axes[0].lines:axes[0].legend()
    axes[-1].set_xlabel("Actual training GS")
    plot.save(fig,output/f"{seed}-critic-actor.png")
    fig,axes=plot.plt.subplots(3,1,sharex=True,figsize=(11,7),layout="constrained")
    for ax,key,label in zip(axes,("holding_ram","holding_ssd","later_switch"),
                           ("RAM holding","SSD holding","Later switching"),strict=True):
        for arm,record in training.items():
            for i,track in enumerate(record["train"]):
                ax.plot(track["gs"],track[key],color=plot.COLORS[arm],label=arm if i==0 else None,lw=.8)
        for x in (168.5,336.5):ax.axvline(x,color="#777",ls=":",lw=.8)
        ax.set_ylabel(label)
        ax.grid(alpha=.2)
    if axes[0].lines:axes[0].legend()
    axes[-1].set_xlabel("Actual training GS")
    plot.save(fig,output/f"{seed}-fees.png")


@torch.no_grad()
def shared_panel(seed,groups):
    result={}
    source=run.ROOT/f"{seed}.A"
    for phase in source.glob("train?.panel.pt"):
        panel=torch.load(phase,map_location="cpu",weights_only=False)
        multiplier=panel["source_multiplier"]
        observed=panel["finite"]
        rankings={}
        for arm,group in groups.items():
            previous=None
            for gs,ckpt in group.get("done",{}).get("checkpoints",{}).items():
                L=run.Learners(seed,arm)
                state=torch.load(ckpt["path"],map_location="cpu",weights_only=False)
                # Only value weights are needed for a shared fixed-state diagnostic.
                L.gate.load_state_dict(state["gate"])
                L.gate.multiplier=multiplier
                if L.critic is not None:L.critic.load_state_dict(state["critic"])
                L.d.load_state_dict(state["d"])
                current=torch.stack([run.Design.mean(L,o,state["dual"]) for o,_ in panel["states"]])
                delta=current-previous if previous is not None else None
                previous=current
                estimates=torch.stack([run.Design.value(L,o,m) for o,m in panel["states"]])
                errors=estimates-observed
                scale=errors.new_tensor((run.SCALE.cost,run.SCALE.target*run.SCALE.requests))
                rankings[f"{arm}.{gs}"]=dict(component_prediction=estimates.tolist(),
                    component_mae_physical=(errors*scale).abs().mean(0).tolist(),
                    component_rmse_physical=(errors*scale).square().mean(0).sqrt().tolist(),
                    common_mixed_mae=float(mix(errors,multiplier).abs().mean()),
                    common_mixed_rmse=float(mix(errors,multiplier).square().mean().sqrt()),
                    adjacent_checkpoint_KL=float(delta.square().sum(1).mean()/(2*L.cfg.sigma**2)) if delta is not None else None,
                    adjacent_checkpoint_latent_rms=float(delta.square().mean().sqrt()) if delta is not None else None,
                    stored_actor_multiplier=state["dual"])
        result[phase.stem]=dict(source=prior.file_entry(phase),n=len(observed),finite=observed.tolist(),
                               multiplier=multiplier,candidates=rankings)
    return result


def probe_plot(probes,folder):
    if not probes:return
    fig,axes=plot.plt.subplots(2,2,figsize=(11,8),layout="constrained")
    for ax,b in zip(axes.flat,probes.get("samples",[])):
        sample=b["metrics"]
        ax.scatter([x["holding"] for x in sample],[x["paired_e2e_ms"] for x in sample],color="#285481")
        for x in sample:
            ax.annotate(x["arm"],(x["holding"],x["paired_e2e_ms"]),xytext=(4,4),textcoords="offset points")
        ax.set(title=f"{b['seed']} / GS{b['gs']}",xlabel="Two-window holding",ylabel="Penalized E2E (ms)")
        ax.grid(alpha=.2)
    plot.save(fig,folder/"same-state-gaussian.png")


def read_job(seed,arm,requests):
    folder=run.ROOT/f"{seed}.{arm}"
    data,raw=dict(train=[],eval={},extra={}),dict(train=[],eval={},extra={})
    audit,updates={},[]
    if not folder.exists():
        return data,raw,audit,updates
    if (folder/"attempts.jsonl").exists():audit["attempts"]=prior.file_entry(folder/"attempts.jsonl")
    if (folder/"stopped.pt").exists():audit["stopped"]=prior.file_entry(folder/"stopped.pt")
    env=None
    protocol=run.mature.read(run.PROTOCOL)
    for path in sorted(folder.glob("*.json")):
        phase=path.stem
        if phase in ("done","failure"):
            data[phase]=run.mature.read(path)
            if phase=="done":audit["checkpoints"]=data[phase]["checkpoints"]
            continue
        if not phase.startswith(("train","eval","random")):continue
        original=run.mature.read(path)
        summary,metrics=prior.timeline(original)
        audit[phase]=prior.file_entry(path)
        if original["training"]:
            data["train"].append(metrics)
            raw["train"].append(summary)
            updates.extend(original["updates"])
            if env is None:env=run.world(original["case"],protocol)
            fees=env.cost["holding_weight"]*env.cost["resource_normalizer"]/env.N*env.spec[:,None,:]/env.capacity[None,:,:]
            occupancy=np.asarray([np.unpackbits(np.frombuffer(bytes.fromhex(r["active_matrix"]),dtype=np.uint8))
                                  .reshape(28,32) for r in original["rows"]])
            split=np.einsum("tkn,knc->tc",occupancy,fees)
            run.require(np.allclose(split.sum(1),summary["holding_cost"],atol=1e-13),"Exact holding split")
            summary.update(holding_ram=split[:,0].tolist(),holding_ssd=split[:,1].tolist(),
                           later_switch=[r["switch_cost"] if r["action"]!="BOOTSTRAP" else 0. for r in original["rows"]])
        elif phase.endswith(".2") or phase.startswith("random"):
            data["extra"][phase]=metrics
            raw["extra"][phase]=summary
        else:
            n=phase[4:].split(".")[0]
            data["eval"].setdefault(n,[]).append(metrics)
            raw["eval"].setdefault(n,[]).append(summary)
        if metrics["finished"]:
            name=original["case"]["id"]
            run.require(requests.setdefault(name,metrics["request_hash"])==metrics["request_hash"],
                        "Exogenous pairing across all initialization and architecture identities")
    return data,raw,audit,updates


def report():
    seal,end=(run.mature.read(run.ROOT/f"{x}.json") for x in ("seal","completion"))
    probe_file=run.ROOT/"probe.json"
    probes=run.mature.read(probe_file) if probe_file.exists() else {}
    target=run.ROOT/"publication"
    figures=target/"figures"
    figures.mkdir(parents=True,exist_ok=True)
    metrics,raw,manifest,updates,panels,comparisons={},{},{},{},{},{}
    requests={}
    for seed in run.SEEDS:
        s=str(seed)
        metrics[s],raw[s],manifest[s],updates[s]={},{},{},{}
        for arm in run.ARMS:
            metrics[s][arm],raw[s][arm],manifest[s][arm],updates[s][arm]=read_job(seed,arm,requests)
        comparisons[s]=prior.compare(metrics[s])
        for first,second in (("B","A"),("C","B")):
            a,b=(metrics[s][x]["eval"].get("504",[]) for x in (first,second))
            if len(a)==len(b)==2:comparisons[s][first+"_vs_"+second]=[prior.difference(x,y) for x,y in zip(b,a,strict=True)]
        plot_groups={a:metrics[s][a] for a in run.ARMS}
        prior.draw(seed,raw[s],plot_groups,figures)
        graph_diagnostics(seed,updates[s],raw[s],figures)
        panels[s]=shared_panel(seed,metrics[s])
    probe_plot(probes,figures)
    for name,data in dict(metrics=metrics,raw_series=raw,manifest=manifest,updates=updates,value_panel=panels,
                         comparisons=comparisons,probe=probes,verification=dict(seal=seal,completion=end,common_request_hash=requests)).items():
        run.write(target/f"{name}.json",data)
    review(target,seal,end,metrics,comparisons,probes)
    handoff=run.DOC/"AI_RESEARCH_REVIEW.md"
    shutil.copytree(target,run.DOC,dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns(handoff.name) if handoff.exists() else None)
    print("Published research/DST_STABLE_DS/AI_RESEARCH_REVIEW.md",flush=True)


def review(output,seal,end,metrics,comparison,probes):
    lines=["# 共同需求下从零学习的图 Actor–Critic","",
        f"执行源码 `{seal['source']}`。正式完成 {end['completed']:,} GS，耗时 {end['seconds']:.1f} 秒。"
        f"历史探针预算和实际完成量见 [探针账本](probe.json)。EXP116 保持正式基准，T 固定周期。",
        "",
        "A 保留原宏观条件基线与优势偏移，B 用独立双分量图 Critic，C 另给 Actor 提供乘子条件。"
        "三组从零共同训练 D 和原局部信用 S。两个初始化共享训练和评估的外生请求与各类探索随机身份。"
        "初始模型、目标网络、空优化器和空 Replay 已核验。[数学与封存协议](PROTOCOL.md)",
        "","| 种子 | 组 | 实际训练 GS | 实际 D 更新 | 实际 S 更新 | 状态 |",
        "|---|---|---:|---:|---:|---|"]
    for s,groups in metrics.items():
        for arm,item in groups.items():
            d=item.get("done",{})
            state=d.get("final",{})
            counts=d.get("attempted",item.get("failure",{}).get("attempted",{}))
            lines.append(f"| {s} | {arm} | {counts.get('train','缺失')} | {state.get('d_updates','缺失')} | "
                         f"{state.get('s_updates','缺失')} | {d.get('stop') or ('完成' if d else '工程失败')} |")
    lines.extend(["","## 冻结独立评价","",
        "| 初始化 | 组 | 检查点 | 需求 | 原始 Reward | 完成 E2E ms | 惩罚 E2E ms | P99 ms | 持有 | 后续切换 | 总费 | 截尾／丢弃／残留／严重 |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|"])
    for s,groups in metrics.items():
        for arm,item in groups.items():
            assessments=[(n,label,d) for n,rows in item["eval"].items() for label,d in zip(("增长","下降"),rows)]
            assessments+= [("504","区域波动" if k.endswith(".2") else "增长（随机）",d) for k,d in item["extra"].items()]
            for n,name,d in assessments:
                m=d["metrics"]
                delay=" | ".join(f"{m[k]*1000:.2f}" if m[k] is not None else "缺失" for k in ("task_e2e","task_penalized","p99"))
                costs=" | ".join(f"{m[k]:.4f}" for k in ("holding","switch","total"))
                risk="/".join(str(m[k]) for k in ("censored","dropped","terminal","severe"))
                lines.append(f"| {s} | {arm} | {n} | {name} | {m['reward_sum']:.3f} | {delay} | {costs} | {risk} |")
    lines.extend(["","## 同状态高斯诊断",""])
    for b in probes.get("samples",[]):
        lines.append(f"- 历史 {b['seed']} GS{b['gs']} 冻结状态的 5 个策略动作全部留存，"
                     "两周期持有费及请求加权惩罚时延见[对照图](figures/same-state-gaussian.png)。")
    lines.extend(["","## 原始曲线及研究证据",""])
    for s,ds in comparison.items():
        for a,v in ds.items():
            delay="／".join(f"{r['task_penalized']*1000:+.2f}" for r in v)
            reward="／".join(f"{r['reward_sum']:+.3f}" for r in v)
            lines.append(f"- {s} {a} 在增长／下降的惩罚 E2E 差为 {delay} ms，原始 Reward 差为 {reward}。"
                         "组内差值按最终相对初始化。")
        lines.append(f"- {s} [原始训练](figures/{s}-training.png) · [冻结评价](figures/{s}-evaluation.png) · [价值、梯度及 KL](figures/{s}-critic-actor.png)")
    lines.extend(["","[逐轨迹指标](metrics.json) · [全部原始训练点](raw_series.json) · [真实更新诊断](updates.json) · "
                  "[共同样本价值面板](value_panel.json) · [预算与封存](verification.json) · [本机原始账本及模型 SHA256](manifest.json)",""])
    (output/"AI_RESEARCH_REVIEW.md").write_text("\n".join(lines),encoding="utf8")
