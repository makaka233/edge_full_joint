"""Publish paired physical results without copying checkpoints or request ledgers."""
from pathlib import Path
import shutil

import numpy as np
from scipy.stats import spearmanr

from scripts import dst_cost_d as run
from scripts import dst_graph_d_report as view


DEMANDS=("Growth","Decline")

def entry(path):
    return dict(path=path.as_posix(),sha256=run.mature.sha(path))


def dimensions(env,z):
    rows=z["rows"]
    active=np.asarray([run.cf.matrix(r["active_matrix"]) for r in rows])
    dispatch=np.asarray([r["dispatch_counts_by_stage_node"] for r in rows])
    run.require(not dispatch[~active].any(),"Uninstalled S destination")
    components=np.einsum("tkn,knc->tc",active,run.holding_components(env))
    run.require(np.allclose(components.sum(1),[r["holding_cost"] for r in rows],rtol=1e-13,atol=1e-15),
                "Exact RAM/SSD holding ledger")
    score=view.extract(z)
    score.update(holding_ram=float(components[:,0].sum()),holding_ssd=float(components[:,1].sum()),
        delay=sum(r["delay_cost"] for r in rows),initial=z["metrics"]["initial"],
        never_selected_holding=float(np.sum(run.holding_components(env).sum(2)*active.sum(0)*(dispatch.sum(0)==0))),
        dispatch=dispatch.sum(0).tolist(),stage_mean_replicas=active.sum(2).mean(0).tolist(),
        node_mean_resources=(np.einsum("tkn,kc->tnc",active,env.spec).mean(0)).tolist(),
        node_capacity=np.asarray(env.capacity).tolist(),d_updates=z["d_updates"],
        median_infer_decode_ms=1000*float(np.median([r["inference_seconds"]+r["decode_seconds"] for r in rows])))
    run.require(np.isclose(score["reward_sum"],-score["delay"]-score["holding"]-score["initial"]-score["switch"],
                           rtol=1e-12,atol=1e-9),"Raw reward decomposition")
    trace={k:[sum(r["active_replicas"]) if k=="replicas" else r[k] for r in rows] for k in view.TRAIN}
    trace.update(holding_ram=components[:,0].tolist(),holding_ssd=components[:,1].tolist(),
                 **{k:[r[k] for r in rows] for k in ("delay_cost","switch_cost","p99")})
    if "cost_action" in rows[0]:
        trace["cost"]=[r["cost_action"]|dict(
            rank_norm=float(np.linalg.norm(run.preference(np.asarray(r["d_latent"][:212])))),
            stage_redundancy=np.asarray(r["d_latent"][8:92]).reshape(28,3)[:,2].tolist())
            for r in rows]
        score["mean_cost_coefficient"]=float(np.mean([a["coefficient"] for a in trace["cost"]]))
    return score,trace


def differences(a,b):
    out={k:b[k]-a[k] for k in ("reward_sum","delay","holding","holding_ram","holding_ssd","initial","switch","total",
                              "censored","dropped","terminal","severe","replica_mean","cpu_peak","link_peak")}
    out.update({k+"_ms":1000*(b[k]-a[k]) for k in ("task_e2e","task_penalized","p95","p99")})
    out["holdings_quantity"]=(b["replica_mean"]-a["replica_mean"])*(
        a["holding"]/a["replica_mean"]+b["holding"]/b["replica_mean"])/2
    out["holdings_placement_mix"]=out["holding"]-out["holdings_quantity"]
    run.require(abs(out["reward_sum"]+sum(out[k] for k in ("delay","holding","initial","switch")))<1e-8,
                "Paired reward accounting")
    return out


def figures(seed,raw,result,folder):
    fig,axes=view.plt.subplots(8,1,sharex=True,figsize=(12,15),layout="constrained")
    keys=("reward_raw","e2e_completed","e2e_penalized","holding_ram","holding_ssd","replicas")
    labels=("Raw Reward","Completed E2E (ms)","Penalized E2E (ms)","RAM holding","SSD holding","Replicas",
            "Cost coefficient","Global redundancy latent")
    for i,ax in enumerate(axes):
        ax.set_ylabel(labels[i])
        ax.axvline(168.5,ls=":",color="#555555")
        ax.grid(alpha=.18)
        for arm in ("A","B"):
            t=raw[arm]["train"]
            if i<6:
                y=np.asarray(t[keys[i]])*(1000 if i in (1,2) else 1)
            elif arm=="B":
                y=[z[("coefficient","original_global_redundancy")[i-6]] for z in t["cost"]]
            else:
                continue
            ax.plot(range(1,169),y[:168],lw=.9,color=view.COLORS[arm],label=arm)
            ax.plot(range(169,257),y[168:],lw=.9,color=view.COLORS[arm])
    axes[0].legend()
    axes[-1].set_xlabel("Main training GS")
    fig.suptitle(f"Seed {seed} | unmodified training observations")
    view.save(fig,folder/f"{seed}-training.png")
    fig,axes=view.plt.subplots(3,2,figsize=(11,8),sharex=True,layout="constrained")
    for i,(key,label) in enumerate((("reward_sum","Total raw Reward"),("task_penalized","Penalized E2E (ms)"),("holding","Holding"))):
        for j,name in enumerate(DEMANDS):
            ax=axes[i,j]
            for arm in ("A","B","C"):
                points=result[arm]["eval"]
                y=[z[j][key]*(1000 if i==1 else 1) for z in points.values()]
                ax.plot(list(map(int,points)),y,"o-",label=arm,color=view.COLORS[arm])
            ax.set_ylabel(label)
            ax.grid(alpha=.2)
            if i==0:
                ax.set_title(name)
                ax.legend()
            if i==2:
                ax.set(xticks=(0,16,32),xlabel="Actual D optimizer updates")
    fig.suptitle(f"Seed {seed} | frozen holdout evaluation")
    view.save(fig,folder/f"{seed}-evaluation.png")
    fig,axes=view.plt.subplots(1,2,figsize=(10,4.5),layout="constrained")
    for j,name in enumerate(DEMANDS):
        ax=axes[j]
        for arm in ("A","B","C"):
            v=result[arm]["eval"]["32"][j]
            ax.scatter(v["total"],1000*v["task_penalized"],label=arm,color=view.COLORS[arm])
        ax.set(title=name,xlabel="Total deployment cost",ylabel="Penalized E2E (ms)")
        ax.grid(alpha=.2)
        ax.legend()
    fig.suptitle(f"Seed {seed} | final cost and latency")
    view.save(fig,folder/f"{seed}-tradeoff.png")


def analyze():
    seal,end,mechanism=(run.mature.read(run.ROOT/f"{x}.json") for x in ("seal","completion","mechanism"))
    run.require(end["attempted"]==run.FORMAL and end["completed"]==sum(run.FORMAL.values()) and not end["failed"],
                "Incomplete formal experiment")
    p=run.mature.read(run.PROTOCOL)
    staging=run.ROOT/"publication"
    folder=staging/"figures"
    folder.mkdir(parents=True,exist_ok=True)
    summary,raw,manifest,diag,delta={},{},{},{},{}
    for seed in run.SEEDS:
        sid=str(seed)
        summary[sid],raw[sid],manifest[sid],delta[sid]={},{},{},{}
        identity,boot={},{}
        for arm in ("A","B","C"):
            prior=seal["reused"][sid][arm] if arm=="A" else None
            target=run.ROOT/f"{seed}.{arm}"
            done=run.mature.read(target/"done.json")
            updates=[]
            model=dict(train=[],eval={n:[] for n in (("32",) if arm=="C" else ("0","16","32"))},updates=updates)
            curves=dict(train={},eval={})
            files={}
            phase_map={f"eval{n}.{i}":target/f"eval{n}.{i}.json" for n in model["eval"] for i in range(2)}
            if arm!="C":
                phase_map.update({f"train{i}":Path(prior["results"][f"train{i}"]["path"]) if prior else target/f"train{i}.json"
                                  for i in range(2)})
            for phase,path in phase_map.items():
                data=run.mature.read(path)
                is_train=data["training"]
                label=phase if is_train else f"heldout.{phase[-1]}"
                token=data["all_requests_hash"]
                run.require(identity.setdefault(label,token)==token and data["s_before"]==data["s_after"] and
                            (is_train or data["d_before"]==data["d_after"]),"Frozen and paired evaluation")
                if phase in ("train0","eval0.0","eval0.1"):
                    first=data["rows"][0]
                    token=run.fp((first["d_mean"][:212],first["d_latent"][:212],first["decoder_seed"]))
                    run.require(boot.setdefault(phase,token)==token,"Paired original motion at initialization")
                env=run.world(data["case"],p["candidate"])
                score,trace=dimensions(env,data)
                files[phase]=entry(path)
                if is_train:
                    model["train"].append(score)
                    updates.extend(data["updates"])
                    for k,v in trace.items():
                        curves["train"].setdefault(k,[]).extend(v)
                else:
                    model["eval"][phase[4:].split(".")[0]].append(score)
                    curves["eval"][phase]=trace
            run.require([u["update"] for u in updates]==(list(range(1,33)) if arm!="C" else []),
                        "Actual optimizer update count")
            summary[sid][arm],raw[sid][arm]=model,curves
            manifest[sid][arm]=dict(results=files,checkpoints=done["checkpoints"],attempts=entry(target/"attempts.jsonl"))
            if prior:
                manifest[sid][arm]["historical_attempts"]=prior["attempts"]
        arms=summary[sid]
        for other in ("A","C"):
            delta[sid][f"B-{other}"]=[differences(x,y) for x,y in zip(arms[other]["eval"]["32"],arms["B"]["eval"]["32"],strict=True)]
        rows=raw[sid]["B"]["train"]["cost"]
        coefficient=np.asarray([a["coefficient"] for a in rows])
        correlation=spearmanr(coefficient,[a["original_global_redundancy"] for a in rows]).statistic
        grad=[u["cost_head"] for u in arms["B"]["updates"]]
        diag[sid]=dict(zero_fraction=float(np.mean(coefficient==0)),coefficient_median=float(np.median(coefficient)),
            coefficient_max=float(coefficient.max()),redundancy_spearman=float(correlation) if np.isfinite(correlation) else None,
            head_updates=sum(u["parameter_change"]>0 for u in grad),
            head_median_after_clip=float(np.median([u["gradient_after_clip"] for u in grad])),
            median_inference_decode_ratio=float(np.median([x["median_infer_decode_ms"]/y["median_infer_decode_ms"]
                for x,y in zip(arms["B"]["eval"]["32"],arms["A"]["eval"]["32"],strict=True)])),
            final_eval_cost_coefficient=[x["mean_cost_coefficient"] for x in arms["B"]["eval"]["32"]],
            matched_requests=identity,matching_initial_common_action=boot,
            never_selected_holding={a:[v["never_selected_holding"] for v in m["eval"]["32"]] for a,m in arms.items()})
        figures(seed,raw[sid],arms,folder)
    gates=view.promote(summary,"B","A",seal["thresholds"])
    for seed,g in gates.items():
        g["inference_decode_ok"]=diag[seed]["median_inference_decode_ratio"]<=seal["thresholds"]["max_median_inference_decode_ratio"]
        g["pass_gate"]=g["pass_gate"] and g["inference_decode_ok"]
    for k,v in dict(metrics=summary,raw_series=raw,manifest=manifest,diagnostics=diag,
                    comparison=dict(gates=gates,deltas=delta),mechanism=mechanism,verification=dict(
                    source=seal["source"],counts=end,mechanism=seal["mechanism"],registered=seal["registered"],
                    assets=seal["inputs"],sources=seal["sources"],h_ref=seal["h_ref"],cases=seal["cases"],
                    zero_gs=seal["checks"],thresholds=seal["thresholds"],physical_limit=seal["physical_limit"])).items():
        run.write(staging/f"{k}.json",v)
    return staging,seal,end,summary,gates,delta,diag


def report():
    staging,seal,end,summary,gates,delta,diag=analyze()
    lines=["# Agent-D 成本感知部署动作",
           "",
           f"执行源码 `{seal['source']}`。正式 1,408 GS，墙钟 {end['seconds']:.1f} 秒。"
           f"机制检查 48 GS，同状态前缀恢复 {seal['mechanism']['prefix']} GS。",
           "A 复用 DST_CF_D 原策略梯度训练。B 每种子从零完成 256 GS、32 次 D 更新。"
           "C 是已有反事实基线模型的冻结参考。本轮 D 的训练及评价均使用固定 2 小时安装和冻结成熟 S。",
           "",
           "[模型、概率、费用、物理口径与复现](PROTOCOL.md)",
           "",
           "## 冻结独立评价",
           "",
           "时延单位为毫秒，惩罚 E2E 和分位数包含评分截尾。",
           "",
           "| 种子 | 组 | D 更新 | 需求 | 原始 Reward 总和 | 完成 E2E | 惩罚 E2E | P95 | P99 | RAM | SSD | 初装 | 后续切换 | 截尾／丢弃／残留／严重 |",
           "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for seed,arms in summary.items():
        for arm,m in arms.items():
            for n,cases in m["eval"].items():
                for demand,r in zip(DEMANDS,cases,strict=True):
                    delay=" | ".join(f"{r[k]*1000:.3f}" for k in ("task_e2e","task_penalized","p95","p99"))
                    cost=" | ".join(f"{r[k]:.4f}" for k in ("holding_ram","holding_ssd","initial","switch"))
                    risk="/".join(str(r[k]) for k in ("censored","dropped","terminal","severe"))
                    lines.append(f"| {seed} | {arm} | {n} | {demand} | {r['reward_sum']:.3f} | {delay} | {cost} | {risk} |")
    lines.extend(["","## 逐种子验收","",
                  "| 种子 | B−A 惩罚 E2E | B−A P99 | 持有费降幅 | B−A Reward | B−初始化 Reward | 结论 |",
                  "|---|---|---|---:|---:|---:|---|"])
    for seed,g in gates.items():
        e,p=(", ".join(f"{v:+.3f}" for v in g[k]) for k in ("e2e_delta_ms","p99_delta_ms"))
        lines.append(f"| {seed} | {e} | {p} | {g['holding_reduction_pct']:+.2f}% | {g['reward_delta']:+.3f} | "
                     f"{g['change_since_init_reward']:+.3f} | {'通过' if g['pass_gate'] else '未通过'} |")
    lines.extend(["","## 原始 Reward 分解","",
                  "下表四项贡献之和等于 Reward 的变化。时延贡献直接使用实际逐 GS 时延扣分。",
                  "",
                  "| 种子 | 需求 | 比较 | 时延贡献 | 持有贡献 | 初装贡献 | 切换贡献 | Reward 差 |",
                  "|---|---|---|---:|---:|---:|---:|---:|"])
    for seed,pairs in delta.items():
        for name,ds in pairs.items():
            for demand,d in zip(DEMANDS,ds,strict=True):
                contributions=" | ".join(f"{-d[k]:+.4f}" for k in ("delay","holding","initial","switch"))
                lines.append(f"| {seed} | {demand} | {name} | {contributions} | {d['reward_sum']:+.4f} |")
    lines.extend(["","## 成本动作及原始数据",""])
    for seed,d in diag.items():
        lines.append(f"- {seed} 的成本系数为零比例 {d['zero_fraction']:.1%}，成本输出头改变 {d['head_updates']} 次。"
                     f"原有冗余潜变量与成本系数的 Spearman 相关为 {d['redundancy_spearman']}。"
                     f"最终冻结推理加解码的耗时倍率为 {d['median_inference_decode_ratio']:.3f}。"
                     f" [训练](figures/{seed}-training.png) · [冻结评价](figures/{seed}-evaluation.png) · [成本和时延](figures/{seed}-tradeoff.png)")
    lines.extend(["","[逐轨迹指标](metrics.json) · [逐 GS 数据](raw_series.json) · [判定和差值](comparison.json) · "
                  "[控制量诊断](diagnostics.json) · [同状态物理对照](mechanism.json) · [物理预算和输入封存](verification.json) · "
                  "[原始账本和模型位置及 SHA256](manifest.json)",""])
    (staging/"AI_RESEARCH_REVIEW.md").write_text("\n".join(lines),encoding="utf-8")
    shutil.copytree(staging,run.DOC,dirs_exist_ok=True)
    print("Published research/DST_COST_D/AI_RESEARCH_REVIEW.md",flush=True)
