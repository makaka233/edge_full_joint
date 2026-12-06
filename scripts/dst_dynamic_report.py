"""Summarize all paired timing trajectories from the sealed run and archives."""
from itertools import combinations
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

from scripts import dst_dynamic as run
from scripts.dst_fixed4_report import PLOT_KEYS, sensitivity


COLORS = dict(fixed2="#2363a2", fixed4="#bb591a", KEEP="#5a4e77", learned="#387641")
CN = dict(stable="稳定", grow="增长", decline="下降", fluctuate="区域波动")
LABELS = ("Original reward", "Completed E2E (ms)", "Penalized E2E (ms)", "P99 (ms)",
          "RAM/SSD holding cost", "Switch cost (incl. first install)")
FIELDS = ("requests", "completed", "task_e2e", "task_penalized", "p95", "p99", "censored", "dropped",
          "terminal", "severe", "worst_reward", "reward_sum", "holding", "initial", "switch", "total",
          "redeploy", "keep", "changes", "cpu_peak", "link_peak", "cpu_end", "link_end")


def metrics(source):
    z = {k: source.get(k) for k in FIELDS}
    if z["dropped"] is None and z["completed"] == z["requests"] and z["censored"] == 0:
        z["dropped"] = 0
    intervals = source.get("holding_intervals", {})
    for k in ("change_periods", "command_periods", "complete_hours"):
        z[k] = intervals.get(k, ([1] if k != "complete_hours" else []) if z["changes"] == 0 else None)
    z["switch_pct_of_total"] = 100 * z["switch"] / z["total"]
    return z


def usage(rows, fees):
    if not all("dispatch_stage_node" in r and "active_matrix" in r for r in rows):
        return None
    uses, residence = np.zeros((28, 32), int), np.zeros((28, 32), int)
    idle_cost, total = 0., 0.
    for r in rows:
        active = run.unpack(r["active_matrix"])
        count = np.zeros((28, 32), int)
        for k, n, c in r["dispatch_stage_node"]:
            count[k,n] += c
        run.require(not count[~active].any() and count.sum() == r["s_decisions"] + r.get("drain_decisions", 0),
                    "Stage-node counts disagree with the real decisions")
        uses += count
        residence += active
        idle_cost += float(np.sum(fees * active * (count == 0)))
        total += r["holding_cost"]
    never = (residence > 0) & (uses == 0)
    cost = residence * fees * never
    ranked = sorted(((float(cost[k,n]), int(k), int(n), int(residence[k,n])) for k,n in np.argwhere(never)), reverse=True)
    return dict(decisions=int(uses.sum()), never_selected_stage_nodes=int(never.sum()),
        ever_installed_stage_nodes=int((residence > 0).sum()), never_selected_holding=float(cost.sum()),
        never_selected_holding_pct=100 * float(cost.sum()) / total,
        zero_dispatch_replica_gs_holding=idle_cost, zero_dispatch_replica_gs_pct=100 * idle_cost / total,
        most_expensive_never_selected=[dict(cost=c, stage=k, node=n, installed_gs=g) for c,k,n,g in ranked[:8]])


def points(rows, archived):
    gs = [r["period"] for r in rows]
    run.require(gs == list(range(1, 169)), "Incomplete original series")
    z = dict(gs=gs, **{k: [r[fields[int(archived)]] for r in rows] for k,fields in PLOT_KEYS.items()})
    for key, source in (("replicas","active_replicas"),("ram_ssd","ram_ssd_used"),("added","added_replicas"),
                        ("removed","removed_replicas"),("requests","requests"),("censored","censored"),("dropped","drops")):
        z[key] = [r.get(key if archived else source) for r in rows]
    for key, source in (("cpu_pending","cpu"),("link_pending","wired")):
        z[key] = [r[key] if archived else sum(v["work_pending"] for v in r[source]) for r in rows]
    return z


def save(fig, path):
    fig.savefig(path, dpi=135)
    plt.close(fig)


def time_plot(path, seed, mode, series):
    fig, axes = plt.subplots(3, 2, figsize=(13,9), sharex=True, layout="constrained")
    for ax, key, label in zip(axes.flat, PLOT_KEYS, LABELS, strict=True):
        for arm, s in series.items():
            values = [1000 * v if v is not None else np.nan for v in s[key]] if key in ("complete","penalty","p99") else s[key]
            ax.plot(s["gs"], values, color=COLORS[arm], lw=.95, label=arm)
        ax.set_ylabel(label)
        ax.set_xlim(1,168)
        ax.grid(alpha=.2)
    axes[0,0].legend(ncol=4, fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("Decision period (GS)")
    fig.suptitle(f"{mode} | seed {seed} | frozen matched D/S")
    save(fig, path)


def aggregate_plots(folder, panel, demand):
    x = np.arange(4)
    fig, axes = plt.subplots(1,2,figsize=(12,4.5),layout="constrained")
    for ax, seed in zip(axes, run.SEEDS, strict=True):
        cases = [panel[run.case_id(seed,i)]["metrics"] for i in range(4)]
        for j,(arm,color) in enumerate(COLORS.items()):
            ax.bar(x+(j-1.5)*.18,[1000*m[arm]["task_penalized"] for m in cases],width=.17,color=color,label=arm)
        ax.set(xticks=x, xticklabels=run.MODES, title=str(seed), ylabel="Request-weighted penalized E2E (ms)")
        ax.legend(ncol=2)
    save(fig,folder/"fig09-mean-e2e.png")
    fig, axes = plt.subplots(1,2,figsize=(15,5),layout="constrained")
    for ax, seed in zip(axes,run.SEEDS,strict=True):
        m = [panel[run.case_id(seed,i)]["metrics"][a] for i in range(4) for a in COLORS]
        pos = [5*i+j for i in range(4) for j in range(4)]
        bottom = np.zeros(len(m))
        for k,label,color in (("initial","First install","#48698d"),("holding","RAM/SSD holding","#b1c4d7"),
                              ("switch","Later switches","#ce6f39")):
            v = [a[k] for a in m]
            ax.bar(pos,v,bottom=bottom,color=color,label=label)
            bottom += v
        ax.set_xticks(pos,["2h","4h","KEEP","T"]*4,rotation=40)
        ax.set(title=str(seed), ylabel="Deployment cost", xlabel="Stable | Grow | Decline | Fluctuate")
        ax.legend(fontsize=8)
    save(fig,folder/"fig10-cost-components.png")
    fig, axes = plt.subplots(8,5,figsize=(19,16),sharex=True,layout="constrained")
    gs = range(1,169)
    titles = ("Active users","Users by region","Requests / GS","Hot service ID","Completed E2E (ms)")
    for r,(key,z) in enumerate(demand.items()):
        values = (z["active_users"],np.array(z["region_users"]).T,z["requests"],z["hot_service"],
                  [1000*v if v is not None else np.nan for v in z["completed_e2e"]])
        for c,(ax,y) in enumerate(zip(axes[r],values,strict=True)):
            if c==1:
                ax.stackplot(gs,*y,labels=["R0","R1","R2","R3"])
                if r==0:
                    ax.legend(fontsize=7,ncol=2,loc="lower right")
            else:
                ax.plot(gs,y,lw=.85,drawstyle="steps-post" if c==3 else "default")
            ax.plot(z["changes"],[1.]*len(z["changes"]),linestyle="none",marker="|",markersize=6,color="#a62420",
                    transform=ax.get_xaxis_transform(),clip_on=False)
            if r==0:
                ax.set_title(titles[c])
            if c==0:
                ax.set_ylabel(f"{key[:8]}\n{z['mode']}")
            if r==7:
                ax.set_xlabel("GS")
    fig.suptitle("Learned timing | Red marks indicate actual deployment changes")
    save(fig,folder/"fig11-demand-and-redeploy.png")
    fig, axes = plt.subplots(2,4,figsize=(15,7.5),layout="constrained")
    for si,seed in enumerate(run.SEEDS):
        for i,mode in enumerate(run.MODES):
            ax=axes[si,i]
            for arm,m in panel[run.case_id(seed,i)]["metrics"].items():
                ax.scatter(m["total"],1000*m["task_penalized"],color=COLORS[arm],label=arm)
            ax.ticklabel_format(useOffset=False)
            ax.set(title=f"{seed} | {mode}",xlabel="Total deployment cost",ylabel="Penalized E2E (ms)")
    axes[0,0].legend(fontsize=7,ncol=2)
    save(fig,folder/"fig12-cost-e2e.png")


def deltas(a,b):
    return {k: (a[k]-b[k]) * (1000 if k in ("task_e2e","task_penalized","p99") else 1)
            for k in ("task_e2e","task_penalized","p99","reward_sum","holding","switch","total",
                      "censored","dropped","severe","cpu_peak","link_peak")}


def markdown(panel, seal, done):
    lines = ["# 动态需求下冻结 D/S 的部署时机对照", "",
        "EXP116 是唯一正式基准。冻结 EXP115 成熟 last 的 D/S/T。两种子各四类需求，比较相同初装和外生请求下的四种部署时机。"
        "每 GS 按 2 小时尺度改变需求并推进 24 秒代表性事件。[执行协议](PROTOCOL.md)", "",
        "## 主要发现", ""]
    dynamic = [g for g in panel.values() if g["mode"] != "stable"]
    paired = [(g,max(("fixed2","fixed4"),key=lambda a:g["metrics"][a]["reward_sum"])) for g in dynamic]
    wins = [(g,a) for g,a in paired if g["metrics"][a]["task_penalized"] < g["metrics"]["KEEP"]["task_penalized"]
            and g["metrics"][a]["reward_sum"] > g["metrics"]["KEEP"]["reward_sum"]]
    labels = "、".join(f"{g['seed']} {CN[g['mode']]}（{a}）" for g,a in wins) or "无"
    saves = [sum(g["metrics"]["learned"]["switch"] < g["metrics"][a]["switch"] for g in panel.values()) for a in ("fixed2","fixed4")]
    lines.extend([f"- 六条动态配对中，按累计 Reward 较高者取固定周期的描述性参考后，{len(wins)} 条相对 KEEP 同时降低惩罚 E2E 并提高 Reward。对应轨迹为 {labels}。",
        f"- 八组配对中，学习型 T 相对 fixed2 有 {saves[0]}/8 组切换费更低，相对 fixed4 有 {saves[1]}/8 组切换费更低。", "",
        "## 执行与证据", "",
        f"执行提交 {seal['source_sha']}。新增 {len(seal['jobs'])} 条，复用 {32-len(seal['jobs'])} 条。"
        f"本轮完成 {done['completed']}/{done['attempted']} GS，另计 {done['tail_seconds']} 秒原尾窗，墙钟 {done['wall_seconds']:.1f} 秒。"
        "所有新增任务 D/S/T 优化步骤为零，完整冻结状态、请求身份和资源守恒已核验。",
        "", "历史 fixed2 与学习型 T 来自 EXP115。稳定 fixed4 和 KEEP 分别来自 DST_FIXED4 和 EXP122。"
        "完整账本在原执行主机项目根目录下，清单给出文件路径和 SHA256。PowerShell 可对清单路径使用 Get-FileHash -Algorithm SHA256。"
        "EXP122 稳定 KEEP 的完整本地请求账本缺失，归档保存匹配的有序请求哈希和逐 GS 数值。"
        "[源码、模型、需求及原始文件清单](evidence/manifest.json) · [执行和冻结审计](evidence/verification.json)", "",
        "## 32 条轨迹的性能与可靠性", "",
        "时延单位毫秒。惩罚 E2E 及尾部按全部请求计权。严重负峰沿用原始 Reward ≤ −20。", "",
        "| 种子 | 需求 | 策略 | 请求／完成 | 完成 E2E | 惩罚 E2E | P95 | P99 | 截尾／丢弃／严重 | 最差 Reward | 累计 Reward | CPU／有线峰值积压 |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for g in panel.values():
        for a,m in g["metrics"].items():
            lines.append(f"| {g['seed']} | {CN[g['mode']]} | {a} | {m['requests']}／{m['completed']} | "
                f"{1000*m['task_e2e']:.3f} | {1000*m['task_penalized']:.3f} | {1000*m['p95']:.3f} | {1000*m['p99']:.3f} | "
                f"{m['censored']}／{m['dropped']}／{m['severe']} | {m['worst_reward']:.3f} | {m['reward_sum']:.3f} | {m['cpu_peak']:.3f}／{m['link_peak']:.3f} |")
    lines.extend(["", "## 部署费、动作与实际选择", "",
        "| 种子 | 需求 | 策略 | 初装 | 持有 | 后续切换 | 总费用 | 切换占比 | KEEP／命令／真实变化 | 从未获选落点的持有费占比 |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|"])
    for g in panel.values():
        for a,m in g["metrics"].items():
            u=g["usage"][a]
            unused=f"{u['never_selected_holding_pct']:.2f}%" if u else "未记录"
            lines.append(f"| {g['seed']} | {CN[g['mode']]} | {a} | {m['initial']:.6f} | {m['holding']:.6f} | {m['switch']:.6f} | "
                         f"{m['total']:.6f} | {m['switch_pct_of_total']:.3f}% | {m['keep']}／{m['redeploy']}／{m['changes']} | {unused} |")
    lines.extend(["", "从未获选按该落点实际部署时间和原持有费用计算，仍可能有备份价值。旧稳定 fixed4 和 EXP122 KEEP 缺少阶段—节点选择记录。"
        "机器可读文件包含完整部署间隔、未使用落点和全部六种配对差值。[指标及配对差值](evidence/comparison.json)", "",
        "## 学习型 T 的时延敏感性", "",
        "差值为学习型 T 减参考策略的平均惩罚 E2E。结论限于描述性容忍值，正式 δ 尚未批准。", "",
        "| 种子 | 需求 | 参考 | 惩罚 E2E 差（ms） | 0 ms | 5 ms | 10 ms | 参考时延 1% |",
        "|---|---|---|---:|---|---|---|---|"])
    for g in panel.values():
        for a,s in g["sensitivity"].items():
            y = ["是" if item["within"] else "否" for item in s["thresholds"].values()]
            lines.append(f"| {g['seed']} | {CN[g['mode']]} | {a} | {s['penalized_delta_ms']:+.3f} | "
                         f"{y[0]} | {y[1]} | {y[2]} | {y[3]}（{s['thresholds']['1pct']['threshold_ms']:.3f} ms） |")
    lines.extend(["", "## 逐配对原始图表", "", "| 种子 | 稳定 | 增长 | 下降 | 区域波动 |", "|---|---|---|---|---|"])
    for si,seed in enumerate(run.SEEDS):
        refs = " | ".join(f"[图 {1+si*4+i}](figures/fig{1+si*4+i:02d}-{seed}-{mode}.png)" for i,mode in enumerate(run.MODES))
        lines.append(f"| {seed} | {refs} |")
    lines.extend(["", "[图 9 平均惩罚时延](figures/fig09-mean-e2e.png) · [图 10 部署费用构成](figures/fig10-cost-components.png) · "
        "[图 11 需求与实际重部署](figures/fig11-demand-and-redeploy.png) · [图 12 时延和费用](figures/fig12-cost-e2e.png) · "
        "[原始曲线和需求逐点数据](evidence/raw_series.json)", "",
        "全程冻结对照只能证明策略整体表现。单个 D 候选的物理收益及 D/S 的独立贡献需要同状态干预验证。"
        "目前结果也不能验证随机初始化的联合训练收敛。", ""])
    return "\n".join(lines)


def report(publish):
    seal, done = (run.mature.read(run.ROOT/f"{k}.json") for k in ("seal","completion"))
    run.require(done["attempted"] == done["completed"] == seal["physical_limit"]
                and done["source_sha"] == seal["source_sha"] and not done["failed"],"Incomplete panel")
    keep_m = run.frozen.archived("physical_light_evidence")["records"]
    keep_r = run.frozen.archived("physical_raw_series")
    figures = run.ROOT/"figures"
    figures.mkdir(exist_ok=True)
    p = run.mature.read(run.mature.ROOT/"protocol.json")
    panel, manifest, raw, demand, audit = {}, {}, {}, {}, {}
    for slot,(key,entry) in enumerate(seal["cases"].items(),1):
        case = entry["case"]
        env = run.mature._world(case,p["candidate"])
        fees = (env.cost["holding_weight"] * env.cost["resource_normalizer"] / env.N *
                (env.spec[:,None,:]/env.capacity[None,:,:]).sum(2))
        stats, sources, traces, uses = {}, {}, {}, {}
        for arm in run.POLICIES:
            item = entry["arms"][arm]
            if item["origin"] == "EXP122":
                archive = keep_m[item["key"]]
                m, rows = archive["metrics"], keep_r[item["key"]]["rows"]
                sources[arm] = item | dict(request_sha256=archive["audit"]["recomputed_sha256"], raw_ledger_available=False)
                uses[arm] = None
            else:
                path = item["path"]
                job = run.key_for(case["seed"],case["index"],arm)
                new = item["origin"] == "new"
                expected = done["successful_result_sha256"][job] if new else seal["inputs"][path]
                z = run.mature.read(path)
                run.require(run.mature.sha(path)==expected and
                    run.fp(run.frozen.request_ids(z["ledger"]))==entry["request_sequence_sha256"],"Raw trajectory identity")
                m,rows = z["metrics"],z["rows"]
                sources[arm] = item | dict(sha256=expected, raw_ledger_available=True)
                uses[arm] = usage(rows,fees)
                if new:
                    ledger = run.ledger_path(job)
                    run.require([(r["gs"],r["status"]) for r in run.frozen.legacy.rows_read(ledger)] ==
                        [(i,state) for i in range(1,169) for state in ("started","completed")],"Attempt ledger")
                    audit[job] = dict(seconds=z["seconds"], gs=168, tail_seconds=8, dispatch_decisions=uses[arm]["decisions"],
                        before=z["state_digest_before"],after=z["state_digest_after"],rng_unchanged=z["global_rng_unchanged_before_restore"],
                        updates=z["new_training_updates"], max_conservation=max(r["tail_end_conservation_error"] for r in rows),
                        max_capacity=max(r["tail_end_capacity_error"] for r in rows),attempts_file=ledger.as_posix(),
                        attempts_sha256=run.mature.sha(ledger))
            stats[arm]=metrics(m)
            traces[arm]=points(rows,item["origin"]=="EXP122")
            if arm=="learned":
                demand[key] = dict(mode=case["lifecycle"]["mode"],active_users=[r["lifecycle"]["active_users"] for r in rows],
                    region_users=[r["lifecycle"]["region_users"] for r in rows],requests=[r["requests"] for r in rows],
                    offered_rate=[r["demand_rate"] for r in rows],hot_service=[r["hot_service"] for r in rows],
                    completed_e2e=[r["e2e_completed"] for r in rows],changes=stats[arm]["change_periods"][1:],
                    actions=[r["action"] for r in rows])
        seed, mode=case["seed"],case["lifecycle"]["mode"]
        panel[key]=dict(seed=seed,mode=mode,metrics=stats,usage=uses,
            pairs={f"{a} − {b}":deltas(stats[a],stats[b]) for a,b in combinations(("learned","fixed4","fixed2","KEEP"),2)},
            sensitivity={a:sensitivity(stats["learned"],stats[a]) for a in ("fixed2","fixed4")})
        manifest[key]=(entry | dict(arms=sources))
        raw[key]=traces
        path=figures/f"fig{slot:02d}-{seed}-{mode}.png"
        if mode=="stable":
            shutil.copyfile(run.STABLE/f"seed{seed}.reward-e2e-cost.png",path)
        else:
            time_plot(path,seed,mode,traces)
    aggregate_plots(figures,panel,demand)
    folder=run.ROOT/"evidence"
    folder.mkdir(exist_ok=True)
    evidence=dict(manifest=dict(formal_base=run.frozen.BASE,source_sha=seal["source_sha"],inputs=seal["inputs"],cases=manifest),
        comparison=panel,raw_series=dict(traces=raw,demand=demand),
        verification=dict(completion=done,preflight_timing=seal["timing"],historical_inventory=seal["historical_inventory"],
            audits=audit,smoke=run.mature.read(run.ROOT/"smoke.json") if seal["jobs"] else None))
    for k,value in evidence.items():
        run.write(folder/f"{k}.json",value)
    md=markdown(panel,seal,done)
    (run.ROOT/"AI_RESEARCH_REVIEW.md").write_text(md,encoding="utf-8")
    if publish:
        for path in (folder,figures):
            shutil.copytree(path,run.DOC/path.name,dirs_exist_ok=True)
        (run.DOC/"AI_RESEARCH_REVIEW.md").write_text(md,encoding="utf-8")
    print("Generated the 32-trajectory report and original figures",flush=True)
