"""Measure time variation and same-window policy gains without interpreting windows as trials."""
import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np


SPEC = json.loads(Path(__file__).with_name("variation_protocol.json").read_text())
PERIODS = 168
POLICIES = [(f"{s}/{g}", s, g) for s in SPEC["model_seeds"] for g in SPEC["phases"]] + [("cap10.5", 20261113, 0)]
COLORS = {32:"#3866a3", 368:"#2a8a74", 704:"#cb582b", 0:"#262626"}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    with path.open("w",newline="",encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def corr(x, y):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    x, y = x-x.mean(), y-y.mean()
    scale = np.linalg.norm(x)*np.linalg.norm(y)
    return float(np.dot(x,y)/scale) if scale > 1e-14 else None


def finite_stats(y):
    t = np.arange(1,len(y)+1,dtype=float)
    step = np.diff(y)
    slope = np.dot(y-y.mean(),t-t.mean()) / np.dot(t-t.mean(),t-t.mean())
    q = np.quantile(y,[.25,.5,.75])
    return dict(mean=np.mean(y), sd=np.std(y), q25=q[0], median=q[1], q75=q[2], iqr=q[2]-q[0],
                minimum=min(y), maximum=max(y), peak_to_peak=np.ptp(y), first=y[0], last=y[-1],
                mean_signed_adjacent=step.mean(), mean_abs_adjacent=np.mean(abs(step)),
                median_abs_adjacent=np.median(abs(step)), max_adjacent_rise=step.max(),
                max_adjacent_fall=step.min(), max_rise_to_period=int(np.argmax(step))+2,
                max_fall_to_period=int(np.argmin(step))+2, positive_adjacent_fraction=np.mean(step>0),
                lag1=corr(y[:-1],y[1:]), trend_per_100_windows=100*slope,
                last42_minus_first42=np.mean(y[-42:])-np.mean(y[:42]))


def case_data(case, frozen, bounds, manifest, coefficient):
    ids = None
    raw, policy_rows, receipts = [], [], {}
    for label,seed,gs in POLICIES:
        arm = "cap10.5" if gs==0 else "native"
        folder = frozen/f"{arm}_{seed}_{gs}_{case}"
        s = json.loads((folder/"summary.json").read_bytes())
        rows = read_csv(folder/"windows.csv")
        signed = manifest["cells"][folder.name]
        if (sha(folder/"summary.json"),sha(folder/"windows.csv"),s["weights"]) != (signed["summary"],signed["windows"],signed["weights"]):
            raise ValueError(f"Frozen source differs from verified evidence: {folder}")
        key = tuple((int(r["period"]),int(r["requests"]),r["trace_sha256"],r["external_sha256"]) for r in rows)
        if len(rows)!=PERIODS or [x[0] for x in key] != list(range(1,PERIODS+1)) or (ids is not None and ids != key):
            raise ValueError(f"Unmatched window clock or physical demand: {folder}")
        ids = key
        if arm=="cap10.5" and (len({r["active_matrix"] for r in rows})!=1 or int(s["redeploy"])!=0):
            raise ValueError("Static reference changed deployment")
        y = np.array([float(r["reward_raw"]) for r in rows])
        delay = np.array([float(r["e2e_penalized"]) for r in rows])
        fees = np.array([float(r["holding_cost"])+float(r["switch_cost"]) for r in rows])
        if not np.allclose(y, -coefficient*delay-fees, atol=1e-8, rtol=1e-9) or abs(s["reward"]-np.mean(y))>1e-8:
            raise ValueError("Raw reward disagrees with native delay and fees")
        policy_rows.append(rows)
        receipts[label] = signed
        for row in rows:
            raw.append(dict(case=case,policy=label,gs=gs,period=row["period"],requests=row["requests"],
                            reward_raw=row["reward_raw"],penalized_mean_ms=1000*float(row["e2e_penalized"]),
                            holding_cost=row["holding_cost"],switch_cost=row["switch_cost"],action=row["action"],
                            backlog_in=row["backlog_in"],backlog_out=row["backlog_out"],
                            trace_sha256=row["trace_sha256"],external_sha256=row["external_sha256"]))
    b = read_csv(bounds/f"{case}.csv")
    if len(b)!=PERIODS or any((int(row["period"]),int(row["requests"]),row["external_sha256"])!=(i,n,e)
                               for row,(i,n,_,e) in zip(b, ids, strict=True)):
        raise ValueError("Independent physical bound does not match the same exogenous requests")
    ceiling = np.array([float(row["raw_reward_ceiling"]) for row in b])
    y = np.array([[float(r["reward_raw"]) for r in rows] for rows in policy_rows])
    if np.any(y > ceiling[None,:]+1e-7):
        raise ValueError("A feasible reward exceeds the optimistic physical ceiling")
    qin = np.array([[int(r["backlog_in"]) for r in rows] for rows in policy_rows])
    qout = np.array([[int(r["backlog_out"]) for r in rows] for rows in policy_rows])
    n = np.array([v[1] for v in ids])
    return y,qin,qout,n,ceiling,raw,receipts


def analyze(case, y, qin, qout, n, ceiling):
    grand = y.mean()
    time = y.mean(axis=0)-grand
    policy = y.mean(axis=1)-grand
    residual = y-grand-policy[:,None]-time[None,:]
    vt,vp,vi,var = (np.mean(x*x) for x in (time,policy,residual,y-grand))
    if not np.isclose(var, vt+vp+vi, rtol=1e-12, atol=1e-15):
        raise ValueError("Descriptive variance components do not sum to total variance")
    common_sd = np.sqrt(vt)
    spreads = np.ptp(qin,axis=0)
    previous_rule_above_next_ceiling = y[-1, :-1] - ceiling[1:]
    largest_drop_at = int(np.argmax(previous_rule_above_next_ceiling))
    summary = dict(case=case, policies=len(POLICIES), windows=PERIODS, grand_mean=grand,
                   shared_time_sd=common_sd, total_variance=var, shared_time_variance=vt,
                   fixed_policy_variance=vp, policy_time_interaction_variance=vi,
                   shared_fraction_total=vt/var, fixed_policy_fraction_total=vp/var,
                   interaction_fraction_total=vi/var, shared_fraction_after_centering_policies=vt/(vt+vi),
                   shared_corr_arrivals=corr(time,n), shared_corr_independent_ceiling=corr(time,ceiling),
                   shared_corr_mean_backlog_in=corr(time,qin.mean(axis=0)),
                   windows_with_different_backlog_in=int(np.sum(spreads>0)),
                   mean_backlog_in_spread=spreads.mean(),max_backlog_in_spread=int(spreads.max()),
                   next_ceiling_below_previous_rule=int(np.sum(previous_rule_above_next_ceiling > 1e-8)),
                   largest_previous_rule_minus_next_ceiling=float(previous_rule_above_next_ceiling[largest_drop_at]),
                   largest_drop_previous_period=largest_drop_at+1,largest_drop_next_period=largest_drop_at+2)
    stats = []
    for j,(label,_,_) in enumerate(POLICIES):
        slack = ceiling-y[j]
        cov = np.mean((ceiling-ceiling.mean())*(slack-slack.mean()))
        if not np.isclose(np.var(y[j]),np.var(ceiling)+np.var(slack)-2*cov,rtol=1e-10,atol=1e-12):
            raise ValueError("Bound-minus-gap variance identity does not close")
        stats.append(dict(case=case,policy=label,**finite_stats(y[j]),corr_arrival_count=corr(y[j],n),
                          corr_backlog_in=corr(y[j],qin[j]),corr_independent_ceiling=corr(y[j],ceiling),
                          ceiling_sd=np.std(ceiling), mean_slack_to_ceiling=slack.mean(), slack_sd=slack.std(),
                          ceiling_slack_covariance=cov))
    pairs = []
    for i,j in itertools.combinations(range(len(POLICIES)),2):
        a,b = y[i],y[j]
        d=b-a
        qb=qin[j]-qin[i]
        pairs.append(dict(case=case,from_policy=POLICIES[i][0],to_policy=POLICIES[j][0],windows=PERIODS,
                          reward_corr=corr(a,b),adjacent_change_corr=corr(np.diff(a),np.diff(b)),
                          mean_paired_reward_gain=d.mean(), median_paired_reward_gain=np.median(d),
                          paired_gain_sd=d.std(), paired_gain_iqr=np.ptp(np.quantile(d,[.25,.75])),
                          positive_window_fraction=np.mean(d>0), equal_window_fraction=np.mean(d==0),
                          mean_gain_over_shared_time_sd=d.mean()/common_sd,mean_gain_over_from_sd=d.mean()/a.std(),
                          corr_delta_reward_delta_backlog_in=corr(d,qb)))
    summary.update(pairwise_corr_median=np.median([p["reward_corr"] for p in pairs]),
                   pairwise_corr_min=min(p["reward_corr"] for p in pairs),
                   pairwise_corr_max=max(p["reward_corr"] for p in pairs))
    times = [dict(case=case,period=t+1,requests=n[t],shared_window_effect=time[t],independent_ceiling=ceiling[t],
                  mean_backlog_in=qin[:,t].mean(),backlog_in_spread=spreads[t],
                  mean_backlog_out=qout[:,t].mean()) for t in range(PERIODS)]
    return summary,stats,pairs,times


def figures(cases, matrices, summaries, pairs, out):
    from matplotlib import font_manager
    chinese = next((f.name for f in font_manager.fontManager.ttflist if f.name.startswith("Noto Sans CJK")),None)
    if chinese:
        plt.rcParams["font.family"] = chinese
    def tr(en,zh):
        return zh if chinese else en
    plt.rcParams.update({"axes.spines.top":False, "axes.spines.right":False, "axes.unicode_minus":False,
                         "font.size":10, "savefig.facecolor":"white"})
    cols = min(2,len(cases))
    rows = (len(cases)+cols-1)//cols
    fig = plt.figure(figsize=(7*cols,4.1*rows+1.1))
    gs = fig.add_gridspec(2*rows,cols,height_ratios=[2.4,1.1]*rows,hspace=.43,wspace=.17)
    limits = max(np.max(abs(y[2]-y[0])) for y in matrices.values())
    limits = max(1e-4, limits, max(np.max(abs(y[5]-y[3])) for y in matrices.values()))*1.08
    x = np.arange(1,PERIODS+1)
    for k,case in enumerate(cases):
        ri,ci = divmod(k,cols)
        ax=fig.add_subplot(gs[2*ri,ci]); bottom=fig.add_subplot(gs[2*ri+1,ci], sharex=ax)
        y=matrices[case]
        for i,(_,seed,step) in enumerate(POLICIES):
            style = "--" if seed==20261117 else "-"
            ax.plot(x,y[i],color=COLORS[step],linewidth=.85 if step else 1.05,
                    linestyle=style,alpha=.78 if step else .91)
        source=tr("held out","新需求") if case in SPEC["holdout_cases"] else tr("seen","已见需求")
        ax.set_title(f"{case}  ·  {source}",loc="left",fontweight="bold")
        ax.set_ylabel(tr("Raw reward","原始 Reward"))
        ax.grid(axis="y",alpha=.17)
        ax.tick_params(labelbottom=False)
        bottom.axhline(0,color="#787878",linewidth=.7)
        for a,b,style in [(0,2,"-"),(3,5,"--")]:
            bottom.plot(x,y[b]-y[a],linestyle=style,color=COLORS[704],linewidth=.95)
        bottom.set_ylim(-limits,limits)
        bottom.set_ylabel(tr("704 − 32 GS","704 减 32 GS"))
        bottom.set_xlim(1,PERIODS)
        bottom.set_xlabel(tr("Matched physical window","相同外生请求的物理窗口"))
        bottom.grid(axis="y",alpha=.15)
    legends=[Line2D([0],[0],color=COLORS[g],lw=2,label=f"{g} GS") for g in (32,368,704)]
    legends += [Line2D([0],[0],color=COLORS[0],lw=2,label=tr("Fixed rule","固定物理规则")),
                Line2D([0],[0],color="#666",label=tr("Seed 13","种子 13")),
                Line2D([0],[0],color="#666",ls="--",label=tr("Seed 17","种子 17"))]
    fig.suptitle(tr("Frozen rewards and matched policy changes","相同请求上的冻结 Reward 与策略替换收益"),x=.06,ha="left",fontweight="bold",fontsize=16)
    fig.legend(handles=legends,loc="upper center",bbox_to_anchor=(.51,.945),ncol=6,frameon=False)
    fig.subplots_adjust(top=.83 if rows==1 else .875,bottom=.11 if rows==1 else .07,left=.078,right=.98)
    fig.savefig(out/"frozen_time_series.png",dpi=170,bbox_inches="tight");plt.close(fig)

    fig,(a,b)=plt.subplots(1,2,figsize=(12.5,3.4+.33*len(cases)),gridspec_kw={"width_ratios":[1,1.3]})
    levels=np.arange(len(cases))
    components=[("shared_fraction_total",tr("Common window","共享窗口效应"),"#47779d"),
                ("fixed_policy_fraction_total",tr("Policy mean","策略均值"),"#d69c46"),
                ("interaction_fraction_total",tr("Policy × window","策略与窗口交互"),"#5e9978")]
    left=np.zeros(len(cases))
    for key,label,color in components:
        widths=np.array([100*s[key] for s in summaries])
        a.barh(levels,widths,left=left,label=label,color=color,height=.55)
        left+=widths
    for i,s in enumerate(summaries):
        a.text(2,i,f'{100*s["shared_fraction_total"]:.1f}%',va='center',color="white",fontsize=9)
    a.set_yticks(levels,cases);a.invert_yaxis();a.set_xlim(0,100);a.set_xlabel(tr("Share of total variance (%)","总方差占比（%）"))
    a.set_title(tr("Raw reward variance","原始 Reward 方差"),loc='left',fontweight="bold")
    a.legend(loc="upper center",bbox_to_anchor=(.5,-.19),ncol=3,fontsize=8,frameon=False)
    b.axvline(0,color="#777",lw=.8)
    for i,case in enumerate(cases):
        for seed,offset,marker in [(20261113,-.12,"o"),(20261117,.12,"s")]:
            for start,color in [(32,COLORS[32]),(368,COLORS[368])]:
                p=next(p for p in pairs if p["case"]==case and p["from_policy"]==f"{seed}/{start}" and p["to_policy"]==f"{seed}/704")
                b.plot(p["mean_gain_over_shared_time_sd"],i+offset,marker=marker,mfc=color,mec="white",mew=.5,ms=8)
    b.set_yticks(levels,cases);b.invert_yaxis();b.grid(axis='x',alpha=.2)
    b.set_xlabel(tr("Matched average gain / common-window SD","同窗平均收益 / 共享窗口标准差"))
    b.set_title(tr("Original policy at 704 GS","原生 704 GS 相对早期的收益"),loc='left',fontweight="bold")
    h=[Patch(color=COLORS[x],label=f"704 − {x} GS") for x in (32,368)]+[
        Line2D([0],[0],marker=m,linestyle='none',color="#777",label=tr(f"Seed {s}",f"种子 {s}")) for s,m in ((13,"o"),(17,"s"))]
    b.legend(handles=h,loc="upper center",bbox_to_anchor=(.5,-.19),ncol=2,fontsize=8,frameon=False)
    fig.subplots_adjust(top=.9,bottom=.25,left=.08,right=.98,wspace=.27)
    fig.savefig(out/"variance_and_gain.png",dpi=170,bbox_inches="tight");plt.close(fig)


def repeat_check(frozen,repeat):
    name="native_20261113_32_923"
    a,b=frozen/name,repeat/name
    sa,sb=[json.loads((p/"summary.json").read_bytes()) for p in (a,b)]
    if (sa!=sb or (a/"summary.json").read_bytes()!=(b/"summary.json").read_bytes()
            or (a/"windows.csv").read_bytes()!=(b/"windows.csv").read_bytes() or (b/"reused.json").exists()):
        raise ValueError("Independent repetition did not reproduce the full physical result")
    return dict(case="923",seed=20261113,gs=32,periods=168,physical_repetition=True,
                weights=sa["weights"],windows_sha256=sha(a/"windows.csv"),summary_sha256=sha(a/"summary.json"))


def markdown(out, cases, summaries, stats, pairs):
    lines=["# 相同请求上的 Reward 波动", "",
           "923、924 是历史诊断需求，925、926 是本轮预先指定的新需求。本表涵盖 " + "、".join(cases) + "。", "",
           "每条需求包含连续 168 个物理窗。两种子各冻结 32、368、704 GS 的原生策略，另加一条固定部署和调度规则。所有策略逐窗接收同一批请求。每个点使用当窗原始 Reward，完整轨迹上的标准差使用分母 168。", "",
           "| 需求 | 固定规则 SD | 固定规则 IQR | 固定规则极差 | 共享窗口 SD | 共享窗口占总方差 | 两策略逐窗相关中位数 |",
           "|---|---:|---:|---:|---:|---:|---:|"]
    for case,s in zip(cases,summaries,strict=True):
        rule=next(v for v in stats if v["case"]==case and v["policy"]=="cap10.5")
        lines.append(f'| {case} | {rule["sd"]:.4f} | {rule["iqr"]:.4f} | {rule["peak_to_peak"]:.4f} | {s["shared_time_sd"]:.4f} | {s["shared_fraction_total"]:.2%} | {s["pairwise_corr_median"]:.4f} |')
    lines+=["","![逐窗冻结 Reward 与策略替换收益](frozen_time_series.png)","","| 需求 | 种子 | 32→704 同窗平均 Reward 增益 | 增益 / 共享窗口 SD | 368→704 同窗平均 Reward 增益 | 增益 / 共享窗口 SD |",
            "|---|---:|---:|---:|---:|---:|"]
    for case in cases:
        for seed in SPEC["model_seeds"]:
            ps=[next(p for p in pairs if p["case"]==case and p["from_policy"]==f"{seed}/{gs}" and p["to_policy"]==f"{seed}/704") for gs in (32,368)]
            lines.append(f'| {case} | {seed} | {ps[0]["mean_paired_reward_gain"]:+.5f} | {ps[0]["mean_gain_over_shared_time_sd"]:+.4f} | {ps[1]["mean_paired_reward_gain"]:+.5f} | {ps[1]["mean_gain_over_shared_time_sd"]:+.4f} |')
    lines+=["","![方差分量与归一化配对收益](variance_and_gain.png)","","共享窗口效应是七条策略在同一窗口的平均 Reward 减去该需求的总体均值。固定策略效应是各策略的整条轨迹平均值与总体均值之差。剩余交互项反映不同策略对同一窗口的不同反应。按策略、窗口等权计算，三项方差加总为原始 Reward 总方差。","",
            "| 需求 | 共享变化与请求数相关 | 与独立物理 Reward 上界相关 | 与平均入窗积压相关 | 不同策略入窗积压不同的窗口数 |",
            "|---|---:|---:|---:|---:|"]
    for s in summaries:
        correlations = ["—" if s[k] is None else f"{s[k]:.4f}" for k in (
            "shared_corr_arrivals","shared_corr_independent_ceiling","shared_corr_mean_backlog_in")]
        lines.append(f'| {s["case"]} | {" | ".join(correlations)} | {s["windows_with_different_backlog_in"]}/168 |')
    lines+=["","请求数、到达身份以及由外生流量和强制入网排队导出的乐观物理上界都独立于控制策略。积压则会受此前调度与部署影响。共享窗口方差包含共同外生条件和各策略相似的排队反应。这里测量的是所选 32 GS 及以后冻结策略、固定规则在这些需求上的合计效应。逐窗数据连续且相关，表中的相关和趋势描述所测轨迹。","",
            "每条冻结策略的相邻窗绝对变化、分位差、每百窗线性趋势、首末各 42 窗均值差和滞后一阶相关见 policy_stats.csv。全部策略对的逐窗相关、相邻变化相关、配对收益标准差及归一化增益见 paired_contrasts.csv。训练过程中的 D/S 独立回合和 T 连续阶段使用另行分层的训练账本。","",
            "在需求 923 上用同一份种子 20261113 的 32 GS 文件重新启动一轮独立仿真，168 行物理窗口文件和完整指标均与先前记录逐字节一致。"]
    lines += ["", "如果前一窗已经达到固定规则实得 Reward，而下一窗的乐观物理上界更低，即使下一窗选到全局最优动作，该处原始 Reward 也必然下降。", "",
              "| 需求 | 满足条件的相邻窗对 / 167 | 降幅下界最大的窗对 | 这一对至少下降 |",
              "|---|---:|---:|---:|"]
    for s in summaries:
        count=s["next_ceiling_below_previous_rule"]
        win=f'{s["largest_drop_previous_period"]}→{s["largest_drop_next_period"]}' if count else "—"
        lower=max(0.0,s["largest_previous_rule_minus_next_ceiling"])
        lines.append(f'| {s["case"]} | {count} | {win} | {lower:.4f} |')
    lines += ["", "## 每个冻结策略的完整 168 窗", "",
              "| 需求 | 策略（模型种子 / GS） | SD | IQR | 极差 | 平均绝对相邻变化 | 线性趋势 / 100 窗 | 末 42 窗减首 42 窗 |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for s in stats:
        lines.append(f'| {s["case"]} | {s["policy"]} | {s["sd"]:.4f} | {s["iqr"]:.4f} | {s["peak_to_peak"]:.4f} | {s["mean_abs_adjacent"]:.4f} | {s["trend_per_100_windows"]:+.4f} | {s["last42_minus_first42"]:+.4f} |')
    (out/"REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True,help="Paired-dispatch run root")
    p.add_argument("--prior-bounds",type=Path,required=True,help="Previous 923/924 bound directory")
    p.add_argument("--repeat",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--cases",choices=SPEC["cases"],nargs="+",default=SPEC["cases"])
    args=p.parse_args(); root=args.root.resolve();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((root/"control_verification.json").read_bytes())
    coef=json.loads(Path("configs/experiment.json").read_bytes())["cost_model"]["delay_weight"]
    verification=dict(repetition=repeat_check(root/"frozen",args.repeat),coeff=float(coef),cases={})
    raw=[];stats=[];pairs=[];times=[];summary=[];matrices={}
    for case in args.cases:
        bound_dir=root/"bounds" if case in SPEC["holdout_cases"] else args.prior_bounds
        y,qi,qo,n,upper,rr,src=case_data(case,root/"frozen",bound_dir,manifest,coef)
        s,st,pa,ti=analyze(case,y,qi,qo,n,upper)
        matrices[case]=y;raw.extend(rr);stats.extend(st);pairs.extend(pa);times.extend(ti);summary.append(s)
        verification["cases"][case]=dict(frozen_source_cells=src,matched_external=manifest["demand"][case]["external"],
                                         physical_floor_file=sha(bound_dir/f"{case}.csv"))
    for file,entries in [("frozen_windows",raw),("case_components",summary),("policy_stats",stats),
                         ("paired_contrasts",pairs),("common_time_series",times)]:
        write_csv(out/f"{file}.csv",entries)
    figures(args.cases,matrices,summary,pairs,out)
    markdown(out,args.cases,summary,stats,pairs)
    verification["output_sha256"]={p.name:sha(p) for p in sorted(out.iterdir()) if p.is_file() and p.suffix in (".csv",".png",".md")}
    (out/"verification.json").write_text(json.dumps(verification,indent=2,allow_nan=False),encoding="utf-8")
    print("Verified and rendered matched frozen trajectories",len(summary),len(stats),len(pairs),len(raw),flush=True)


if __name__=="__main__":
    main()
