"""City E timing diagnostics. Use only the supplied unrounded records."""
from pathlib import Path
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


ARMS = {"keep": ("KEEP", "#233e63", "o", "-"),
        "split5": ("分阶段 5 份", "#007668", "^", "--"),
        "uneven": ("非均匀", "#8654a4", "s", "-."),
        "exchange": ("交换", "#be521c", "x", ":")}
BLUE, ORANGE, MUTED = "#233e63", "#be521c", "#466075"


def _title(g):
    day, key, hw = g
    return f"日号 {day}    /    需求 {key}    /    硬件 {hw}"


def _save(fig, out, name):
    try:
        with (out/name).open("xb") as f:
            fig.savefig(f, format="png", dpi=150)
    finally:
        plt.close(fig)
    return name


def _daily(out, rows, groups):
    fig, (ratio, pct, delay, labels) = plt.subplots(1, 4, figsize=(15,10.3),
        gridspec_kw={"width_ratios":[4.7,1.75,4.5,2.2]})
    fig.subplots_adjust(left=.102, right=.982, top=.82, bottom=.09, wspace=.05)
    fig.text(.041,.941,"全日对照   /   阶段间传输占比和环境 E 的平均惩罚时延",fontsize=18,weight="bold")
    fig.text(.041,.896,"左侧空心圆为环境 D，实心圆为环境 E。浅绿带标记 10% 至 30% 的参考范围。右侧橙色为阶段间传输，灰色为剩余时延。",
             color=MUTED, fontsize=11)
    daily = [r for k,r in rows.items() if k[-1]==0]
    ratio.set_xlim(0,max(33,1.04*max(r["share_pct"] for r in daily)))
    ratio.axvspan(10,30,color="#e1f3e9",zorder=0)
    delay.set_xlim(0,1.04*max(r["penalized_ms"] for r in daily if r["env"]=="E"))
    for ax in (ratio, pct, delay, labels):
        ax.set_ylim(19.6,-.6)
        ax.set_yticks([])
    for ax,title in [(ratio,"阶段间传输占比（%）"),(delay,"环境 E 时延分解（ms）")]:
        ax.set_title(title,fontsize=12,color=BLUE,weight="bold",loc="left",pad=11)
        ax.spines["left"].set_visible(False)
        ax.grid(axis="x",color="#b7cad6",lw=.6,alpha=.65)
    for ax, titles in ((pct, ("D (%)","E (%)")), (labels, ("阶段间 ms","合计 ms"))):
        ax.set_axis_off()
        for x, title in zip((.23,.77), titles):
            ax.text(x,1.02,title,transform=ax.transAxes,ha="center",weight="bold")
    for i,g in enumerate(groups):
        pos = 5*i
        for ax in (ratio,pct,delay,labels):
            ax.add_patch(Rectangle((0,pos-.42),1,.84,transform=ax.get_yaxis_transform(),
                                   color="#edf3f7",lw=0,zorder=2))
        ratio.text(.015,pos,_title(g),transform=ratio.get_yaxis_transform(),va="center",
                   fontsize=10,weight="bold",zorder=4)
        for j,(arm,(label,*_)) in enumerate(ARMS.items(),1):
            y = pos+j
            a,b = (rows[g,env,arm,0] for env in ("D","E"))
            d,e = a["share_pct"],b["share_pct"]
            ratio.text(-.04,y,label,transform=ratio.get_yaxis_transform(),va="center",ha="right")
            ratio.plot([d,e],[y-.1,y+.1],lw=1.4,color="#94a8b6",zorder=3)
            ratio.plot(d,y-.1,"o",ms=6,mfc="white",mec=BLUE,mew=1.4,zorder=4,clip_on=False)
            ratio.plot(e,y+.1,"o",ms=5.5,color=ORANGE,zorder=4,clip_on=False)
            t,p = b["inter_ms"], b["penalized_ms"]
            delay.barh(y,p,height=.55,color="#c2d3e2",zorder=3)
            delay.barh(y,t,height=.55,color=ORANGE,zorder=4)
            for ax,vals,colors in [(pct,(d,e),(BLUE,ORANGE)),(labels,(t,p),(ORANGE,BLUE))]:
                for x,v,color in zip((.23,.77),vals,colors):
                    ax.text(x,y,f"{v:.2f}",ha="center",va="center",color=color)
    fig.text(.041,.023,"各组分别展示，直接读取全日记录。右表合计包含阶段间传输。绿色范围用于环境量级检查，不能说明部署策略取得净收益。",
             fontsize=10.5,color=MUTED)
    return _save(fig,out,"daily_share.png")


def _period(out, rows, groups):
    fig, axes = plt.subplots(2,2,figsize=(14,8.8),sharey=True)
    fig.subplots_adjust(left=.074,right=.98,top=.807,bottom=.117,wspace=.095,hspace=.31)
    fig.text(.043,.934,"环境 E   /   每期阶段间传输占比（%）",fontsize=18,weight="bold")
    for ax,g in zip(axes.flat, groups, strict=True):
        ax.set_title(_title(g),loc="left",fontsize=11,weight="bold",color=BLUE,pad=9)
        ax.set_xlim(.65,12.35)
        ax.set_xticks(range(1,13))
        ax.grid(axis="y",lw=.8,color="#d9e3eb")
        ax.axvline(5.5,lw=1,color="#8296a6",ls="--")
        for arm,(label,color,marker,style) in ARMS.items():
            xs = range(1,13)
            values = [rows[g,"E",arm,k]["share_pct"] for k in xs]
            ax.plot(xs,values,label=label,marker=marker,ls=style,color=color,
                    lw=1.7,ms=5,markerfacecolor="none")
        ax.margins(y=.1)
    fig.legend(*axes[0,0].get_legend_handles_labels(), loc="upper center",
               bbox_to_anchor=(.5,.908),ncol=4,frameon=False,fontsize=11)
    fig.text(.043,.034,"横轴为到达期 GS，每期 2 小时。竖虚线标出交换组 10 点的部署边界。各组共用纵轴，重叠线保留各自原值。",
             fontsize=10.5,color=MUTED)
    return _save(fig,out,"period_share.png")


def plot(out: Path, records: list[dict]):
    rows = {}
    for r in records:
        g = r["day"], r["key"], r["hardware"]
        idx = g,r["env"],r["arm"].lower(),r["gs"]
        if (idx in rows or not all(math.isfinite(r[k]) for k in ("inter_ms","penalized_ms","share_pct"))
                or not 0 <= r["inter_ms"] <= r["penalized_ms"] or r["penalized_ms"] <= 0
                or not 0 <= r["share_pct"] <= 100):
            raise ValueError("Duplicate or invalid City E observation")
        rows[idx] = r
    groups = sorted({idx[0] for idx in rows},key=lambda g:(g[2],g[0],g[1]))
    if len(groups)!=4 or set(rows)!={(g,e,a,k) for g in groups for e in ("D","E")
                                     for a in ARMS for k in range(13)}:
        raise ValueError("Expected four complete D/E groups")
    with plt.rc_context({"font.family":"Microsoft YaHei", "axes.unicode_minus":False,
                         "axes.spines.top":False, "axes.spines.right":False, "text.color":BLUE,
                         "axes.edgecolor":"#b3c7d5", "xtick.color":MUTED, "ytick.color":MUTED}):
        return [_daily(out, rows, groups), _period(out, rows, groups)]
