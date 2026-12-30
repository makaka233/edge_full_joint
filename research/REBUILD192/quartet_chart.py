"""H10 real training clock and natural settlement. No pilot point selection."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from .quartet_eval import H10, DAYS, LONG, END, training, registration
from .paired_runs import folder, require


def rolling(x, w=128):
    """Consecutive complete windows ending at the plotted episode."""
    x = np.asarray(x,dtype=float)
    require(x.ndim==1 and len(x)>=w>=1 and np.isfinite(x).all(),"invalid sample")
    return np.convolve(x,np.ones(w,dtype=float),mode="valid")


def metrics(rows):
    n = np.asarray([r["requests"] for r in rows],float)
    a = np.asarray([r["total"] for r in rows],float)
    c = np.asarray([r["area_return"] for r in rows],float)
    d = np.asarray([r["delay"] for r in rows],float)
    b = np.asarray([r["backlog"] for r in rows])
    tail = np.asarray([r["p99"] for r in rows])
    extra = np.asarray([r["elapsed_physical"]-86400 for r in rows])
    require((a>0).all() and (n>0).all() and np.array_equal(-a,c)
            and (extra>=0).all() and np.isfinite(extra).all() and (b>=0).all() and (tail>0).all(),
            "invalid physical row")
    np.testing.assert_allclose(a/n,d,rtol=2.e-10,atol=1.e-13)
    failed = (b>10000)|(extra>900)
    return dict(reward=c, requests=n, delay=d, peak=b, p99=tail, flagged=failed,
                mean_reward=rolling(c)/128, weighted_delay=rolling(a)/rolling(n),
                count=rolling(failed), share=rolling(failed*a)/rolling(a))


def load(src):
    report = json.loads((src/"report.json").read_bytes())
    u = report["through"]
    require(report["prefix_complete"] and u in (48,512,1000,1536),"missing panels")
    fit,_ = training(H10,u)
    require(fit==report["fit"][H10] and fit["updates"]==u and len(fit["actual"])==u+1,
            "inconsistent training archive")
    with (folder(H10)/"episodes.jsonl").open("rb") as stream:
        raw = b"".join(stream.readline() for _ in range(u*4))
    require(hashlib.sha256(raw).hexdigest()==fit["episodes_sha"],"episode drift")
    rows = list(map(json.loads,raw.splitlines()))
    points = (src/"panels.jsonl").read_bytes()
    require(hashlib.sha256(points).hexdigest()==report["panels_sha256"],"panels changed")
    jobs = registration(H10,u)
    expected = {(j["first"],k) for j in jobs for k in j["at"]}
    points_by = {}
    for b in points.splitlines():
        obj = json.loads(b)
        if obj["source"]!=H10:
            continue
        key = obj["first"],obj["checkpoint"]
        require(key not in points_by,"duplicate point")
        points_by[key] = obj["rows"]
    require(set(points_by)==expected,"incomplete curve")
    panel = []
    for k in sorted({u for i,u in expected}):
        for length,slots in ((1,DAYS),(28,(LONG,))):
            if (slots[0],k) not in expected:
                continue
            r = [e for s in slots for e in points_by[(s,k)]]
            delay = np.array([e["delay"] for e in r])
            require(len(r)==(24 if length==1 else 8) and all(e["steps"]==length*12 for e in r),"panel")
            panel.append(dict(update=k,nonzero=fit["actual"][k],days=length,systems=len(r),
                    weighted=sum(e["total"] for e in r)/sum(e["requests"] for e in r),
                    median=float(np.median(delay)),severe=sum(e["backlog"]>10000 for e in r),
                    unstable=sum(e["backlog"]>10000 or e["drain_s"]>900 for e in r)))
    return fit,rows,metrics(rows),panel


def render(fit,m,panel,out):
    os.environ["MPLCONFIGDIR"] = str(out/"mpl_cache")
    from matplotlib import rc_context, ticker
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    ink,muted,teal,red,blue = "#132d45","#50677c","#007974","#ad3443","#305c99"
    with rc_context({"font.family":"Microsoft YaHei","axes.unicode_minus":False,
             "text.color":ink,"xtick.color":muted,"ytick.color":muted,"font.size":10,
             "axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#cfdbe3",
             "xtick.major.size":0,"ytick.major.size":0}):
        fig=Figure(figsize=(14.6,12),facecolor="#f5f8fa")
        FigureCanvasAgg(fig)
        fig.text(.082,.94,"REBUILD192  /  H10     单日训练回合与独立系统表现",size=20,weight="bold")
        u=fit["updates"]
        fig.text(.95,.945,"开发中    ·    未验收",size=12,color=red,ha="right",weight="bold")
        fig.text(.082,.903,f"随机种子 1931001     |     {u:,} 套训练外源 × 4 条轨迹     |     "
                 f"{4*u:,} 回合    ·    {48*u:,} 张部署     |     Actor 实际更新 {fit['nonzero']:,} 次",size=11)
        x=np.arange(1,4*u+1)
        y=x[127:]
        def axis(box,heading):
            ax=fig.add_axes(box)
            ax.set_title(heading,pad=12,color=ink,loc="left",size=12,weight="bold")
            ax.grid(axis="y",color="#e1e9ef",lw=.8)
            ax.set_axisbelow(True)
            ax.tick_params(labelsize=9,pad=5)
            return ax
        a=axis([.083,.68,.383,.155],"01    累计 Reward    ·    百万请求秒，线性轴")
        ar=axis([.567,.68,.381,.155],"02    同一 Reward    ·    百万请求秒，负值对数轴")
        b=axis([.083,.43,.383,.166],"03    全请求平均时延    ·    秒，对数轴")
        c=axis([.567,.43,.381,.166],"04    失稳占比    ·    %")
        d=axis([.083,.161,.383,.166],"05    24 套单日系统    ·    秒，对数轴")
        e=axis([.567,.161,.381,.166],"06    8 套连续 28 天系统    ·    秒，对数轴")
        for ax in (a,ar,b,c):
            ax.set_xlim(1,len(x))
            ax.set_xlabel("训练回合序号",color=muted,size=9)
            ax.xaxis.set_major_locator(ticker.MaxNLocator(8,integer=True))
        for ax in (b,d,e):
            ax.set_yscale("log")
            ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v,p:f"{v:g}"))
            ax.yaxis.set_minor_formatter(ticker.NullFormatter())
        for ax,obs,trend,div in ((a,m["reward"],m["mean_reward"],1.e6),(b,m["delay"],m["weighted_delay"],1)):
            ax.scatter(x,obs/div,s=5,color=blue,alpha=.32,lw=0)
            ax.plot(y,trend/div,lw=1.4,color=teal)
        a.set_ylim(top=max(a.get_ylim()[1],0.))
        ar.set_yscale("log")
        ar.scatter(x,-m["reward"]/1.e6,s=5,color=blue,alpha=.32,lw=0)
        ar.plot(y,-m["mean_reward"]/1.e6,lw=1.4,color=teal)
        ar.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v,p:f"{-v:g}"))
        ar.yaxis.set_minor_formatter(ticker.NullFormatter())
        ar.invert_yaxis()
        fig.text(.083,.872,"图 01–03     蓝点为所有原始回合，绿线取最近 128 回合。Reward 是含自然结清的负总驻留面积，越接近零越好。",size=10,color=muted)
        c.plot(y,100*m["share"],lw=1.45,color=red,label="成本占比")
        c.plot(y,100*m["count"]/128,lw=1.5,color=blue,label="回合占比")
        c.set_ylim(-2,103)
        c.legend(frameon=False,loc="lower right",bbox_to_anchor=(1,1.015),fontsize=9,ncol=2)
        for ax,days in ((d,1),(e,28)):
            records=[p for p in panel if p["days"]==days]
            for field,color,tag in [("weighted",teal,"所有请求均值"),("median",blue,"系统中位数")]:
                ax.plot([p["nonzero"] for p in records],[p[field] for p in records],
                       lw=1.45,color=color,marker="o",ms=4,label=tag)
            for p in records:
                if p["unstable"]:
                    ax.scatter(p["nonzero"],p["weighted"],s=65,facecolors="none",edgecolors=red,lw=1.2,zorder=6)
            ax.set_xlabel("评估时已完成的 Actor 更新次数",color=muted,size=9)
            ax.set_xlim(-.02*u,1.02*u)
            ax.xaxis.set_major_locator(ticker.MaxNLocator(7,integer=True))
            ax.margins(y=.23)
            lo,hi=ax.get_ylim()
            if hi/lo<10:
                center=np.sqrt(lo*hi)
                ax.set_ylim(center/2.5,center*2.5)
                ax.yaxis.set_major_locator(ticker.LogLocator(subs=[1,1.5,2,3,4,6,8]))
            if len(records)<2:
                ax.text(.52,.15,"仅有一个登记点",ha="center",transform=ax.transAxes,color=muted)
        fig.text(.083,.084,"开发评估      绿线为全请求均值      蓝线为系统中位数      红圈表示至少一个系统失稳      连线只连接已实测检查点",size=10,color=ink)
        fig.text(.083,.052,"每回合 12 步，每步 2 小时，到达结束后自然结清。失稳指帧末积压过万或额外结清超过 900 秒。"
                "图 03 按请求量加权。图 04 按完整 128 回合窗口统计。",size=9.5,color=muted)
        fig.savefig(out/"evidence.png",dpi=154)
        fig.savefig(out/"preview.png",dpi=80)
        fig.clear()

def main():
    parser=argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--through",type=int,required=True,choices=(48,512,1000,END))
    parser.add_argument("--out",required=True)
    args=parser.parse_args()
    require(args.out.isidentifier(),"output name")
    src=folder(f"quartet_eval_{args.through:04d}")
    out=folder(args.out)
    require(not out.exists(),"new output required")
    fit,rows,m,panel=load(src)
    require(args.through==fit["updates"],"through")
    out.mkdir()
    with (out/"panels.csv").open("x",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(panel[0]))
        w.writeheader()
        w.writerows(panel)
    with (out/"episodes.csv").open("x",encoding="utf8",newline="") as f:
        w=csv.writer(f)
        w.writerow(["episode","updates_before","batch","arm","index","hash",*m.keys()])
        for j,r in enumerate(rows):
            w.writerow([j+1,fit["actual"][j//4],r["update"],r["arm"],r["index"],r["hash"],
                        *[v[j] if len(v)==len(rows) else v[j-127] if j>=127 else "" for v in m.values()]])
    render(fit,m,panel,out)
    def sha(p):
        return hashlib.sha256(p.read_bytes()).hexdigest()
    info=dict(through=fit["updates"],actual=fit["nonzero"],training=fit["episodes_sha"],
              panels=sha(src/"panels.jsonl"),report=sha(src/"report.json"),script=sha(Path(__file__)),
              ledger=sha(out/"episodes.csv"),systems=sha(out/"panels.csv"),png=sha(out/"evidence.png"))
    (out/"summary.json").write_text(json.dumps(info,indent=2)+"\n",encoding="utf8")
    print(out,len(rows),len(panel))


if __name__=="__main__":
    main()
