"""Offline readout of the registered city controls. Never calls a physical simulator."""
import csv
import json
from pathlib import Path
import os
from hashlib import sha256

import numpy as np

from ..configuration import digest
from ..paths import RESULTS
from .environment_b import dump, table
from .environment_b_design import fees, legal
from .environment_b_pair import require
from .city_value import CONTROLS, CUT, DESIGN, ROUND, TEST, TOTAL, lock, offline
from .city_mechanism import explain


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def rows(p):
    with p.open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))


def decode(code):
    return np.unpackbits(np.frombuffer(bytes.fromhex(code),dtype="u1")).reshape(28,32).astype(bool)


def contrast(a,b):
    """Positive gains mean better. Byte-for-byte paired input required separately."""
    require(a["gs"]==b["gs"] and a["arrived"]==b["arrived"], "Groups are not paired")
    def delta(field):
        return a[field]-b[field]
    net = delta("reward")
    ms = 100*net/a["gs"]
    ok = (net>0 and delta("penalized_ms")<0 and delta("timeouts")<=0
          and a["p99_completed_ms"] is not None and b["p99_completed_ms"] is not None
          and delta("p99_completed_ms")<=0)
    return dict(delta_reward=net,net_ms_per_gs=ms,delay_saved_ms=-delta("penalized_ms"),
                p99_saved_ms=(None if None in (a["p99_completed_ms"],b["p99_completed_ms"])
                              else -delta("p99_completed_ms")),extra_timeouts=delta("timeouts"),
                extra_holding=delta("holding"),extra_switch=delta("switch"),
                **{"pass_"+str(limit):int(ok and ms>=limit) for limit in (0,1,5,10)})


def midnight(hw,static,logs):
    """Descriptive cost screen, not a simulated schedule. Same 00–06 interval daily."""
    small,big=static["whole4"],static["whole5"]
    down=fees(small,big,hw)[1]
    up=fees(big,small,hw)[1]
    result=[]
    for t in range(0,TOTAL-2,12):
        def diff(field):
            return sum(logs["whole4"][p][field]-logs["whole5"][p][field]
                       for p in range(t,t+3))
        gain=diff("reward_raw")
        result.append(dict(first_gs=t+1,last_gs=t+3,holding_saved=-diff("holding"),
                           delay_gain=-.01*diff("penalized_ms"),static_gap=gain,
                           install_small=down,install_big=up,
                           estimated_round_trip=gain-down-up,if_initially_small=gain-up,
                           additions=int((big&~small).sum()),removals=int((small&~big).sum())))
    return result


def check_case(folder,hw,static,selection):
    receipt=read(folder/"verified.json")
    require(receipt["status"]=="PASS","Missing verification")
    for path,expected in read(folder/"hashes.json").items():
        if not path.endswith((".npy",".chk")):
            require(digest(folder/path)==expected,"Published evidence changed: "+str(folder/path))
    plans=read(folder/"plans.json")
    arms=receipt["arms"]
    require(set(plans)==set(arms),"Incomplete plans")
    logs={name:[json.loads(s) for s in (folder/(name+".jsonl")).read_text().splitlines()]
          for name in plans}
    for name,seq in plans.items():
        plan=np.stack([decode(k) for k in seq])
        require(sha256(plan).hexdigest()==arms[name]["layout_sha256"] and
                len(plan)==len(logs[name])==arms[name]["gs"],"Unverified plan")
        if name in static:
            require((plan==static[name]).all(),"Static reference changed")
        for p,(x,g) in enumerate(zip(plan,logs[name])):
            h,s=fees(x,plan[max(0,p-1)],hw)
            require(legal(x,hw) and h==g["holding"] and s==g["switch"]
                    and abs(g["reward_raw"]+.01*g["penalized_ms"]+h+s)<1e-7,"Physical bill")
        require(abs(sum(g["reward_raw"] for g in logs[name])-arms[name]["reward"])<1e-7,
                "Aggregate reward mismatch")
    if selection:
        info=read(folder/"decision.json")
        keep=selection["selected"]
        require(info["keep"]==keep and plans[keep][0]==info["before"],"Selected layout")
        x,y=decode(info["before"]),decode(info["after"])
        require((x!=y).sum()==2 and np.array_equal(x.sum(1),y.sum(1)), "Single move")
        for name,lo,hi in (("early",0,TOTAL),("move",CUT,TOTAL),("back",CUT,CUT+4)):
            require(plans[name]==[info["after" if lo<=p<hi else "before"] for p in range(TOTAL)],
                    "Unexpected switch or early action")
        plan=read(folder/"offline.json")
        val=np.array([[g["reward_raw"] for g in logs[n]] for n in static]).T
        route=offline(hw,static,val)
        require(route==plan["path"] and
                [plans[k][0] for k in route]==plans[plan["executed_as"]],"Offline schedule mismatch")
    return arms,logs


def verify_lock(design, independently_scored, expected):
    # The runner sums original window rewards. The separate terminal-level
    # audit uses a different reduction order. Require both to choose identically.
    selection = lock(design)
    require(selection == expected, "Control selection differs from window ledger")
    checked = lock(independently_scored)
    require(all(checked[k] == selection[k] for k in ("selected", "replica")),
            "Terminal-level ranking disagrees with control selection")
    return selection


def process(src,out):
    require(src.is_relative_to((RESULTS/ROUND).resolve()) and src!=out and
            out.parent==(RESULTS/ROUND).resolve(),"Expected study and review under the registered round")
    root=read(src/"receipt.json")
    out.mkdir(exist_ok=False)
    spec=read(src/"scenario.json")
    hw=spec["hardware"]
    static={k:decode(read(src/"preflight.json")[k]["matrix"]) for k in CONTROLS}
    design,contrasts,paths,curves,thresholds=[],[],[],[],{}
    sources,raw,nights=[],[],[]
    selection=None
    independently_scored=[]
    audit_totals=dict(physical_gs=0, physical_requests=0, unique_requests=0)
    holdout_requests=0
    for day in (DESIGN,*TEST):
        for key in spec["demand_keys"]:
            folder=src/f"day{day}"/str(key)
            tag=dict(day=day,key=key)
            path=folder/"hashes.json"
            require(digest(path)==root["hashes"][path.relative_to(src).as_posix()],"Unsealed group")
            arms,logs=check_case(folder,hw,static,selection)
            count=read(folder/"execution.json")
            require(count["physical_gs"]==sum(a["gs"] for a in arms.values())-(0 if day==DESIGN else 2*CUT),
                    "Prefix charged twice")
            for k in audit_totals:
                audit_totals[k]+=count[k]
            for name,a in arms.items():
                paths.append(dict(**tag,arm=name,**{k:v for k,v in a.items() if k!="per_period_ms"}))
            sources.extend(dict(**tag,**r) for r in rows(folder/"sources.csv"))
            raw.extend(dict(**tag,**g) for g in rows(folder/"periods.csv"))
            if day==DESIGN:
                design.append({n:sum(g["reward_raw"] for g in logs[n]) for n in CONTROLS})
                independently_scored.append({name:r["reward"] for name,r in arms.items()})
                continue
            holdout_requests+=count["unique_requests"]
            nights.extend(dict(**tag,**r) for r in midnight(hw,static,logs))
            keep=selection["selected"]
            tier=selection["replica"]
            best=max(CONTROLS,key=lambda k:arms[k]["reward"])
            future=read(folder/"offline.json")["executed_as"]
            checks=[("stage","split"+tier,"whole"+tier),
                    ("tier4","split4","whole4"),("tier5","split5","whole5"),
                    ("extra_whole","whole5","whole4"),("extra_split","split5","split4"),
                    ("partial","chain","whole5"),("offline",future,best)]
            for n in ("move","back"):
                checks.extend([(n+"_v_"+ref,n,b) for ref,b in
                               (("keep",keep),("best",best),("early","early"))])
            for question,a,b in checks:
                row=contrast(arms[a],arms[b])
                contrasts.append(dict(**tag,test=question,action=a,reference=b,**row))
            for n in ("move","back"):
                for t in range(1,25):
                    def acc(k,field):
                        return sum(g[field] for g in logs[k][:CUT+t])
                    def d(field):
                        return acc(n,field)-acc(keep,field)
                    require(abs(d("reward_raw")+.01*d("penalized_ms")+d("holding")+d("switch"))<1e-7,
                            "Cohort attribution")
                    curves.append(dict(**tag,arm=n,hours=t*2,vs_keep=d("reward_raw"),
                        vs_early=acc(n,"reward_raw")-acc("early","reward_raw"),
                        vs_best_static=acc(n,"reward_raw")-max(acc(k,"reward_raw") for k in static),
                        delay_gain=-.01*d("penalized_ms"),extra_holding=d("holding"),extra_switch=d("switch")))
        if day==DESIGN:
            selection=verify_lock(design,independently_scored,read(src/"selection.json"))
    require(all(audit_totals[k]==root[k] for k in audit_totals),"Budget mismatch")
    for question in ("stage","move","back","offline"):
        subset=[r for r in contrasts if r["test"].split("_")[0]==question]
        groups={(r["day"],r["key"]) for r in subset}
        require(len(groups)==4 and len(subset)==(12 if question in ("move","back") else 4),"Incomplete groups")
        thresholds[question]={str(t):sum(all(r["pass_"+str(t)] for r in subset
            if (r["day"],r["key"])==g) for g in groups) for t in (0,1,5,10)}
    passed=all(thresholds[k]["10"]==4 for k in ("stage","move"))
    dump(out/"decision.json",dict(**audit_totals,holdout_requests=holdout_requests,selection=selection,
         counts=thresholds,pass_physical_value_gate=passed,study_sha=read(src/"identity.json")["commit"]))
    for f,rs in (("contrasts",contrasts),("summary",paths),("curves",curves),("midnight_proxy",nights),
                 ("sources",sources),("raw",raw)):
        table(out/(f+".csv"),rs)
    return contrasts,raw,curves,selection

def plots(out, contrasts, raw, curves, selection):
    os.environ["MPLCONFIGDIR"]=str(out.parent/"chart-cache")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({"font.family":"Microsoft YaHei","axes.unicode_minus":False,
                         "axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#c3ccd3",
                         "axes.labelcolor":"#263f50","text.color":"#172f42","axes.titlelocation":"left",
                         "axes.titleweight":"bold","xtick.color":"#39576a","ytick.color":"#39576a",
                         "figure.facecolor":"white","font.size":10})
    colors={"whole4":"#728198","whole5":"#16467d","split4":"#ca9073","split5":"#bb501e",
            "chain":"#268576","move":"#a03d72","early":"#7554bd","back":"#107681",
            "offline":"#14131b"}
    names=dict(whole4="整链 4",whole5="整链 5",split4="分阶段 4",split5="分阶段 5",
               chain="部分共址 5",move="换位",early="提前静态",back="8 小时后换回",offline="离线重放")
    keys=sorted({r["key"] for r in raw})
    def save(fig,name):
        with (out/name).open("xb") as f:
            fig.savefig(f,format="png",dpi=150)
        plt.close(fig)
    def grid(ax):
        ax.grid(axis="y",color="#dce4ea",lw=.75)
        ax.tick_params(length=0,pad=5)
        ax.margins(x=.025,y=.13)
    for day in (DESIGN,*TEST):
        registered=list(CONTROLS)
        if day in TEST:
            registered+=["early","move","back"]
            if any(r["day"]==day and r["arm"]=="offline" for r in raw):
                registered.append("offline")
        fig,axes=plt.subplots(2,2,figsize=(13.4,7.5),sharex=True,sharey="row")
        fig.subplots_adjust(left=.09,right=.975,top=.80,bottom=.126,hspace=.25,wspace=.11)
        fig.text(.048,.937,"环境 C   /   "+("设计日" if day==DESIGN else "工作日起始" if day==23 else "周末起始")
                 +f"    D{day}     ·     两小时原始值",fontsize=17,weight="bold")
        for c,key in enumerate(keys):
            axes[0,c].set_title(f"需求键  {key}")
            for i,(field,lab) in enumerate((("reward_raw","原始 Reward"),("penalized_ms","全请求惩罚 E2E（ms）"))):
                ax=axes[i,c]
                grid(ax)
                for a in registered:
                    rs=[r for r in raw if r["day"]==day and r["key"]==key and r["arm"]==a]
                    if not rs: continue
                    ax.plot([int(r["gs"]) for r in rs],[float(r[field]) for r in rs],
                            color=colors[a],label=names[a],lw=1.55,marker=".",ms=4,
                            ls="-" if a in CONTROLS else "--")
                if day in TEST:
                    for t in [5.5,9.5]:
                        ax.axvline(t,lw=1,ls=":",color="#647782")
                if c==0: ax.set_ylabel(lab)
                if i==1: ax.set_xlabel("GS")
                ax.set_xticks(range(1,13) if day==DESIGN else range(1,30,2))
        handles=[Line2D([0],[0],color=colors[n],lw=2,ls="-" if n in CONTROLS else "--",label=names[n])
                 for n in registered]
        fig.legend(handles=handles,ncol=len(handles),columnspacing=1.35,frameon=False,loc="upper center",
                   bbox_to_anchor=(.51,.90))
        note="同一到达批次、同一调度器。每条路径连续运行，所有窗口均保留。"
        if day in TEST:
            note+="  竖线标记首次换位与回切时刻。重合曲线可查原始表，完全相同的恢复复验不重复绘制。"
        fig.text(.05,.025,note,color="#445d6e")
        save(fig,f"raw_day{day}.png")
    fig,axes=plt.subplots(2,2,figsize=(12.6,7.8),sharex=True,sharey=True)
    fig.subplots_adjust(left=.092,right=.975,top=.818,bottom=.118,hspace=.32,wspace=.10)
    fig.text(.05,.935,"同状态分叉   /   换位后 48 小时的累计净回报差",fontsize=17,weight="bold")
    for i,day in enumerate(TEST):
        for j,key in enumerate(keys):
            ax=axes[i,j]
            ax.set_title(f"D{day}   ·   {key}")
            grid(ax)
            ax.axhline(0,color="#66767f",lw=1)
            ax.axvline(8,ls=":",color="#566879")
            for name in ("move","back"):
                rs=[r for r in curves if r["day"]==day and r["key"]==key and r["arm"]==name]
                ax.plot([r["hours"] for r in rs],[r["vs_keep"] for r in rs],label=names[name],
                        color=colors[name],lw=2,marker="o",ms=3.2,ls="-" if name=="move" else "--")
            if not j: ax.set_ylabel("相对 KEEP 的累计净回报差")
            if i: ax.set_xlabel("换位后小时数")
            ax.set_xticks([2,8,16,24,32,40,48])
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="upper center",bbox_to_anchor=(.5,.898),ncol=2,frameon=False)
    fig.text(.05,.025,"正值表示优于持续保持布局。自起点累计，包含在途请求的结算差、持有费及全部切换费。竖线为回切时刻。",color="#465d6f")
    save(fig,"fork.png")
    fig,axes=plt.subplots(1,2,figsize=(12.6,6.5),sharey=True)
    fig.subplots_adjust(left=.237,right=.96,top=.78,bottom=.14,wspace=.18)
    fig.text(.045,.915,"环境 C   /   实际部署收益",fontsize=18,weight="bold")
    fig.text(.045,.85,"四组留出对照分别显示，向右为改善。净回报按每期 10 ms 对应 0.1 计算，计入完整费用。",fontsize=11)
    labels=[("stage","分阶段对整链 · "+selection["replica"]+" 份"),("extra_whole","整链 · 5 份对 4 份"),
            ("extra_split","分阶段 · 5 份对 4 份"),("move_v_keep","换位对 KEEP"),
            ("back_v_keep","换回对 KEEP"),("move_v_early","换位对提前静态"),("offline","离线对受测最佳静态")]
    for ax,metric,title in zip(axes,["delay_saved_ms","net_ms_per_gs"],["请求加权时延改善（ms）","净回报等效时延改善（ms / GS）"]):
        ax.set_title(title,pad=14)
        ax.axvline(0,color="#4f697c",lw=1.1)
        if metric=="net_ms_per_gs": ax.axvline(10,color="#c47736",ls="--",lw=1)
        grid(ax)
        for pos,(name,_) in enumerate(labels):
            vals=[r[metric] for r in contrasts if r["test"]==name]
            ax.plot([min(vals),max(vals)],[pos,pos],lw=3,color="#bfd0da")
            for k,v in enumerate(vals):
                ax.scatter(v,pos+(k-1.5)*.10,s=32,color="#167864" if v>0 else "#af4939" if v<0 else "#607582",
                           marker="s" if k>1 else "o",zorder=3)
        ax.set_yticks(range(len(labels)),[lab for _,lab in labels])
        ax.margins(x=.14)
    axes[0].invert_yaxis()
    fig.text(.046,.036,"圆点为工作日起始，方点为周末起始。每种形状上方为需求 13，下方为需求 17。虚线为研究筛查线。",color="#465d6f")
    save(fig,"value.png")


def attribution(out):
    """Exploratory. Service mixture is observed, not an extra optimization target."""
    import matplotlib.pyplot as plt
    fields=["e2e","cpu","wireless","access","inter","penalty"]
    data=rows(out/"services.csv")
    labels=["交通视频","图像检索","行为识别","声事件","振动诊断","语音识别","点云","空气监测","手势","OCR"]
    by_service=[]
    for i,label in enumerate(labels):
        subset=[r for r in data if int(r["service"])==i]
        def mean(prefix):
            rs=[r for r in subset if r["arm"].startswith(prefix)]
            count=sum(int(r["arrived"]) for r in rs)
            return count,np.array([sum(float(r[f+"_ms"])*int(r["arrived"]) for r in rs)/count
                                   for f in fields])
        n,a=mean("whole")
        m,b=mean("split")
        require(n==m and np.isclose((a-b)[0],(a-b)[1:].sum()),"Service totals")
        by_service.append(dict(service=i,label=label,requests=n,whole_ms=a[0],split_ms=b[0],
                          **dict(zip(fields,a-b))))
    total=sum(r["requests"] for r in by_service)
    for row in by_service:
        row["aggregate_saved_ms"]=row["requests"]*row["e2e"]/total
    table(out/"by_service.csv",by_service)
    fig,axes=plt.subplots(1,2,figsize=(12,6.7),sharey=True)
    fig.subplots_adjust(left=.14,right=.94,top=.78,bottom=.125,wspace=.24)
    fig.text(.052,.918,"阶段独立放置   /   哪些业务获益，哪些承担代价",weight="bold",fontsize=17)
    fig.text(.052,.855,"四组留出请求合并，按实际请求数加权。横轴正值表示分阶段布局更快，负值表示整链布局更快。",fontsize=11)
    for ax,key,title in zip(axes,["e2e","aggregate_saved_ms"],["该业务平均时延改善（ms）","对全网平均时延的贡献（ms）"]):
        y=np.arange(len(labels))
        values=[r[key] for r in by_service]
        ax.barh(y,values,height=.6,color=["#197c6e" if v>0 else "#b24f40" for v in values])
        ax.set_title(title,pad=11)
        ax.set_yticks(y,labels)
        ax.tick_params(length=0,pad=6)
        ax.axvline(0,color="#445a6c",lw=.95)
        limit=max(map(abs,values)) or 1.
        ax.set_xlim(-1.33*limit,1.33*limit)
        for j,v in enumerate(values):
            ax.text(v+(.03 if v>0 else -.03)*limit,j,f"{v:+.2f}",va="center",
                    ha="left" if v>0 else "right",fontsize=10)
    axes[0].invert_yaxis()
    fig.text(.05,.03,"同副本数、相同请求、冻结同一 S。右侧各项之和等于全网请求加权的惩罚时延改善，不含费用。",color="#445d6e")
    with (out/"by_service.png").open("xb") as f:
        fig.savefig(f,format="png",dpi=150)
    plt.close(fig)


def review(src,out,traces=False):
    src,out=Path(src).resolve(),Path(out).resolve()
    data=process(src,out)
    plots(out,*data)
    if traces:
        explain(src,out)
        attribution(out)
    print((out/"decision.json").read_text())


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--review",required=True,type=Path)
    parser.add_argument("--output",required=True,type=Path)
    parser.add_argument("--with-local-traces",action="store_true")
    args=parser.parse_args()
    review(args.review,args.output,args.with_local_traces)
