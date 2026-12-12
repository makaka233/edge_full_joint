"""Derived tables/figure only. No new timings or simulation."""
import csv
import json
import os
from pathlib import Path

import numpy as np

from ..configuration import digest
from ..paths import CONFIG, PROJECT
from .environment_b import dump, table
from .environment_b_pair import require


def summarize(src: Path, out: Path, commit):
    src=src.resolve()
    require(src.parent==out.parent and src!=out, "Use two separate folders of this round")
    def read(stem):
        return json.loads((src/(stem+".json")).read_text(encoding="utf8"))
    def rows(stem):
        with (src/(stem+".csv")).open(encoding="utf8",newline="") as f:
            return list(csv.DictReader(f))
    proof=read("receipt")
    require(not proof["portable"], "Readout needs the full Windows audit")
    for f, stamp in proof["sha256"].items():
        require(Path(f).name==f and digest(src/f)==stamp,"Changed audit data")
    identity=read("identity")
    require(identity["commit"]==proof["commit"], "Run version mismatch")
    config=CONFIG/"city_workloads.json"
    require(identity["hashes"][config.relative_to(PROJECT).as_posix()]==digest(config), "Workload changed")
    raw=json.loads(config.read_text(encoding="utf8"))
    out.mkdir(exist_ok=False)
    stages=rows("history_stages")
    costs=[r for r in rows("stage_tradeoffs") if r["pairs"]=="all"]
    payload={(int(r["service"]),int(r["boundary"])):r for r in rows("payload")}
    register=[]
    for sid, item in enumerate(raw["services"]):
        for j,(name,ms,ram,ssd) in enumerate(item["stages"]):
            k=len(register)
            stat=costs[k]
            require((int(stat["service"]),int(stat["stage"]))==(sid,k), "Wrong stage order")
            b,c=payload[sid,j],payload[sid,j+1]
            r=dict(service=item["name"],stage=k,operation=name,
                   synthetic_in_B=b["serialized_B"],in_method=b["method"],
                   synthetic_out_B=c["serialized_B"],out_method=c["method"],
                   synthetic_ms_at_10_CU_s=ms,synthetic_ram_GiB=ram,synthetic_ssd_GiB=ssd,
                   remote_faster=int(stat["remote_faster"]),pairs=int(stat["n"]),
                   measured_device_classes=0)
            for arm in ("whole5","split5"):
                a,=[x for x in stages if x["arm"]==arm and int(x["stage"])==k]
                r[arm+"_work_fast_pct"]=100*float(a["strong_fraction"])
                r[arm+"_region_changes"]=int(a["region_changes"])
            register.append(r)
    require(len(register)==28, "Incomplete registry")
    table(out/"stage_register.csv",register)
    chart(out,register,rows("history_nodes"),proof["actions"])
    dump(out/"readout.json",dict(commit=commit, source_commit=identity["commit"],
         input_receipt=digest(src/"receipt.json"), physical_gs=0, updates=0,
         register=digest(out/"stage_register.csv"), figure=digest(out/"resource_fit.png")))


def chart(out,register,sites,actions):
    os.environ["MPLCONFIGDIR"]=str(out.parent/"chart_cache")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family":"Microsoft YaHei","font.size":10,
                        "text.color":"#143450","axes.titleweight":"bold","axes.titlelocation":"left",
                        "axes.spines.top":False,"axes.spines.right":False,"axes.spines.left":False,
                        "axes.spines.bottom":False,"axes.labelcolor":"#334c62","axes.titlecolor":"#143450"})
    fig,(left,right)=plt.subplots(1,2,figsize=(13.2,7.7),gridspec_kw={"width_ratios":[1,1.2]})
    fig.subplots_adjust(top=.79,bottom=.18,left=.12,right=.94,wspace=.45)
    fig.text(.04,.925,"算力集中在少量节点，迁入这些节点的空间有多大？",fontsize=18,weight="bold")
    fig.text(.04,.867,"环境 C    /    四条留出轨迹，1,572 万次请求。左侧为真实派发，右侧为空载局部比较。",fontsize=11)
    left.set_title("六台高算力节点的容量与工作量",pad=16)
    arms=["whole5","split5"]
    shares=[sum(float(r["share"]) for r in sites if r["arm"]==arm and float(r["cpu"])>=18) for arm in arms]
    cpu=[float(r["cpu"]) for r in sites if r["arm"]==arms[0]]
    shares.insert(0,sum(c for c in cpu if c>=18)/sum(cpu))
    ys=[8.4,7.1,5.8]
    left.set(xlim=(0,1.05),ylim=(0,10),yticks=ys,yticklabels=["额定算力","整链 5 份","分阶段 5 份"],xticks=[])
    left.barh(ys,[1]*3,height=.58,color="#edf1f4")
    left.barh(ys,shares,height=.58,color=["#728ca3","#155b89","#267d70"])
    for y,v in zip(ys,shares):
        left.text(v-.017,y,f"{v:.2%}",ha="right",va="center",color="white",weight="bold")
    left.tick_params(length=0)
    left.text(-.19,4.35,"满足 RAM 和 SSD 限制的动作数",fontsize=12,weight="bold")
    for i,(name,field) in enumerate([("单副本搬迁","legal_moves"),("其中迁至高算力节点","to_fast"),
                                      ("高算力节点之间互换","between_fast")]):
        y=2.72-.98*i
        left.text(-.19,y,name,va="center",fontsize=10)
        for x,key,label in zip([.61,.98],arms,["整链","分阶段"]):
            if i==0:left.text(x,3.55,label,ha="right")
            left.text(x,y,f"{actions[key][field]:,}",va="center",ha="right",
                      color="#ba5129" if i==1 else "#143450",weight="bold",fontsize=12)
    right.set_title("更快节点抵消传输代价的站点对占比",pad=16)
    names=["交通视频","图像检索","行为识别","声事件","振动诊断","语音识别","点云","空气监测","手势","OCR"]
    values=np.full((10,3),np.nan)
    for i,service in enumerate(dict.fromkeys(r["service"] for r in register)):
        for j,r in enumerate(a for a in register if a["service"]==service):
            values[i,j]=100*r["remote_faster"]/r["pairs"]
    right.imshow(values,aspect="auto",vmin=0,vmax=100,cmap="Blues")
    right.set(yticks=range(10),yticklabels=names,xticks=range(3),xticklabels=["阶段 1","阶段 2","阶段 3"])
    right.tick_params(length=0,pad=7)
    for i,j in np.ndindex(values.shape):
        v=values[i,j]
        right.text(j,i,"—" if np.isnan(v) else f"{v:.1f}%",ha="center",va="center",
                   color="white" if v>=60 else "#143450",weight="bold")
    fig.text(.04,.084,"高算力指 18 或 22 CU/s。工作量按派发 CU 计。交换只核对容量，尚未测量收益。",color="#435f74")
    fig.text(.04,.044,"每阶段枚举 433 对从较慢到较快的站点。输入已在源节点，只计当前阶段及传输，未加队列、费用与部署限制。",color="#435f74")
    fig.savefig(out/"resource_fit.png",dpi=145)
    plt.close(fig)
