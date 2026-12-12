"""Offline verification of branch accounting at and beyond a checkpoint."""
import csv
from hashlib import sha256
from pathlib import Path
import json
import subprocess

import numpy as np

from ..paths import PROJECT, RESULTS
from ..configuration import digest
from .environment_b import dump, table
from .environment_b_build import PREVIEW, routes
from .environment_b_design import fees, legal
from .environment_b_pair import require, stats, H
from .environment_b_transfer import paths
from .environment_b_transfer_audit import read, arrays, decompose
from .environment_b_fork import ROUND, HARDWARE, DAYS, KEYS, CUT, TOTAL, AFTER, candidate

ARMS = ("keep","move","early")
HORIZONS = (1,4,8,12,24)
COMPONENTS = ("wireless","access","inter","cpu","penalty","cpu_idle","inter_idle")


def crossings(values):
    """First and sustained positive endpoints, in hours. No interpolation."""
    positive = np.asarray(values)>0
    def first(test):
        return int(2*(np.argmax(test)+1)) if test.any() else None
    return first(positive),first(np.logical_and.accumulate(positive[::-1])[::-1])


def gains(logs,steps):
    """Include crossing arrivals by comparing complete start-to-end accounts."""
    end=CUT+steps
    def total(a,k):
        return sum(g[k] for g in logs[a][:end])
    def delta(k):
        return total("move",k)-total("keep",k)
    keep,move,early=[total(a,"reward_raw") for a in ARMS]
    delay=-.01*delta("penalized_ms")
    holding,switch=delta("holding"),delta("switch")
    require(abs(delay-holding-switch-(move-keep))<1e-8,"Double-counted costs")
    return dict(vs_keep=move-keep,vs_early=move-early,vs_best_static=move-max(keep,early),
                delay_gain=delay,extra_holding=holding,switch_cost=switch,
                early_vs_keep=early-keep)


def verify_plan(folder,hw,net,batch,offsets,logs,buf):
    info=read(folder/"decision.json")
    require(digest(folder/"fork.chk")==info["checkpoint_sha256"],"Changed checkpoint")
    old,new=[np.unpackbits(np.frombuffer(bytes.fromhex(info[k]),dtype="u1")).reshape(28,32).astype(bool)
             for k in ("old","new")]
    require(np.array_equal(old,paths(hw,net[2])["chain"][0]) and legal(new,hw),"Changed control")
    start,end=offsets[CUT-1:CUT+1]
    hosts,terminal=buf["keep"][1:]
    ix=np.flatnonzero((terminal[start:end]>0)&(terminal[start:end]<=CUT*H))+start
    require(len(ix)==info["observed"],"Leaked completion")
    load=np.array(logs["keep"][CUT-1]["utilization"][:32])
    y,details=candidate(old,hw,net[2],batch[ix],hosts[ix],load)
    require(np.array_equal(y,new) and all(info[k]==v for k,v in details.items()),"Candidate mismatch")
    for p in range(CUT):
        for k in ("queues_300s","stage_dispatches","active","utilization"):
            require(logs["keep"][p][k]==logs["move"][p][k],"Prefix resource mismatch")
    for a in ARMS:
        last=None
        for p,row in enumerate(logs[a]):
            layout = new if a=="early" or (a=="move" and p>=CUT) else old
            if last is None:
                last=layout
            require(fees(layout,last,hw)==(row["holding"],row["switch"]) and
                    int((layout!=last).sum())==row["changed_bits"],"Cost or action error")
            last=layout
    return info,old,new


def audit_case(root,h,day,key):
    folder=root/str(h)/f"day{day}"/str(key)
    for f,expected in read(folder/"hashes.json").items():
        require(digest(folder/f)==expected,"Input archive changed")
    hw=read(PREVIEW/f"hardware_{h}.json")
    net=routes(hw)
    batch=np.load(folder/"requests.npy",mmap_mode="r")
    tape=read(folder/"input.json")
    fingerprint=sha256(batch).hexdigest()
    require(fingerprint==tape["abi_sha256"],"Different demand")
    offsets=[r["first"] for r in tape["records"]]
    require(len(offsets)==TOTAL+1,"Missing periods")
    with (folder/"summary.csv").open() as f:
        summaries=list(csv.DictReader(f))
    require(len(summaries)==3 and all(r["request_sha256"]==fingerprint for r in summaries),"Not paired")
    logs={a:list(map(json.loads,(folder/f"{a}.jsonl").read_text().splitlines())) for a in ARMS}
    buf={a:arrays(folder,a) for a in ARMS}
    info,old,new=verify_plan(folder,hw,net,batch,offsets,logs,buf)
    tag=dict(hardware=h,day=day,demand=key)
    heads = np.cumsum([0]+[len(c) for c in hw["services"][:-1]])
    windows,summary,curves,services=[],[],[],[]
    by_arm={}
    for a in ARMS:
        ticks,hosts,terminal=buf[a]
        values=[]
        changed_service=info["service"]
        affected=0
        duration=0.
        total_delay=0.
        for p,row in enumerate(logs[a]):
            start,end=offsets[p:p+2]
            sl=slice(start,end)
            b,t,x,e=batch[sl],ticks[sl],hosts[sl],terminal[sl]
            require(sha256(e).hexdigest()==row["terminal_sha256"] and row["arrived"]==end-start,"Terminal hash")
            for j in range(3):
                selected=x[:,j]>0
                changed=(t[selected,j,0]>=CUT*H) if a=="move" else np.full(int(selected.sum()),a=="early")
                k=heads[b["service"][selected]]+j
                n=x[selected,j]-1
                require(np.where(changed,new[k,n],old[k,n]).all(),"Ineligible dispatch")
            z=decompose(b,t,x,e,hw,net)
            v={k:float(z[k].mean()) for k in COMPONENTS}
            require(abs(z["e2e"].mean()-row["penalized_ms"])<1e-7 and
                    abs(row["reward_raw"]+.01*z["e2e"].mean()+row["holding"]+row["switch"])<1e-8,
                    "Period conservation")
            if p>=CUT:
                affected+=int((b["service"]==changed_service).sum())
                duration+=z["e2e"][b["service"]==changed_service].sum()
                total_delay+=z["e2e"].sum()
            values.append(dict(**tag,arm=a,gs=p+1,arrived=end-start,
                **{k:row[k] for k in ("completed_ms","penalized_ms","p99_completed_ms","timeouts",
                  "reward_raw","holding","switch","active","changed_bits","cpu_peak_util","wired_peak_util")},
                **v,src_util=row["utilization"][info["src"]],dst_util=row["utilization"][info["dst"]]))
        require(len(values)==TOTAL,"Missing GS")
        windows.extend(values)
        by_arm[a]=values
        n=offsets[TOTAL]-offsets[CUT]
        services.append(dict(**tag,arm=a,service=info["service"],affected_n=affected,rest_n=n-affected,
            affected_ms=duration/affected,rest_ms=(total_delay-duration)/(n-affected)))
        for step in HORIZONS:
            sl=slice(offsets[CUT],offsets[CUT+step])
            e=terminal[sl]
            totals=stats(np.where(e<0,-1.,e-batch["t"][sl]))
            part=values[CUT:CUT+step]
            agg={k:sum(r[k]*r["arrived"] for r in part)/totals["arrived"] for k in COMPONENTS}
            summary.append(dict(**tag,arm=a,hours=step*2,**totals,**agg,
                reward=sum(r["reward_raw"] for r in part),holding=sum(r["holding"] for r in part),
                switch=sum(r["switch"] for r in part),end_active=part[-1]["active"],
                src_util=np.mean([r["src_util"] for r in part]),dst_util=np.mean([r["dst_util"] for r in part])))
    prefix=gains(logs,0)["vs_keep"]
    for step in range(1,AFTER+1):
        curves.append(dict(**tag,hours=step*2,prefix_delta=prefix,**gains(logs,step)))
    rows={r["arm"]:r for r in summary if r["hours"]==2*AFTER}
    first,sustained=crossings([g["vs_keep"] for g in curves])
    delta={k:rows["move"][k]-rows["keep"][k] for k in
           ("penalized_ms","p99_completed_ms","timeouts",*COMPONENTS,"src_util","dst_util")}
    case=dict(**curves[-1],**{k:info[k] for k in ("stage","service","src","dst","active","source_util",
            "target_util","old_idle_s","new_idle_s")},first_h=first,sustained_h=sustained,
            positive_windows=sum(m["reward_raw"]>k["reward_raw"] for m,k in
                zip(by_arm["move"][CUT:],by_arm["keep"][CUT:])),**delta)
    return case,windows,summary,curves,services


def analyze(root,out):
    base=(RESULTS/ROUND).resolve()
    require(root.parent==base and out.parent==base,"Archive path")
    receipt=read(root/"receipt.json")
    for f,h in receipt["hashes"].items():
        require(digest(root/f)==h,"Unsealed state")
    out.mkdir()
    tables=dict(cases=[],windows=[],horizons=[],curves=[],services=[])
    for h in HARDWARE:
        for day in DAYS:
            for key in KEYS:
                case,*groups=audit_case(root,h,day,key)
                tables["cases"].append(case)
                for name,chunk in zip(("windows","horizons","curves","services"),groups):
                    tables[name].extend(chunk)
                print("PASS",h,day,key,flush=True)
    for name,rows in tables.items():
        table(out/(name+".csv"),rows)
    def count(rows):
        return sum(r["arrived"] for r in rows)
    windows=tables["windows"]
    actual=[r for r in windows if r["arm"]!="move" or r["gs"]>CUT]
    require(len(actual)==receipt["physical_gs"],"Budget mismatch")
    dump(out/"audit.json",dict(commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=PROJECT,
         text=True).strip(),source=digest(Path(__file__)),run=read(root/"identity.json")["commit"],
         physical_gs=len(actual),requests_executed=count(actual),timeouts=sum(r["timeouts"] for r in actual),
         unique_requests=count(r for r in windows if r["arm"]=="keep" and r["hardware"]==HARDWARE[0]),
         hashes={p.name:digest(p) for p in sorted(out.glob("*.csv"))}))
