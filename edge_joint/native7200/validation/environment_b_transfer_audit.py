"""Post-process frozen transfer runs. No DLL or scheduler required."""
import csv
import json
from pathlib import Path
import subprocess
from hashlib import sha256
import numpy as np

from ..configuration import digest
from ..paths import PROJECT, RESULTS
from .environment_b import dump, table
from .environment_b_build import PREVIEW, routes
from .environment_b_transfer import ROUND, HARDWARE, DAYS, KEYS
from .environment_b_pair import require, H

ARMS = ("base","office","chain","clock")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def decompose(batch, ticks, nodes, end, hw, routing):
    """Clock split in ms. Unreached resources end at the request deadline."""
    hops,_,delay,_ = routing
    src = batch["ap"]
    service = batch["service"]
    t = batch["t"]
    terminal = abs(end)
    dispatched = nodes>0
    dst = nodes.astype(np.int32)-1
    started = ticks[:,:,1]>0
    ready = np.where(dispatched,ticks[:,:,0],terminal[:,None])
    cpu = np.where(started,ticks[:,:,1],terminal[:,None])
    finish = np.column_stack((ready[:,1:],terminal))
    count = np.array(list(map(len,hw["services"])))[service]
    possible = np.arange(3)<count[:,None]
    require((end!=0).all() and ((end<0)|(dispatched.sum(1)==count)).all() and
            not (dispatched & ~possible).any() and not (started & ~dispatched).any() and
            not (dispatched[:,1:] & ~started[:,:-1]).any() and
            not ((end>0)[:,None] & possible & ~started).any(),"Stage coverage")
    require((ready[:,0]>=t).all() and (cpu>=ready).all() and (finish>=cpu).all(),"Stage clock")
    require(np.allclose((terminal-t)[end<0],1.5,atol=1e-8,rtol=0),"Deadline")
    wire = (cpu-ready)*1000
    compute = (finish-cpu)*1000
    penalty = (end<0)*10000.
    parts = dict(wireless=(ready[:,0]-t)*1000,access=wire[:,0],inter=wire[:,1:].sum(1),
                 cpu=compute.sum(1),penalty=penalty)
    total = np.where(end<0,11500.,(terminal-t)*1000)
    require(np.allclose(sum(parts.values()),total,atol=1e-7,rtol=0),"Unbalanced latency")
    prev = np.column_stack((src,dst[:,:-1]))
    same = (prev==dst)&dispatched
    require(not wire[same].any(),"Wire time on same host")
    first = np.cumsum([0]+[len(c) for c in hw["services"][:-1]])
    k = np.where(possible,first[service,None]+np.arange(3),0)
    idle_wire = np.array(hw["input_Mbit"])[k]*delay[prev,dst]*1000*started
    work = (np.asarray(hw["work_by_host_CU"])[k,dst] if "work_by_host_CU" in hw
            else np.array(hw["work_CU"])[k])
    idle_cpu = work/np.array(hw["cpu_CU_s"])[dst]*1000*started
    # C++ can co-finish jobs within its round-off tolerance.
    full = end>0
    require((wire[full]>=idle_wire[full]-.001).all() and
            (compute[full]>=idle_cpu[full]-.001).all(),"Below uncongested service time")
    cross = (prev//8!=dst//8)&dispatched
    parts.update(e2e=total,transitions=dispatched[:,1:].sum(1),local=same[:,1:].sum(1),
                 cross=cross[:,1:].sum(1),hops=(hops[prev,dst]*dispatched)[:,1:].sum(1),
                 inter_idle=idle_wire[:,1:].sum(1)*full,cpu_idle=idle_cpu.sum(1)*full,
                 first_cpu=compute[:,0],timeouts=(~full).astype(int))
    return parts


def paired(base,actual,bx,x):
    delta = actual["e2e"]-base["e2e"]
    rest = delta-(actual["inter"]-base["inter"])
    return dict(absolute=np.abs(delta),rest_absolute=np.abs(rest),
                reduced=(np.abs(delta)<np.abs(rest)-1e-6).astype(int),
                increased=(np.abs(delta)>np.abs(rest)+1e-6).astype(int),
                changed_first=(x[:,0]!=bx[:,0]).astype(int),
                changed_chain=(x[:,1:]!=bx[:,1:]).any(1).astype(int))


def collapse(totals):
    n = totals.pop("n")
    out = {k:v/n for k,v in totals.items()}
    for f in ("local","cross","hops"):
        out[f] = totals[f]/totals["transitions"] if totals["transitions"] else None
    out.update(n=int(n),transitions=int(totals["transitions"]),timeouts=int(totals["timeouts"]))
    return out


def summarize(series):
    return collapse(dict(n=len(series["e2e"]),**{k:float(v.sum()) for k,v in series.items()}))


def contrast(row,base):
    diff = row["e2e"]-base["e2e"]
    wire = row["inter"]-base["inter"]
    return dict(delta_ms=diff,inter_delta_ms=wire,other_delta_ms=diff-wire,
                net_shrink_ms=abs(diff-wire)-abs(diff),
                abs_shrink_ms=row["rest_absolute"]-row["absolute"])


def arrays(folder,name):
    return tuple(np.load(folder/(name+"_"+suffix+".npy"),mmap_mode="r",allow_pickle=False)
                 for suffix in ("ticks","hosts","terminal"))

def audit_day(root,h,day,key):
    src = root/str(h)/f"day{day}"/str(key)
    for name,expected in read(src/"hashes.json").items():
        require(digest(src/name)==expected,"Modified file "+str(src/name))
    hw = read(PREVIEW/f"hardware_{h}.json")
    network = routes(hw)
    batch = np.load(src/"requests.npy",mmap_mode="r",allow_pickle=False)
    info = read(src/"input.json")
    require(sha256(batch).hexdigest()==info["abi_sha256"],"Tape identity")
    with (src/"summary.csv").open() as f:
        daily = {r["arm"]:r for r in csv.DictReader(f)}
    buf = {a:arrays(src,a) for a in ARMS}
    detail = {a:list(map(json.loads,(src/f"{a}.jsonl").read_text().splitlines())) for a in ARMS}
    code = read(root/str(h)/"layouts.json")
    maps = {a:np.unpackbits(np.frombuffer(bytes.fromhex("".join(code[a])),dtype="u1")).reshape(12,28,32)
            for a in ARMS}
    fields = dict(hardware=h,day=day,demand=key)
    by_service = {a:{} for a in ARMS}
    windows = []
    heads = np.cumsum([0]+[len(c) for c in hw["services"][:-1]])
    for p,record in enumerate(info["records"][:-1]):
        sl = slice(record["first"],record["first"]+record["count"])
        b = batch[sl]
        sid = b["service"]
        base = None
        for a in ARMS:
            tick,x,end = (z[sl] for z in buf[a])
            row = detail[a][p]
            require(sha256(end).hexdigest()==row["terminal_sha256"],"Terminal identity")
            # A request may be dispatched under two successive layouts.
            for j in range(3):
                chosen = x[:,j]>0
                period = np.minimum(11,(tick[chosen,j,0]/H).astype(int))
                require(maps[a][period,heads[sid[chosen]]+j,x[chosen,j]-1].all(),"Invalid dispatch")
            s = decompose(b,tick,x,end,hw,network)
            if base is None:
                base,bx = s,x
            s.update(paired(base,s,bx,x))
            summary = summarize(s)
            require(abs(summary["e2e"]-row["penalized_ms"])<1e-7 and
                    abs(row["reward_raw"]+.01*summary["e2e"]+row["holding"]+row["switch"])<1e-8,
                    "Period accounting")
            if a=="base":
                reference = summary
            windows.append(dict(**fields,arm=a,gs=p+1,**summary,**contrast(summary,reference),
                                reward=row["reward_raw"],holding=row["holding"],switch=row["switch"]))
            for k,v in dict(n=None,**s).items():
                by_service[a][k] = by_service[a].get(k,0)+np.bincount(sid,weights=v,minlength=10)
    services,totals = [],[]
    for a in ARMS:
        groups = by_service[a]
        for i in range(10):
            z = collapse({k:float(v[i]) for k,v in groups.items()})
            services.append(dict(**fields,arm=a,service=i,**z,
                                 **contrast(z,services[i] if a!="base" else z)))
        z = collapse({k:float(v.sum()) for k,v in groups.items()})
        row = daily[a]
        require(abs(z["e2e"]-float(row["penalized_ms"]))<1e-7 and z["n"]==int(row["arrived"]) and
                row["request_sha256"]==info["abi_sha256"],"Daily accounting")
        totals.append(dict(**fields,arm=a,**z,**contrast(z,totals[0] if totals else z),
                           p99_ms=float(row["p99_completed_ms"]),reward=float(row["reward"]),
                           holding=float(row["holding"]),switch=float(row["switch"]),
                           max_cpu=float(row["cpu_peak_util"]),max_wired=float(row["wired_peak_util"])))
    return totals,windows,services


def analyze(src,out):
    base=(RESULTS/ROUND).resolve()
    require(src.parent==base and out.parent==base,"Analysis paths outside registered round")
    received = read(src/"receipt.json")
    require(len(received["hashes"])==len(HARDWARE)*len(DAYS)*len(KEYS),"Incomplete audit")
    for name,expected in received["hashes"].items():
        require(digest(src/name)==expected,"Changed receipt")
    out.mkdir()
    all_days,all_periods,all_services=[],[],[]
    for h in HARDWARE:
        for d in DAYS:
            for key in KEYS:
                rows=audit_day(src,h,d,key)
                for dest,chunk in zip((all_days,all_periods,all_services),rows):
                    dest.extend(chunk)
                print("PASS",h,d,key,flush=True)
    require(len(all_periods)==received["physical_gs"],"Unexpected GS")
    table(out/"days.csv",all_days)
    table(out/"windows.csv",all_periods)
    table(out/"services.csv",all_services)
    dump(out/"audit.json",dict(commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=PROJECT,
        text=True).strip(),source=digest(Path(__file__)),run=read(src/"identity.json")["commit"],
        gs=len(all_periods),unique_requests=sum(r["n"] for r in all_days
            if r["arm"]=="base" and r["hardware"]==HARDWARE[0]),
        executions=sum(r["n"] for r in all_days),timeouts=sum(r["timeouts"] for r in all_days),
        hashes={p.name:digest(p) for p in out.glob("*.csv")}))
