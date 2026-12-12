"""Explanatory analysis of logged placement, service and resource paths. Zero new GS."""
from pathlib import Path
import json
import numpy as np

from ..configuration import digest
from .environment_b import table
from .environment_b_build import routes
from .environment_b_pair import H, require
from .environment_b_transfer_audit import decompose, arrays
from .city_value import TEST


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def case(group,hw,pair):
    """Decompose clocks and count dispatches. No inference or re-selection."""
    stamps=read(group/"hashes.json")
    for name,stamp in stamps.items():
        if name.endswith(".npy"):
            require(digest(group/name)==stamp, "Changed "+name)
    records=read(group/"input.json")["records"]
    batch=np.load(group/"requests.npy",mmap_mode="r")
    k=read(group/"decision.json")
    count=records[-1]["first"]
    net=routes(hw)
    parts_by_service=[]
    for name in pair:
        clocks,hosts,terminal=arrays(group,name)
        counters={}
        for row in records[:-1]:
            start=row["first"]
            sl=slice(start,start+row["count"])
            items=batch[sl]
            ids=items["service"]
            parts=decompose(items,clocks[sl],hosts[sl],terminal[sl],hw,net)
            # Compare contention to idle only for complete requests.
            complete=terminal[sl]>0
            parts["cpu_extra"]=(parts["cpu"]-parts["cpu_idle"])*complete
            parts["inter_extra"]=(parts["inter"]-parts["inter_idle"])*complete
            parts["n"]=np.ones(len(items))
            for field,values in parts.items():
                counters.setdefault(field,np.zeros(10))
                counters[field]+=np.bincount(ids,weights=values,minlength=10)
        for i in range(10):
            n=int(counters["n"][i])
            completed=n-int(counters["timeouts"][i])
            require(n>0,"Missing service")
            def per(label):
                return float(counters[label][i]/n)
            fields=("cpu","wireless","access","inter","e2e","penalty")
            parts_by_service.append(dict(arm=name,service=i,arrived=n,completed=completed,
                **{f+"_ms":per(f) for f in fields},
                **{f+"_ms":float(counters[f][i]/completed) if completed else None
                   for f in ("cpu_extra","inter_extra")},
                transitions=int(counters["transitions"][i]),same=int(counters["local"][i]),
                cross=int(counters["cross"][i])))
    # Quantify spillovers on services other than the moved stage's service.
    delay_changes=[]
    def e2e(arm):
        t=np.load(group/(arm+"_terminal.npy"),mmap_mode="r")[:count]
        return np.where(t<0,11500.,1000*(t-batch["t"][:count]))
    base=e2e(k["keep"])
    for arm in ("move","back"):
        diff=e2e(arm)-base
        affected=batch["service"][:count]==k["service"]
        for cohort,mask in (("target",affected),("others",~affected)):
            subset=diff[mask]
            delay_changes.append(dict(arm=arm,scope=cohort,service=k["service"],stage=k["stage"],
                  src=k["src"],dst=k["dst"],n=len(subset),improved=int((subset < -1.e-6).sum()),
                  worsened=int((subset>1.e-6).sum()),delta_ms=float(subset.mean()),
                  contribution_ms=float(subset.sum()/count)))
    # Origin demand is a hypothetical strictly local pressure, not realized utilization.
    work=np.array([sum(hw["work_CU"][j] for j in s) for s in hw["services"]])
    cap=np.array(hw["cpu_CU_s"]).reshape(4,8).sum(axis=1)
    pressure=[]
    for row in records[:-1]:
        b=batch[row["first"]:row["first"]+row["count"]]
        region=b["ap"]//8
        jobs=np.bincount(region,weights=work[b["service"]],minlength=4)
        pressure.append(dict(gs=row["gs"],arrived=len(b),devices=int((b["uid"]<0).sum()),
            global_load=float(jobs.sum()/(cap.sum()*H)),**dict(zip(hw["regions"],jobs/(cap*H)))))
    return parts_by_service,delay_changes,pressure


def explain(src,out):
    src=Path(src)
    spec=read(src/"scenario.json")
    tier=read(src/"selection.json")["replica"]
    outputs={"services":[],"spillover":[],"origin_pressure":[]}
    for day in TEST:
        for key in spec["demand_keys"]:
            folder=src/f"day{day}"/str(key)
            frames=case(folder,spec["hardware"],("whole"+tier,"split"+tier))
            for store,frame in zip(outputs.values(),frames):
                store.extend(dict(day=day,key=key,**r) for r in frame)
    for name,items in outputs.items():
        table(out/(name+".csv"),items)
