"""Published-ledger replay and optional local per-dispatch audit for City E."""
from concurrent.futures import ThreadPoolExecutor
import csv
from math import isclose
from pathlib import Path

import numpy as np

from ..configuration import digest
from .city_e import ARMS, CASES, HARDWARE, REFERENCE, checked, read, reference
from .city_e_figures import plot
from .city_e_metrics import measure
from .environment_b import dump, table
from .environment_b_pair import require
from .prototype_report import difference, check_files


def per_arm(group, totals, records):
    """Use per-period arrival weights, never average request fractions or GS shares."""
    parts = totals["per_period_ms"]
    require(len(records)==len(parts)==12 and totals["gs"]==12 and totals["pending_target"]==0,
            "Incomplete day")
    rows=[]
    for i,(raw,m) in enumerate(zip(records,parts),1):
        n=int(raw["arrived"])
        ms=float(raw["penalized_ms"])
        require(i==int(raw["gs"])==m["gs"] and n==int(raw["completed"])+int(raw["timeouts"])
                and isclose(ms,sum(m[f] for f in ("cpu","access","wireless","inter","penalty")),
                            rel_tol=0,abs_tol=1e-7)
                and isclose(float(raw["reward_raw"]),-.01*ms-float(raw["holding"])-float(raw["switch"]),
                            rel_tol=0,abs_tol=1e-9), "GS count, latency or charges")
        rows.append(dict(**group,gs=i,arrived=n,timeouts=int(raw["timeouts"]),penalized_ms=ms,
                         inter_ms=m["inter"],share_pct=100*m["inter"]/ms,reward=float(raw["reward_raw"]),
                         cpu_ms=m["cpu"],access_ms=m["access"],wireless_ms=m["wireless"],
                         penalty_ms=m["penalty"]))
    n=sum(r["arrived"] for r in rows)
    avg={f:sum(r[f]*r["arrived"] for r in rows)/n
         for f in ("cpu_ms","wireless_ms","access_ms","inter_ms","penalty_ms","penalized_ms")}
    require(n==totals["arrived"] and sum(r["timeouts"] for r in rows)==totals["timeouts"] and
            isclose(avg["penalized_ms"],totals["penalized_ms"],rel_tol=0,abs_tol=1.e-7) and
            isclose(sum(r["reward"] for r in rows),totals["reward"],rel_tol=0,abs_tol=1.e-8),
            "Invalid aggregate")
    day=dict(**group,gs=0,**avg,share_pct=100*avg["inter_ms"]/avg["penalized_ms"],
             **{k:totals[k] for k in ("arrived","timeouts","completed_ms","p99_completed_ms","reward",
                 "holding","switch","total_cost","changes","end_active","tail_active","layout_sha256")},
             peak_cpu=max(float(r["cpu_peak_util"]) for r in records),
             peak_wired=max(float(r["wired_peak_util"]) for r in records))
    day["in_range"]=10<=day["share_pct"]<=30
    day["windows_in_range"]=sum(10<=r["share_pct"]<=30 for r in rows)
    return day,rows


def load(src, refs, env, h, day, key, out):
    root=src/str(h)
    folder=root/str(key)
    hw=checked(root/"scenario.json",refs[f"{h}/scenario.json"])["hardware"]
    seals=checked(folder/"hashes.json",refs[f"{h}/{key}/hashes.json"])
    missing=check_files(folder,seals,{"execution.json","verified.json","input.json","plans.json",
                                      "sources.csv","periods.csv"})
    info=read(folder/"input.json")
    verified=read(folder/"verified.json")
    counts=read(folder/"execution.json")
    require(verified["status"]=="PASS" and verified["request_sha256"]==info["abi_sha256"]
            ==counts["fingerprint"] and info["key"]==key and info["day_offset"]==day,
            "Group identity")
    if env=="E":
        require(counts["gs"]==72 and set(counts["arms"])==set(ARMS)
                and counts["requests"]==6*verified["target_requests"],
                "Wrong independent-day accounting")
    with (folder/"periods.csv").open(encoding="utf8",newline="") as f:
        records=list(csv.DictReader(f))
    daily,periods={},[]
    label=dict(env=env,hardware=h,day=day,key=key)
    for arm in ARMS:
        match=[r for r in records if r["arm"]==arm]
        daily[arm],rows=per_arm(dict(**label,arm=arm),verified["arms"][arm],match)
        periods.extend(rows)
    detail=[]
    if not missing:
        inter,_=measure(folder,hw,output=out/"traces"/env/str(h)/str(key))
        for row in inter:
            arm=row["arm"]
            if row["gs"]==0 and arm in daily:
                require(abs(daily[arm]["share_pct"]-row["share_pct"])<1.e-7,"Trace vs ledger")
                detail.append(dict(**label,**row))
    print("REVIEWED",env,h,key,"omitted files",missing,flush=True)
    return daily,periods,detail,counts,info,read(folder/"plans.json")


def overlap(hw, plans, h, day, key):
    """Layout opportunity only. These counts do not assert that S co-locates."""
    for arm in ARMS:
        for code in dict.fromkeys(plans[arm]):
            x=np.unpackbits(np.frombuffer(bytes.fromhex(code), dtype="u1")).reshape(28,32)
            for sid,chain in enumerate(hw["services"]):
                for j,(u,v) in enumerate(zip(chain,chain[1:]),1):
                    yield dict(day=day,key=key,hardware=h,arm=arm,first_gs=plans[arm].index(code)+1,
                               service=sid,boundary=j,chain_common=int(x[chain].all(0).sum()),
                               pair_common=int((x[u]&x[v]).sum()),payload_Mbit=hw["input_Mbit"][v])


def idle_routes(out):
    """Linear idle-wire diagnostic on historical routes. No scheduler or queue replay."""
    rows=[]
    for h in HARDWARE:
        for day,k in CASES:
            pair=[]
            for env in ("D","E"):
                path=out/"traces"/env/str(h)/str(k)/"boundaries_inter.csv"
                with path.open(encoding="utf8",newline="") as f:
                    pair.append({(r["arm"],r["service"],r["boundary"]):r for r in csv.DictReader(f)})
            old,new=pair
            for arm in ARMS:
                keys=[j for j in old if j[0]==arm]
                require(len(keys)==18 and all(int(old[j]["timeouts"])==0 and
                        old[j]["arrived"]==new[j]["arrived"] for j in keys),"Unpaired interfaces")
                n=sum(int(old[j]["arrived"]) for j in keys if j[2]=="1")
                def idle(paths,sizes):
                    return sum(float(paths[j]["idle_full_ms"])*int(paths[j]["arrived"])*
                               float(sizes[j]["payload_Mbit"])/float(paths[j]["payload_Mbit"])
                               for j in keys)/n
                rows.append(dict(day=day,key=k,hardware=h,arm=arm,d_routes_d_ms=idle(old,old),
                                 d_routes_e_ms=idle(old,new),e_routes_e_ms=idle(new,new)))
    table(out/"idle_routes.csv",rows)


def review(src,out):
    receipt=read(src/"receipt.json")
    refs=receipt["hashes"]
    require(receipt["physical_gs"]==288 and receipt["updates"]==0,"E receipt required")
    check_files(src,refs,{"identity.json","scheduler.json",*(f"{h}/build/inter_probe.csv" for h in HARDWARE)})
    spec,old=reference()
    require(read(src/"identity.json")["commit"]==receipt["commit"] and
            read(src/"scheduler.json")==checked(REFERENCE/"scheduler.json",old["scheduler.json"]),
            "Model or source identity")
    daily,windows,detail,pairs,layouts=[],[],[],[],[]
    total=0
    ids={}
    with ThreadPoolExecutor(max_workers=2) as pool:
        for h in HARDWARE:
            for day,k in CASES:
                jobs=[pool.submit(load,root,hashes,env,h,day,k,out)
                      for env,root,hashes in (("D",REFERENCE,old),("E",src,refs))]
                ds,es=[j.result() for j in jobs]
                require(ds[4]==es[4] and all(ds[5][a]==es[5][a] for a in ARMS),
                        "Different external demand or layout")
                layouts.extend(overlap(read(src/str(h)/"scenario.json")["hardware"],es[5],h,day,k))
                total+=es[3]["requests"]
                identity=(es[3]["unique"],es[3]["fingerprint"])
                require(ids.setdefault(k,identity)==identity,"Different exogenous inputs")
                for x in (ds,es):
                    daily.extend(x[0].values())
                    windows.extend(x[1])
                    detail.extend(x[2])
                for a in ARMS:
                    before,after=ds[0][a],es[0][a]
                    require(all(before[f]==after[f] for f in ("layout_sha256","holding","switch","arrived")),
                            "Cost or placement changed")
                    for control in [before]+([es[0]["keep"]] if a!="keep" else [])+(
                            [es[0]["early"]] if a in ("exchange","back") else []):
                        pairs.append(dict(day=day,key=k,hardware=h,arm=a,reference=control["env"]+"_"+control["arm"],
                             delta_inter_ms=after["inter_ms"]-control["inter_ms"],
                             delta_share_pp=after["share_pct"]-control["share_pct"],
                             **difference(after,control)))
    require(total==receipt["physical_requests"] and sum(t[0] for t in ids.values())
            ==receipt["distinct_target_requests"],"Mismatched budget")
    table(out/"daily.csv",daily)
    table(out/"periods.csv",windows)
    table(out/"contrasts.csv",pairs)
    table(out/"layout_overlap.csv",layouts)
    if detail:
        table(out/"transport.csv",detail)
    if len(detail)==len(daily):
        idle_routes(out)
    plot(out,[r for r in daily+windows if r["arm"] in ("keep","split5","uneven","exchange")])
    primary=[r for r in daily if r["arm"]=="keep" and r["env"]=="E"]
    passed=sum(r["in_range"] for r in primary)
    dump(out/"review.json",dict(commit=receipt["commit"],receipt_sha256=digest(src/"receipt.json"),
         diagnostic_pct=spec["share_pct"],keep_groups_in_range=passed,keep_total=len(primary),
         keep_periods_in_range=sum(r["windows_in_range"] for r in primary),
         trace_arm_days=len(detail),all_trace_arm_days=len(daily),
         code={f.name:digest(f) for f in sorted(Path(__file__).parent.glob("city_e*.py"))},
         hashes={f.relative_to(out).as_posix():digest(f) for f in sorted(out.rglob("*")) if f.is_file()}))
    print("KEEP in range",passed,len(primary))
