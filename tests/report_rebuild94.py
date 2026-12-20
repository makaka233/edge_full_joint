"""Offline checks and finite-set comparisons for REBUILD94. No native calls."""
import itertools
import json
from pathlib import Path
import shutil
import statistics as st
import subprocess

import numpy as np
import report_rebuild90 as src


RAW=Path("runs/results/REBUILD94/r1")
BITS=(1,2,4,8,16)
MASKS=range(1,32)


def name(mask):
    return "".join(c for c,i in zip("ABCDE",BITS) if mask&i)


def stats(xs):
    if not xs:
        return None
    return [min(xs),st.median(xs),st.mean(xs),max(xs)]


def sites(config,cost):
    frame=config["start"]["frame"]
    hosts=config["nodes"]
    assert len(set(hosts))==5 and cost[10].tolist()==[8,264]
    base=np.array(config["base"])
    assert sorted(np.flatnonzero(base[10]))==sorted(hosts[:3])
    assert base[9,hosts[0]] and not base[9,hosts[1:3]].any()
    assert not base[:,hosts[3:]].any()
    assert frame[hosts[1]]>=frame[hosts[2]] and frame[hosts[3]]>=frame[hosts[4]]
    base[10]=0
    info={}
    for i,h in zip(BITS,hosts):
        spare=np.array([frame[32+h],frame[64+h]])-base[:,h]@cost
        left=spare-cost[10]
        assert min(left)>=0
        lost=[j for j in range(22) if j!=10 and not base[j,h] and
              np.all(cost[j]<=spare) and not np.all(cost[j]<=left)]
        info[name(i)]=dict(node=h,cpu=frame[h],free=spare.tolist(),after=left.tolist(),
                           displaced_options=lost)
    return info


def edge(a,b,rows):
    x,y=rows[a],rows[b]
    result=dict(old=name(a),new=name(b),remove=name(a&~b),add=name(b&~a))
    if not (x["live"] and y["live"]):
        return dict(result,status="risk",old_live=x["live"],new_live=y["live"])
    assert x["n"]==y["n"]
    d=y["ms"]-x["ms"]
    def diff(key):
        return (y[key]-x[key])*1000/x["n"]
    u=diff("cpu")
    v=diff("wire")
    e=d-u-v
    s=diff("s4")
    lo=s-1000*x["age"]/x["n"]
    hi=s+1000*y["age"]/x["n"]
    return dict(result,status="paired",delta=d,cpu=u,wire=v,competition=e,
                s4=[lo,hi],others=[d-hi,d-lo])


def summarize(edges):
    valid=[r for r in edges if "delta" in r]
    ds=[r["delta"] for r in valid]
    return dict(total=len(edges),n=len(ds),missing=len(edges)-len(ds),stats=stats(ds),
                absolute=stats(list(map(abs,ds))),worse=sum(x>0 for x in ds),
                better=sum(x<0 for x in ds),tie=sum(x==0 for x in ds),
                worse_1=sum(x>1 for x in ds),better_1=sum(x< -1 for x in ds),
                small_01=sum(abs(x)<=.1 for x in ds),
                improved_despite_service=sum(r["delta"]<0<r["cpu"]+r["wire"] for r in valid),
                worse_despite_service=sum(r["delta"]>0>r["cpu"]+r["wire"] for r in valid))


def analyze_seed(seed,config,cost,sha):
    site=sites(config,cost)
    hosts=config["nodes"]
    f=config["start"]["frame"]
    orig=src.ROOT/"r1"
    refs={i:src.rows(orig/f"{seed}-{arm}.jsonl")[2] for i,arm in [(7,"base"),(15,"plus")]}
    rows={}
    accounting={}
    for a in MASKS:
        r=json.loads((RAW/f"{seed}-{a:02d}.json").read_text())
        assert (r["seed"],r["code"],r["sha"])==(seed,a,sha)
        expected=sorted(h for i,h in zip(BITS,hosts) if a&i)
        assert r["hosts"]==expected
        t=r["end"]
        # The observation digest includes the changed matrix. Compare every other
        # recorded field, not just rounded costs.
        accounting[a]={k:v for k,v in t.items() if k!="observation"}
        u=t["report"]
        audit=t["audit"]
        risk=t["risk"]
        j=risk["area"]
        assert u["time"]==risk["time"]<=7200 and not u["done"]
        assert u["pending"]==u["arrived"]-u["completed"]==risk["pending"]
        assert u["arrived"]==sum(audit["counts"])==audit["marks"]
        src.close(u["delay"]+u["age"],j)
        src.close(sum(t["parts"]),u["delay"])
        src.close(sum(audit["delay"]),u["delay"])
        assert all(0<=s<=b+1e-6<=u["time"]+1e-5 for s,b in zip(t["shared"],t["busy"]))
        if a in refs:
            assert dict(t,map=refs[a]["map"])==refs[a]
        record=dict(call=r["call"],n=u["arrived"],time=u["time"],risk=risk["reason"],
                    live=not risk["reason"],area=j,age=u["age"],pending=u["pending"],
                    peak=t["peak"],cpu=sum(t["busy"][:32]),wire=sum(t["busy"][32:]),
                    s4=audit["delay"][3],host_busy=[t["busy"][h]/u["time"] for h in hosts])
        if record["live"]:
            assert u["time"]==7200 and t["frame"]==refs[7]["frame"]
            if len(expected)==1:
                record["mandatory_ratio"]=audit["counts"][3]*f[122]/(7200*f[expected[0]])
                record["pending_floor"]=max(0,audit["counts"][3]-int(7200*f[expected[0]]/f[122]))
                assert record["pending_floor"]<=record["pending"]
            assert t["arrivals"]==refs[7]["arrivals"]
            assert all(audit[k]==refs[7]["audit"][k] for k in ("counts","marks","fingerprint"))
            src.close(900*sum(t["occupancy"]),j)
            record["ms"]=j*1000/record["n"]
            n=900*np.array(t["arrivals"]).reshape(8,256).sum(1)[::-1]
            area=900*np.array(t["occupancy"]).reshape(8,256).sum(1)[::-1]
            record["quarters"]=(1000*area/n).tolist()
            src.close(float(n.sum()),record["n"])
            # The spare nodes are dedicated to S4, first period from an empty system.
            counts={}
            for bit,h in zip(BITS[3:],hosts[3:]):
                w=t["busy"][h]*f[h]+(t["residual"][h]+t["residual"][h+32])*t["frame"][h]
                jobs=w/f[122]
                assert abs(jobs-round(jobs))<1e-5 and (a&bit or round(jobs)==0)
                counts[name(bit)]=round(jobs)
            assert sum(counts.values())<=audit["counts"][3]
            record["dispatch"]=counts
        rows[a]=record
    levels={}
    for k in range(1,6):
        masks=[i for i in MASKS if i.bit_count()==k]
        live=sorted((i for i in masks if rows[i]["live"]),key=lambda i:rows[i]["ms"])
        levels[k]=dict(n=len(masks),completed_window=len(live),order=list(map(name,live)),
                       stats=stats([rows[i]["ms"] for i in live]))
    swaps=[edge(a,b,rows) for a,b in itertools.combinations(MASKS,2)
           if a.bit_count()==b.bit_count() and (a^b).bit_count()==2]
    adds=[edge(a,a|i,rows) for a in MASKS for i in BITS if not a&i]
    for r in adds+swaps:
        if "delta" in r:
            a,b=(sum(i for i in BITS if name(i) in r[tag]) for tag in ("old","new"))
            r["same_metrics"]=accounting[a]==accounting[b]
            before,after=rows[a]["quarters"],rows[b]["quarters"]
            r["quarter_deltas"]=[y-x for x,y in zip(before,after)]
    assert len(swaps)==80 and len(adds)==75
    comparisons={}
    for k in range(1,5):
        sw=[r for r in swaps if len(r["old"])==k]
        plus=[r for r in adds if len(r["old"])==k]
        s=summarize(plus)
        if s["n"]==s["total"]:
            src.close(s["stats"][2],levels[k+1]["stats"][2]-levels[k]["stats"][2])
        a,b=levels[k],levels[k+1]
        comparisons[k]=dict(swaps=summarize(sw),add=s,
            nested=(set(a["order"][0])<=set(b["order"][0])) if a["order"] and b["order"] else None)
    # Minimum observed cost among exactly k sites and among at most k sites.
    # A lower bound can exclude a stopped set, never turn it into a completed one.
    target=rows[7]["n"]
    live=[i for i in MASKS if rows[i]["live"]]
    for k in range(1,6):
        subset=[i for i in live if i.bit_count()==k]
        if not subset:
            continue
        best=min(rows[i]["ms"] for i in subset)
        levels[k]["minimizers"]=[name(i) for i in subset if rows[i]["ms"]==best]
        levels[k]["unresolved"]=[name(i) for i in MASKS if i.bit_count()==k and not rows[i]["live"]
                                 and rows[i]["area"]*1000/target<=best]
        levels[k]["cap_best"]=min(rows[i]["ms"] for i in live if i.bit_count()<=k)
    baseline=[r for r in swaps if r["old"]=="ABC" and "delta" in r]
    spare=[r for r in adds if r["old"]=="ABC" and "delta" in r]
    assert len(baseline)<=6 and len(spare)<=2
    def best_move(cases):
        return min(cases,key=lambda x:x["delta"]) if cases else None
    # Marginal sign changes and one-step tests of diminishing returns.
    effects={(r["old"],r["add"]):r["delta"] for r in adds if "delta" in r}
    increments=[]
    for (a,j),v in effects.items():
        for (b,k),y in effects.items():
            if k==j and len(b)==len(a)+1 and set(a)<set(b):
                increments.append(dict(small=a,large=b,add=j,delta_small=v,delta_large=y,
                                       extra_improvement=v-y))
    triangles=[]
    for bit in (8,16):
        inserted=7|bit
        for i in (1,2,4):
            swapped=inserted^i
            if not (rows[inserted]["live"] and rows[swapped]["live"]):
                continue
            extra=rows[inserted]["ms"]-rows[7]["ms"]
            move=rows[swapped]["ms"]-rows[7]["ms"]
            keep=rows[inserted]["ms"]-rows[swapped]["ms"]
            src.close(extra,move+keep)
            triangles.append(dict(put=name(bit),release=name(i),insert_delta=extra,
                                  move_delta=move,retain_delta=keep))
    return dict(sites=site,levels=levels,baseline=dict(swap=best_move(baseline),add=best_move(spare)),
                triangles=triangles,
                increments=increments,rows={name(i):r for i,r in rows.items()},swaps=swaps,
                adds=adds,comparisons=comparisons)


def report():
    meta=json.loads((RAW/"manifest.json").read_text())
    end=json.loads((RAW/"end.json").read_text())
    assert meta["sha"]==end["sha"]=="ece12f93d1eb752cad2f552c69ced4a13d0119ae"
    assert end["calls"]==124 and len(end["files"])==125
    assert src.sha(RAW/"end.json")=="a013fef12574d940941c1995d4b329a0481a1431ee845acf579eef3abe967c19"
    assert all(src.sha(RAW/k)==v for k,v in end["files"].items())
    assert meta["engine"]==src.ENGINE and meta["horizon"]==168
    assert meta["reference"]==src.sha(src.ROOT/"r1"/"end.json")
    assert meta["seeds"]==list(range(90000001,90000005))
    seeds={s:analyze_seed(int(s),x,np.array(meta["quota_cost"]),meta["sha"]) for s,x in meta["design"].items()}
    assert sorted(r["call"] for x in seeds.values() for r in x["rows"].values())==list(range(1,125))
    adds=[v for x in seeds.values() for v in x["adds"]]
    swaps=[v for x in seeds.values() for v in x["swaps"]]
    inc=[v["extra_improvement"] for x in seeds.values() for v in x["increments"]]
    test=dict(n=len(inc),increasing=sum(v>0 for v in inc),over01=sum(v>.1 for v in inc),
              over1=sum(v>1 for v in inc),largest=max(inc))
    details=dict(unchanged=sum(r.get("same_metrics",False) for r in adds),
                 consistently_better=sum(max(r["quarter_deltas"])<0 for r in adds if "delta" in r),
                 consistently_worse=sum(min(r["quarter_deltas"])>0 for r in adds if "delta" in r))
    git=shutil.which("git") or r"C:\tool\Git\Git\cmd\git.exe"
    return dict(diminishing_returns_test=test,details=details,sha=meta["sha"],seconds=end["seconds"],input_sha256=src.sha(RAW/"end.json"),
                analysis_sha=subprocess.check_output([git,"rev-parse","HEAD"],text=True).strip(),
                seeds=seeds,swaps=summarize(swaps),adds=summarize(adds),
                add_by_level={k:summarize([r for r in adds if len(r["old"])==k]) for k in range(1,5)},
                swap_by_level={k:summarize([r for r in swaps if len(r["old"])==k]) for k in range(1,5)})


if __name__=="__main__":
    if not __debug__:
        raise ValueError("Enable assertions")
    print(json.dumps(report(),indent=2,sort_keys=True,allow_nan=False))
