"""REBUILD92. Offline arithmetic only. No environment, optimizer or policy."""
import json
from pathlib import Path
import shutil
import subprocess

import report_rebuild90 as original
import report_rebuild91 as concurrent

DT = 7200
# From INPUT[START[k]] in simulation/native/scenario.hpp, in Mbit.
INITIAL = (12.288, 14.7456, 9.216, 11.52, 8.84736, 9.216, 16.2816, 12.288)


def ps(load):
    if not 0 <= load < 1:
        raise ValueError(f"steady-state expression outside domain: {load}")
    return load/(1-load)


def wireless(rates, counts):
    assert len(rates) == 8*32*8
    loads = []
    for k in range(8):
        original.close(900*sum(rates[k::8]), counts[k])
    for offset in range(0, len(rates), 256):
        loads.append([sum(rates[offset+8*a+k]*size/300 for k,size in enumerate(INITIAL))
                      for a in range(32)])
    mean = [sum(column)/8 for column in zip(*loads)]
    fine = 900*sum(ps(x) for row in loads for x in row)
    coarse = DT*sum(map(ps, mean))
    solo = DT*sum(mean)
    assert fine+1e-7 >= coarse >= solo
    original.close(solo, sum(x*y/300 for x,y in zip(counts,INITIAL)))
    return dict(fine=fine, coarse=coarse, solo=solo, peak=max(map(max,loads)))


def block(rows, subset):
    lo, hi, parts = {"cpu":(0,32,[3]), "link":(32,136,[1,2]), "both":(0,136,[1,2,3])}[subset]
    first,last = rows[0],rows[-1]
    duration = last["report"]["time"]-first["report"]["time"]
    u = [last["busy"][j]-first["busy"][j] for j in range(lo,hi)]
    h = [last["shared"][j]-first["shared"][j] for j in range(lo,hi)]
    assert all(-1e-7<=y<=x+1e-7<=duration+2e-7 for x,y in zip(u,h))
    loads = [x/duration for x in u]
    estimate = duration*sum(map(ps,loads))
    d = sum(last["parts"][k]-first["parts"][k] for k in parts)
    # Left-edge unfinished customers may later appear in completed totals.
    lower = max(sum(u)+sum(h),d-first["report"]["age"])
    upper = d+last["report"]["age"]
    assert lower<=upper+1e-5
    return dict(U=sum(u), H=sum(h), H_ps=duration*sum(x*x for x in loads),
                H_abs= sum(abs(y-duration*x*x) for x,y in zip(loads,h)),
                estimate=estimate, area_bounds=[lower,upper], max_busy=max(loads))


def period(rows):
    a,b=rows[0],rows[-1]
    counts = [v-u for u,v in zip(a["audit"]["counts"],b["audit"]["counts"])]
    n = sum(counts)
    j = b["risk"]["area"]-a["risk"]["area"]
    w = b["parts"][0]-a["parts"][0]
    bounds = [w-a["report"]["age"], w+b["report"]["age"]]
    res = {k:block(rows,k) for k in ("cpu","link","both")}
    if len(rows)==2:
        res["wireless"] = dict(wireless(b["arrivals"],counts),bounds=bounds)
    else:
        slots=[period(rows[i:i+2]) for i in range(len(rows)-1)]
        res["wireless"] = {k:sum(s["wireless"][k] for s in slots) for k in ("fine","coarse","solo")}
        res["wireless"]["bounds"]=bounds
    z=res["both"]
    original.close(z["estimate"],res["cpu"]["estimate"]+res["link"]["estimate"])
    assert z["area_bounds"][0]+bounds[0]<=j+1e-4 and j<=z["area_bounds"][1]+bounds[1]+1e-4
    return dict(res,n=n,J=j,ms=1000*j/n,
                fitted_ms=1000*(z["estimate"]+res["wireless"]["fine"])/n)


def pair(a,b):
    assert a["n"]==b["n"]
    for k in ("fine","coarse","solo"):
        original.close(a["wireless"][k],b["wireless"][k])
    scale=1000/a["n"]
    def diff(metric):
        return scale*(b["both"][metric]-a["both"][metric])
    x=dict(actual=b["ms"]-a["ms"], ps=diff("estimate"), service=diff("U"),
           H=diff("H"), H_ps=diff("H_ps"), n=a["n"])
    original.close(x["ps"],b["fitted_ms"]-a["fitted_ms"])
    return x


def compare(pairs, key, scores=None):
    if scores is None:
        scores=[p[key] for p in pairs]
    assert len(scores)==len(pairs)
    observed=[p["actual"] for p in pairs]
    return dict(n=len(pairs), direction=sum(x*y>0 for x,y in zip(observed,scores)),
                mae=sum(abs(x-y) for x,y in zip(observed,scores))/len(pairs),
                bias=sum(y-x for x,y in zip(observed,scores))/len(pairs),
                predicted=scores,actual=observed)


def summary(rows):
    result={}
    for k in ("cpu","link","both"):
        values=[r[k] for r in rows]
        entry={q:sum(row[q] for row in values) for q in ("U","H","H_ps","H_abs","estimate")}
        entry["bounds"]=[sum(r["area_bounds"][i] for r in values) for i in (0,1)]
        entry["max_busy"]=max(z["max_busy"] for z in values)
        errors=[]
        for r, item in zip(rows,values):
            lo,hi=[1000*(item["estimate"]-v)/r["n"] for v in item["area_bounds"][::-1]]
            errors.append((lo,hi))
        entry["too_high"]=sum(x>0 for x,y in errors)
        entry["too_low"]=sum(y<0 for x,y in errors)
        entry["mae_ms"]=[sum(max(0,x,-y) for x,y in errors)/len(errors),
                         sum(max(-x,y) for x,y in errors)/len(errors)]
        result[k]=entry
    result["mae_ms"]=sum(abs(r["fitted_ms"]-r["ms"]) for r in rows)/len(rows)
    return result


def aircheck(records):
    result={}
    for k in ("solo","coarse","fine"):
        errors=[]
        for x in records:
            s=x["wireless"]
            low,high=[1000*(s[k]-q)/x["n"] for q in s["bounds"][::-1]]
            errors.append([max(low,-high,0),max(abs(low),abs(high))])
        result[k]=[sum(col)/len(records) for col in zip(*errors)]
    return result


def wireless_lag(traces):
    # Two one-window extrapolations per seed. Inputs stop at the prior boundary.
    out=[]
    for trace in traces:
        for past,current in zip(trace,trace[1:]):
            prev=past["wireless"]
            limits=[v*1000/current["n"] for v in current["wireless"]["bounds"]]
            pred={k:prev[k]*1000/past["n"] for k in ("solo","fine","coarse")}
            out.append(dict(prior=pred,actual=limits))
    result={}
    for k in ("solo","fine","coarse"):
        bounds=[]
        for r in out:
            low,high=r["actual"]
            v=r["prior"][k]
            bounds.append([max(0.,low-v,v-high),max(high-v,v-low)])
        result[k]=[sum(t)/len(t) for t in zip(*bounds)]
    return dict(pairs=out,mae_bounds_ms=result)


def tagged():
    # Times are in ms. S2 normalization and S4 verification at 27 Gcycles/s.
    x,y=.2654208/.027,1.224/.027
    gx,gy=.5,.2654208/(.2654208+1.224)
    def extra(d):
        # Large task arrives first. d is its remaining solo time when small arrives.
        return dict(remaining=d,equal=2*min(d,x),weighted=(gx+gy)*min(d/gy,x/gx))
    return dict(x=x,y=y,gx=gx,gy=gy,cases=[extra(y),extra(1.)])


def laws():
    # Finite distributions over offsets, evaluated algebraically without sampling.
    w,i,l,v,f=concurrent.case()["solo"]
    def delta(d):
        assert 0<=d<=45 and 45+2*(w+i+l+f)<300
        return (f-v)/2-max(0,l-d)-max(0,v-d)
    def moments(points):
        assert abs(sum(p for d,p in points)-1)<1e-12
        mean=sum(d*p for d,p in points)
        return dict(mean=mean, variance=sum((d-mean)**2*p for d,p in points),
                    effect=sum(delta(d)*p for d,p in points))
    a,b=moments([(28,13/17),(45,4/17)]),moments([(19,4/17),(36,13/17)])
    original.close(a["mean"],b["mean"])
    original.close(a["variance"],b["variance"])
    assert a["effect"]>0>b["effect"]
    near,far=delta(5),(delta(35)+delta(45))/2
    assert near<0<far
    return dict(matched_moments=[a,b],near=near,far=far,tie=far/(far-near))


def audit():
    verified=concurrent.report()
    first, all_pairs, six, arms, aggregate, lag, stress = [], [], [], [], [], [], {}
    for seed in sorted(verified["seeds"]):
        byarm={}
        for name in ("base","plus"):
            _, *rows=original.rows(concurrent.DATA/f"{seed}-{name}.jsonl")
            assert len(rows)==4 and not any(r["risk"]["reason"] for r in rows)
            times=[period(rows[i:i+2]) for i in range(3)]
            pooled=period(rows)
            original.close(sum(t["J"] for t in times),pooled["J"])
            assert sum(t["both"]["estimate"] for t in times)+1e-5>=pooled["both"]["estimate"]
            byarm[name]=dict(steps=times,pooled=pooled)
            arms.extend(times)
            aggregate.append(pooled)
        a,b=byarm["base"],byarm["plus"]
        first.append(a["steps"])
        pairs=[pair(x,y) for x,y in zip(a["steps"],b["steps"])]
        all_pairs.extend(pairs)
        net=pair(a["pooled"],b["pooled"])
        for key in ("actual","ps","service","H","H_ps"):
            net[key+"_piecewise"]=sum(x[key]*x["n"] for x in pairs)/net["n"]
        original.close(net["actual_piecewise"],net["actual"])
        six.append(net)
        for i in range(1,3):
            lag.append((pairs[i],pairs[i-1]))
        head, start, t, *_ = original.rows(concurrent.DATA/f"{seed}-stress.jsonl")
        h=head["forced"]
        demand=sum(t["audit"]["counts"][k]*start["frame"][j] for k,j in ((3,122),(6,131)))
        dt=t["report"]["time"]
        stress[seed]=dict(t=dt,forced=h,needed=demand/(dt*start["frame"][h]),
                          busy=t["busy"][h]/dt,unfinished=t["report"]["pending"])
        assert stress[seed]["needed"]>1
        yield str(seed), dict(byarm,pairs=pairs,net=net)
    yield "summary", dict(periods=summary(arms),six_hours=summary(aggregate),laws=laws(),
              wireless_mae_bounds_ms=aircheck([r for trace in first for r in trace]),
              wireless_lag=wireless_lag(first),stress=stress,tagged=tagged(),
              per_period={k:compare(all_pairs,k) for k in ("service","ps")},
              per_seed={k:compare(six,k) for k in ("service","ps","ps_piecewise")},
              previous_window={k:compare([a for a,b in lag],k,[b[k] for a,b in lag])
                               for k in ("service","ps","actual")})


if __name__=="__main__":
    if not __debug__:
        raise ValueError("Enable assertions")
    git=shutil.which("git") or r"C:\tool\Git\Git\cmd\git.exe"
    report=dict(audit())
    report["version"]=dict(commit=subprocess.check_output([git,"rev-parse","HEAD"],text=True).strip(),
                           source_sha256=original.sha(Path(__file__)),input=concurrent.DIGEST)
    print(json.dumps(report,sort_keys=True,indent=2,allow_nan=False))
