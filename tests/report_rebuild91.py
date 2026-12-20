"""REBUILD91: arithmetic on the frozen REBUILD90 audit, with no environment imports."""
import json
import shutil
import subprocess
from pathlib import Path

import report_rebuild90 as source


DATA = Path("runs/results/REBUILD90/r1")
DIGEST = "a45042c3f2a70409070d54f6ce19cb44c7a18cabbb3eac4c8ccd85d62ad1c81e"


def totals(row, kind):
    sl, parts = {"cpu": (slice(32), (3,)), "link": (slice(32, 136), (1, 2)),
                 "both": (slice(136), (1, 2, 3))}[kind]
    return (sum(row["busy"][sl]), sum(row["shared"][sl]),
            sum(row["parts"][k] for k in parts), row["report"]["age"])


def levels(records, kind):
    # Aggregate at most one endpoint per independent seed.
    u, h, d, age = map(sum, zip(*(totals(r, kind) for r in records)))
    lo, hi = max(0, d-u-h), d+age-u-h
    assert hi+1e-5 >= lo and h > 0
    return dict(U=u, H=h, E=[h+lo, h+hi], R=[lo, hi], mean_shared=[2+lo/h, 2+hi/h],
                residence_over_service=[1+(h+lo)/u, 1+(h+hi)/u])


def split(h0, h1, e0, de):
    # E = H * (m-1). Average both orders of changing H and m.
    assert h1>0 and h0>0
    terms=[]
    for e in e0:
        m0, m1 = 1+e/h0, 1+(e+de)/h1
        assert min(m0,m1)>=2
        duration = (h1-h0)*((m0+m1)/2-1)
        density = (h0+h1)/2*(m1-m0)
        source.close(duration+density, de)
        terms.append((m0,m1,duration,density))
    return {k:[min(t),max(t)] for k,t in zip(("m0","m1","duration","intensity"),zip(*terms))}


def contrast(a, b):
    assert len(a)==len(b)
    j, n = 0., 0
    for x,y in zip(a,b):
        assert x["audit"]["fingerprint"] == y["audit"]["fingerprint"]
        assert x["report"]["time"] == y["report"]["time"] <= 21600
        j += y["risk"]["area"]-x["risk"]["area"]
        n += x["report"]["arrived"]
    out = dict(J=j, arrivals=n)
    for k in ("cpu", "link", "both"):
        left, right = levels(a,k), levels(b,k)
        u, h = (right[t]-left[t] for t in ("U", "H"))
        bounds = {t: [right[t][i]-left[t][1-i] for i in range(2)]
                  for t in ("E", "R", "mean_shared")}
        out[k] = dict(before=left, after=right, dU=u, dH=h, bounds=bounds)
    z = out["both"]
    e = j-z["dU"]
    r = e-z["dH"]
    for key,v in [("E",e), ("R",r)]:
        lo,hi = z["bounds"][key]
        assert lo-1e-4 <= v <= hi+1e-4
        other = sum(out[k]["bounds"][key][0] for k in ("cpu","link"))
        assert other-1e-4 <= v <= sum(out[k]["bounds"][key][1] for k in ("cpu","link"))+1e-4
    pre, post = z["before"], z["after"]
    limits = [max(pre["E"][0], post["E"][0]-e), min(pre["E"][1], post["E"][1]-e)]
    assert limits[0] <= limits[1]+1e-5
    out.update(dE=e, dR=r, ms_per_arrival=[v*1000/n for v in (z["dU"],z["dH"],r,j)],
               decomposition=split(pre["H"],post["H"],limits,e))
    return out


def case():
    # S1 and S8 with identical service requirements. Milliseconds throughout.
    w,i,l,v,f = 12.288/.3, .897024/.027, 78.643712/8, .78336/.027, .78336/.024
    def delay(s, gap):
        return s+max(0., s-gap)
    threshold = v-(f-v)/2
    assert l<threshold<v
    pairs=[]
    for gap in (5,15,threshold,28,45):
        pre = delay(w,gap)+delay(i,gap)
        same = pre+delay(l,gap)+delay(v,gap)
        split = pre+l+(v+f)/2
        assert max(same,pre+l+f)+gap < 300
        pairs.append(dict(gap=gap, same=same, split=split, split_minus_same=split-same))
    a,b = 14.7456/.3,8.84736/.3
    spacing = a-b
    assert abs(spacing+2*b-a-b)<1e-9
    return dict(solo=[w,i,l,v,f], threshold=threshold, pairs=pairs,
                synchronization=dict(input_gap=spacing, wireless_finish=spacing+2*b,
                                     first_cpu_finish=spacing+2*b+2*.2654208/.027))


def report():
    assert source.sha(DATA/"end.json")==DIGEST
    origin = source.current(DATA)
    assert origin["manifest"]["sha"]=="49b6bcf103c60e73c2db27891a8dd1585fd1a052"
    seeds, left, right = {}, [], []
    for seed in origin["manifest"]["seeds"]:
        arms={}
        for key in ("base","plus","stress","return"):
            _, start, *ticks = source.rows(DATA/f"{seed}-{key}.jsonl")
            prev=start
            for t in ticks:
                dt=t["report"]["time"]-prev["report"]["time"]
                assert len(t["busy"])==len(t["shared"])==136 and dt>0
                for u,h,x,y in zip(t["busy"],t["shared"],prev["busy"],prev["shared"]):
                    assert -1e-6 <= h-y <= u-x+1e-6 <= dt+2e-6
                prev=t
            arms[key]=ticks
        a,b=arms["base"],arms["plus"]
        left.append(a[-1])
        right.append(b[-1])
        c=contrast(a[-1:],b[-1:])
        for t in ("cpu","link","both"):
            assert c[t]["before"]["R"][0]>0 and c[t]["after"]["R"][0]>0
        x=arms["stress"][0]
        # Unfinished age cannot lower the completed jobs' contribution.
        c["stress_first"]=dict(time=x["report"]["time"], area=x["risk"]["area"],
                               cpu=levels([x],"cpu"), link=levels([x],"link"))
        if len(arms["stress"])>1:
            assert arms["stress"][0]==arms["return"][0]
            same,back=arms["stress"][-1],arms["return"][-1]
            assert same["risk"]["reason"]==back["risk"]["reason"]==2
            # Only compare time increments after the common decision boundary.
            assert same["report"]["time"]==back["report"]["time"]<a[1]["report"]["time"]
            assert same["audit"]["fingerprint"]==back["audit"]["fingerprint"]
            h0=sum(x["shared"])
            h=[sum(t["shared"])-h0 for t in (same,back)]
            u=[sum(t["busy"])-sum(x["busy"]) for t in (same,back)]
            j=[t["risk"]["area"]-x["risk"]["area"] for t in (same,back)]
            # Wireless is the same across arms. Use the longer base window as an upper bound.
            wmax=a[1]["parts"][0]+a[1]["report"]["age"]-a[0]["parts"][0]
            de=(j[1]-j[0])-(u[1]-u[0])
            c["recovery"]=dict(H=h,U=u,J=j,dE=de,wireless_max=wmax,
                               decomposition=split(*h,[j[0]-u[0]-wmax,j[0]-u[0]],de))
        seeds[seed]=c
    pooled=contrast(left,right)
    source.close(pooled["dE"],origin["totals"][-1])
    return dict(seeds=seeds, pooled=pooled, case=case(), source_sha=origin["manifest"]["sha"],
                input_digest=DIGEST)


if __name__ == "__main__":
    if not __debug__:
        raise ValueError("Run with assertions enabled")
    git = shutil.which("git") or r"C:\tool\Git\Git\cmd\git.exe"
    result=report()
    result["analysis_sha"]=subprocess.check_output([git,"rev-parse","HEAD"],text=True).strip()
    result["analysis_file_sha256"]=source.sha(Path(__file__))
    print(json.dumps(result,indent=2,sort_keys=True,allow_nan=False))
