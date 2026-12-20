"""Offline analysis of the bounded REBUILD93 conditional permutation study."""
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np
import report_rebuild90 as source

ROOT=Path("runs/results/REBUILD93")
RAW=ROOT/"r1"
LENGTHS=(1,5,15,30,60,120)


def desc(x):
    a=np.asarray(x)
    return dict(low=float(a.min()),median=float(np.median(a)),high=float(a.max()),
                mean=float(a.mean()),sd=float(a.std(ddof=1)))


def blocks(cum,length):
    end=cum[:,length-1::length,:2]
    changes=np.diff(end,axis=1,prepend=np.zeros((len(end),1,2)))
    assert np.all(changes>0)
    return 1000*changes[:,:,1]/changes[:,:,0]


def summarize(b,p):
    # Row 0 is the original, excluded from permutation dispersion.
    d=p-b
    b,p,d=b[1:],p[1:],d[1:]
    num=d.shape[1]
    result={}
    for name,z in (("base",b),("plus",p),("delta",d)):
        v=z.var(axis=0,ddof=1)
        out=dict(sd_rms=float(np.sqrt(v.mean())),first=desc(z[:,0]),
                 mean_by_block=z.mean(axis=0).tolist(),sd_by_block=np.sqrt(v).tolist())
        if num>1:
            # Var across block means corrected for finite, possibly correlated, replay errors.
            residual=z-z.mean(axis=0,keepdims=True)
            correction=residual.var(axis=1,ddof=1).sum()/(len(z)*(len(z)-1))
            out.update(time_variance=float(z.mean(axis=0).var(ddof=1)-correction),
                       last_minus_first=desc(z[:,-1]-z[:,0]))
        result[name]=out
    # Independent resampling from two marginal laws: estimated SD, and observed
    # mismatch rate using distinct permutation keys (not independent trials).
    independent=p[:,None,:]-b[None,:,:]
    off=independent[~np.eye(len(d),dtype=bool)]
    result.update(paired_positive=int((d>0).sum()),paired_zero=int((d==0).sum()),trials=d.size,
                  separate_positive=int((off>0).sum()),comparisons=off.size,
                  independent_sd_rms=float(np.sqrt((p.var(0,ddof=1)+b.var(0,ddof=1)).mean())),
                  paired_correlation=float(np.corrcoef(p[:,0],b[:,0])[0,1]))
    return result


def one_seed(seed,sha):
    arms={}
    for arm in ("base","plus"):
        records=[]
        old=source.rows(source.ROOT/"r1"/f"{seed}-{arm}.jsonl")[2]
        for j in range(17):
            r=json.loads((RAW/f"{seed}-{j:02d}-{arm}.json").read_text())
            assert (r["sha"],r["arm"],r["seed"],r["repeat"])==(sha,arm,seed,j)
            assert r["key"]==(0 if j==0 else seed*1000+j)
            t=r["end"]
            assert t["report"]["time"]==7200 and not t["risk"]["reason"]
            assert t["arrivals"]==old["arrivals"] and t["frame"]==old["frame"]
            if j==0:
                assert t==old
            a=np.array(r["minutes"])
            assert a.shape==(120,4)
            assert np.all(a[:,2:]>=0)
            source.close(a[-1,1],t["report"]["delay"]+t["report"]["age"])
            assert a[-1,0]==t["report"]["arrived"]
            for k,field in enumerate(("arrivals","occupancy")):
                totals=900*np.array(t[field]).reshape(8,256).sum(1)[::-1]
                np.testing.assert_allclose(np.diff(a[14::15,k],prepend=0),totals,rtol=1e-7,atol=1e-5)
            records.append((a,t["audit"]["fingerprint"]))
        A=np.stack([rec[0] for rec in records])
        assert (A[:,:,0]==A[0,:,0]).all()
        arms[arm]=(A,[rec[1] for rec in records])
    b,fb=arms["base"]
    p,fp=arms["plus"]
    assert fb==fp and len(set(fb))==17 and np.array_equal(b[:,:,0],p[:,:,0])
    scales={}
    for length in LENGTHS:
        x,y=blocks(b,length),blocks(p,length)
        scales[str(length)]=summarize(x,y)
        scales[str(length)]["original_delta"]=(y[0]-x[0]).tolist()
    pairs=blocks(p,120)-blocks(b,120)
    counts=np.diff(b[0,:,0],prepend=0)
    weights=counts/counts.sum()
    minute=(blocks(p,1)-blocks(b,1))[1:]
    np.testing.assert_allclose(minute@weights,pairs[1:,0],rtol=1e-8,atol=1e-7)
    diagonal=float(np.sum(weights**2*minute.var(0,ddof=1)))
    total=float(pairs[1:,0].var(ddof=1))
    covariance=np.cov(minute,rowvar=False)
    source.close(weights@covariance@weights,total)
    group=np.stack([blocks(b,120)[1:,0],blocks(p,120)[1:,0]])
    source.close(group.var(1,ddof=1).sum()-2*np.cov(group)[0,1],total)
    # A pair of request cohorts begun during the window still owes its future cost.
    age_max=np.maximum(b[:,:,3],p[:,:,3])
    return dict(scales=scales,full=pairs[:,0].tolist(),arrivals=int(b[0,-1,0]),
                max_age_sum=float(age_max.max()),age_over_minute=int((age_max>=60).sum()),
                max_pending=int(max(b[:,:,2].max(),p[:,:,2].max())),
                minute_variance_terms=dict(diagonal=diagonal,off_diagonal=total-diagonal,total=total),
                requests_per_minute=counts.tolist())


def archive():
    checked=source.archive()
    assert checked["digest_set"]=="0932cd3ee3241e1f1acd4f886bfe7a06be627cf2417672d06c347c19b9cd1a3a"
    traces={}
    for k,row in checked["results"].items():
        raw=source.rows(source.OLD/f"{k}.jsonl")
        n=row["epochs"]
        arr=np.diff([0]+[x["arrived"] for x in raw[:n]])
        a=np.array([x["delta"] for x in raw[:n]])
        assert len(arr)==n and (arr>0).all()
        traces[k]=(a,arr)
    records=[]
    for pair in checked["pairs"]:
        i,j=pair["pair"]
        a,n=traces[i]
        b,m=traces[j]
        assert len(n)==168 and np.array_equal(n,m)
        d=(b-a)*1000/n
        terminal=pair["total"]
        assert np.all(d!=0) and terminal!=0
        crossing={}
        for hours in (2,6,12,24,48,96,168):
            h=hours//2
            v=(b[:h]-a[:h]).sum()*1000/n[:h].sum()
            crossing[str(hours)]=float(v)
        records.append(dict(pair=[i,j],final=terminal,fast=pair["both_subsecond"],
                            prefix=crossing,flip_next=int((d[:-1]*d[1:]<0).sum()),
                            flip_next_over5=int(((d[:-1]*d[1:]<0)&(np.minimum(abs(d[:-1]),abs(d[1:]))>5)).sum()),
                            opposite=int((terminal*d<0).sum()),range=desc(d)))
    def summarize_pairs(arr):
        return dict(n=len(arr),flips={h:sum(v*s["final"]<0 for s in arr for v in [s["prefix"][h]])
                                      for h in arr[0]["prefix"]},
                    any_flip=sum(s["opposite"]>0 for s in arr),
                    next_over5=sum(s["flip_next_over5"] for s in arr),
                    next=sum(s["flip_next"] for s in arr),opposite=sum(s["opposite"] for s in arr),
                    original_positive=sum(s["final"]>0 for s in arr))
    short={}
    for k,row in checked["results"].items():
        a,n=traces[k]
        v=a*1000/n
        short[k]=dict(done=row["done"],t=row["tick"],first=v[0],within=desc(v),
                      first_half=float(1000*a[:84].sum()/n[:84].sum()) if row["done"] else None,
                      last_half=float(1000*a[84:].sum()/n[84:].sum()) if row["done"] else None)
    return dict(sha=checked["commit"],digest=checked["digest_set"],pairs=records,paths=short,
                all_complete=summarize_pairs(records),both_fast=summarize_pairs([p for p in records if p["fast"]]),
                gap_over5=summarize_pairs([p for p in records if abs(p["final"])>5]),
                stopped_first=desc([v["first"] for v in short.values() if not v["done"]]))


def previous():
    check=source.current(source.ROOT/"r1")
    result={}
    for seed in check["per_seed"]:
        sides=[]
        for arm in ("base","plus"):
            data=source.rows(source.ROOT/"r1"/f"{seed}-{arm}.jsonl")[2:]
            values=np.array([[t["risk"]["area"],t["report"]["arrived"]] for t in data])
            v=np.diff(values,axis=0,prepend=[[0.,0.]])
            sides.append(v[:,0]*1000/v[:,1])
        result[seed]=(sides[1]-sides[0]).tolist()
    return result


def analyze():
    meta=json.loads((RAW/"manifest.json").read_text())
    end=json.loads((RAW/"end.json").read_text())
    assert end["calls"]==136 and end["sha"]==meta["sha"] and len(end["files"])==137
    assert end["sha"]=="ba23d2868fcfa7db28a385fe73d1b92c237b5ebd"
    assert source.sha(RAW/"end.json")=="1b08053084a44fff727976e300caf0a0bf1160ca7f3222f66f83d5cc31b779ea"
    assert all(source.sha(RAW/name)==digest for name,digest in end["files"].items())
    assert meta["engine"]==source.sha(ROOT/"engine.dll") and meta["iterations"]==16
    assert meta["seeds"]==list(range(90000001,90000005))
    seeds={str(s):one_seed(s,meta["sha"]) for s in meta["seeds"]}
    prior=previous()
    for k,r in seeds.items():
        source.close(prior[int(k)][0],r["full"][0])
    scales={}
    for k in map(str,LENGTHS):
        data=[s["scales"][k] for s in seeds.values()]
        scales[k]={key:sum(x[key] for x in data)
                   for key in ("paired_positive","paired_zero","trials","separate_positive","comparisons")}
        for name in ("base","plus","delta","independent"):
            sd=[x[name]["sd_rms"] if name!="independent" else x["independent_sd_rms"] for x in data]
            scales[k][name]=float(np.sqrt(np.mean(np.square(sd))))
        scales[k]["first_sd_rms"]=float(np.sqrt(np.mean([x["delta"]["first"]["sd"]**2 for x in data])))
        scales[k]["time_blocks"]=sum(len(x["delta"]["mean_by_block"]) for x in data)
        scales[k]["positive_block_means"]=sum(sum(v>0 for v in x["delta"]["mean_by_block"]) for x in data)
        scales[k]["opposite_to_own_full"]=sum(int(np.count_nonzero(
            np.array(z["scales"][k]["original_delta"])*z["full"][0]<0)) for z in seeds.values())
    git=shutil.which("git") or r"C:\tool\Git\Git\cmd\git.exe"
    return dict(analysis_sha=subprocess.check_output([git,"rev-parse","HEAD"],text=True).strip(),
                meta=meta,seconds=end["seconds"],input=source.sha(RAW/"end.json"),
                seeds=seeds,scales=scales,prior=prior,archive=archive(),
                one_side_zero_events_95=1-0.05**(1/16))


if __name__=="__main__":
    if not __debug__:
        raise ValueError("Assertions required")
    print(json.dumps(analyze(),indent=2,sort_keys=True,allow_nan=False))
