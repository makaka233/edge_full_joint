"""REBUILD192. Offline secondary audit of four_a. No live policy or simulator.

python -B -m research.REBUILD192.quartet_variance --out quartet_variance_a

Each frozen actor has 48 estates and four conditional draws per estate. All
six pairs are dependent. Compare equal four-episode estimators of the SAME
kernel mean within each analysis. Kernel h is the raw paired cost gradient.
Kernel d is unit(h) for each pair separately. Its mean need not be parallel
to E[h]. No common scaling or normalization of the final average is applied.
"""
import argparse
import csv
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import platform
import re
import time

if __name__ == "__main__":
    for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
        os.environ[k]="1"

import numpy as np
from simulation.catalog192 import BUS, M, key
from . import four_variance as fv
from .availability_audit import low_priority


ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"runs/results/REBUILD192"
SOURCE=OUT/"four_a"
SYSTEMS=tuple(range(19647000,19647048))
MODELS={"ext_full_1":512,"h7_login":1536}
P=3387
SEED=192941
DRAWS=10000
EPS=1.e-12
FILES={"design.json":"58c04a6a3caae4ac63edd0ec74a22db37c2eae462da4ff6558b28a52f3764b52",
       "run.json":"b725808d1a23205dda8ece3f0bb0ca9cfc60f8d7dba69b4b2a23605851a3bf9a",
       "summary.json":"ba890380a68047981132574eb099f902a58b56195111a7db7d0057ed10fe03b7"}
ORDER=tuple(pair for group in fv.PAIRS for pair in group)
NOTES=[
    "Two separate frozen policies. Both use the same 48 audit estates. Never pool 96 rows as iid. "
    "No training, deployment execution, native library loading, optimizer step or policy evaluation here.",
    "Source score vectors are the archived sums of trajectory log-probability derivatives at each "
    "step. The capture replay-error bound is checked as reported. This does not re-differentiate "
    "the actor. SHA, identity, common inputs, settlement, areas and all six gradients are checked.",
    "Each h_ab uses the full period areas in request seconds including terminal settlement. "
    "Equivalently sum 0.5*(area_a[t]-area_b[t])*(prefix_score_a[t]-prefix_score_b[t]). "
    "All four own score-times-cost terms in the six-pair raw mean retain coefficient 1/4.",
    "Normalize h separately to d=h/(norm(h)+1e-12). Use four_variance.report independently on h and d. "
    "Only the common kernel mean is preserved across 2x2 and 1x4 within each comparison. "
    "No division by cost, number of requests, trajectory length or norm of the final average.",
    "For either kernel, 2x2 averages one pair from each of two independently drawn estates. "
    "1x4 averages all six pairs on a single estate. gain=variance_2x2-variance_1x4. "
    "Variance traces of vectors before any fixed learning-rate scaling are compared. "
    "A fixed -0.04 parameter step scales both variances by 0.0016 and leaves fractional gain unchanged.",
    "The original gate in FOUR.md concerns h only. The d comparison, h-vs-d alignment and "
    "arm sensitivities are secondary diagnostics. No conclusion about improvement or long-run risk.",
    "Intervals are percentile resamples of 48 complete systems, seed 192941 and 10000 draws. "
    "Deletion removes one system. Cross dots exclude self draw slots. Resampling can select an "
    "estate repeatedly in distinct slots. Estimates of squared means or B can be negative.",
    "The mixed cross_dot averages U_h(X) dot U_d(Y) across ordered distinct systems. It "
    "estimates E[h] dot E[d] under independent systems. A positive value alone cannot rule "
    "out normalization bias. The cosine of observed sample means is only descriptive.",
    "An arm is severe if any 900 s frame ends over 10000 pending or the final drain exceeds "
    "900 s. Removing the three incident pairs is an influence diagnostic only. Remaining "
    "pairs are reaveraged over three. This changes the estimator and is never a training rule.",
    "For every arm, incident pairs carry 3/6 of arithmetic weight. The fixed-denominator "
    "incident vector is their sum divided by six. It is not the causal contribution of that "
    "arm alone. Its projection can be negative or above one. All four such weights sum to two "
    "because every pair has two arms. A severity event is not an independent sample per pair.",
]


def require(ok,label):
    if not ok:
        raise ValueError(label)


def digest(data):
    return sha256(data).hexdigest()


def read(path,hashes,expected=None):
    data=path.read_bytes()
    sha=digest(data)
    require(expected is None or sha==expected,f"sha mismatch {path}")
    hashes[path.relative_to(ROOT).as_posix()]=sha
    return data


def metadata(hashes):
    top={k:json.loads(read(SOURCE/k,hashes,v)) for k,v in FILES.items()}
    m,design=top["run.json"],top["design.json"]
    require(m["revision"]=="7d5347acc88e0e7fd11b33d3e9de2113c3981a08"
            and m["argv"][1:]==["study192","four","--run","four_a"]
            and tuple(design["systems"])==SYSTEMS and set(design["sources"])==set(MODELS)
            and set(top["summary.json"]["results"])==set(MODELS),"origin or system order")
    read(Path(fv.__file__).resolve(),hashes,design["analysis"])
    read(ROOT/"research/REBUILD192/FOUR.md",hashes,design["protocol"])
    read(Path(__file__).resolve(),hashes)
    read(ROOT/"research/REBUILD192/availability_audit.py",hashes)
    for folder,modules in (("training","four learn admission ensemble bracket agent"),
                           ("simulation","catalog world")):
        for tag in modules.split():
            name=tag+"192.py"
            read(ROOT/folder/name,hashes,m["hashes"][name])
    for name,(step,meta,weight) in design["sources"].items():
        run=json.loads(read(OUT/name/"run.json",hashes,meta))
        require(step==MODELS[name] and run["dll"]==m["dll"] and
                all(m["hashes"].get(k)==v for k,v in run["hashes"].items()),"frozen model")
        read(OUT/name/f"w{step:05d}.pt",hashes,weight)
    expected=set(FILES)
    for name in MODELS:
        for ix in SYSTEMS:
            stem=f"{ix}_{name}"
            expected.add(stem+".json")
            expected.update(stem+"_"+str(tag)+".npz" for tag in (0,1,2,3,"scores"))
    actual={p.name for p in SOURCE.iterdir() if p.suffix in (".npz",".json")}
    require(actual==expected,"incomplete or extra source records")
    return top


def finite(v,shape):
    a=np.asarray(v)
    require(a.shape==shape and a.dtype==np.float64 and np.isfinite(a).all(),"shape, dtype or values")
    return a


def normalize(h):
    require(h.dtype==np.float64 and np.isfinite(h).all(),"invalid h")
    lengths=np.linalg.norm(h,axis=-1,keepdims=True)
    require(np.isfinite(lengths).all(),"pair norm overflow")
    return h/(lengths+EPS)


def rebuild(scores,areas,pairs,width=P):
    """Reproduce archive summation and independently sum costs times cumulative scores."""
    s=finite(scores,(4,12,width))
    a=finite(areas,(4,12))
    h=finite(pairs,(3,2,width))
    require((a>=0).all(),"negative area")
    direct=fv.pairing(s,a)
    np.testing.assert_array_equal(h,direct)
    prefix=np.stack([.5*np.sum((a[i]-a[j])[:,None]*np.cumsum(s[i]-s[j],axis=0),axis=0)
                     for i,j in ORDER]).reshape(h.shape)
    np.testing.assert_allclose(prefix,h,rtol=1.e-8,atol=1.e-5)
    diff=prefix-h
    return direct,dict(stored_max_abs=np.abs(h-direct).max(),prefix_max_abs=np.abs(diff).max(),
                       prefix_relative_l2=(np.linalg.norm(diff,axis=-1)/
                                           (np.linalg.norm(h,axis=-1)+EPS)).max())


def tape(data,row,areas):
    with np.load(io.BytesIO(data),allow_pickle=False) as archive:
        z={k:archive[k] for k in ("history","hist","rates","opening","market","indices","x",
                                  "exposure","frames","paths","logp","count","pairs","offered")}
    require(all(np.isfinite(v).all() for v in z.values()),"nonfinite episode tape")
    n=row["nodes"]
    f=finite(z["frames"],(96,24))
    history=z["history"]
    exposure=z["exposure"]
    x=z["x"]
    pairs=z["pairs"]
    require(history.shape==(96,32,8) and history.min()>=0 and z["hist"].shape==(32768,)
            and z["rates"].shape==(12,32,8) and z["opening"].shape==(32,8,2)
            and z["market"].shape==(32,8) and z["indices"].shape==(32,)
            and z["offered"].shape==(12,3,exposure.shape[1]-1)
            and exposure.shape[0]==12 and exposure.shape[1]>=n+33 and exposure.min()>=0
            and x.shape==(12,M,n) and np.isin(x,[0,1]).all() and x.any(2).all()
            and pairs.shape==(M,n,4) and pairs[:,:,0].sum()==row["decisions"]
            and z["logp"].shape==z["paths"].shape==(z["count"].sum(),)
            and (z["logp"]<=1.e-12).all(),"invalid physical arrays")
    np.testing.assert_array_equal(z["count"],x.sum((1,2))+1)
    stops=z["count"].cumsum()-1
    require((z["paths"][stops]==M*n).all(),"invalid STOP")
    ids=np.delete(z["paths"],stops)
    require((ids>=0).all() and (ids<M*n).all(),"invalid actions")
    slots=np.repeat(np.arange(12),z["count"]-1)
    np.testing.assert_array_equal(np.sort(ids+M*n*slots),np.flatnonzero(x))
    np.testing.assert_array_equal(f[:,0],history.sum((1,2)))
    np.testing.assert_array_equal(f[:,23],np.cumsum(f[:,0]-f[:,1]))
    np.testing.assert_array_equal(f[:-1,4],f[:-1,23])
    np.testing.assert_array_equal(history.sum((0,1))[BUS],pairs[:,:,0].sum(1))
    np.testing.assert_allclose(pairs[:,:,1].sum(0),exposure[:,:n].sum(0),atol=1.e-6,rtol=1.e-7)
    require(f[-1,18]==86400 and f[-1,19]==row["elapsed_physical"]>=86400 and f[-1,23]==0
            and history.sum()==row["requests"]==z["hist"].sum()
            and f[:,4].max()==row["backlog"] and f[-1,4]==row["drain"],"closure")
    np.testing.assert_array_equal(exposure.sum(1),areas)
    np.testing.assert_allclose(f[:,3].reshape(12,8).sum(1),areas,rtol=2.e-8,atol=1.e-7)
    np.testing.assert_allclose([f[:,2].sum(),f[-1,20],f[-1,21],f[-1,22],areas.sum()],
                               row["total"],rtol=2.e-8,atol=1.e-7)
    return {k:z[k] for k in ("history","opening","indices","market","rates")},z["offered"][:,2]


def quartet(ix,name,hashes):
    stem=f"{ix}_{name}"
    record=json.loads(read(SOURCE/(stem+".json"),hashes))
    files=record["files"]
    require(set(files)=={f"{stem}_{tag}.npz" for tag in (0,1,2,3,"scores")}
            and record["seed"]==key("audit",ix,"eval") and 0<=record["max_error"]<=1.e-7
            and len(record["rows"])==4,"quartet header")
    def archive(tag):
        filename=f"{stem}_{tag}.npz"
        return read(SOURCE/filename,hashes,files[filename])
    with np.load(io.BytesIO(archive("scores")),allow_pickle=False) as data:
        require(set(data.files)=={"scores","areas","pairs"},"score keys")
        areas=data["areas"]
        h,errors=rebuild(data["scores"],areas,data["pairs"])
    rows=record["rows"]
    for arm,r in enumerate(rows):
        require((r["index"],r["split"],r["arm"],r["steps"],r["update"],r["seed"],r["observations"])
                ==(ix,"audit",arm,12,0,record["seed"],2*MODELS[name]) and r["hash"]==rows[0]["hash"]
                and r["integration_error"]<=1.e-7,"arm identity")
        shared,capacity=tape(archive(arm),r,areas[arm])
        if not arm:
            reference=shared
            caps=capacity
        else:
            for k,a in shared.items():
                np.testing.assert_array_equal(a,reference[k])
            np.testing.assert_array_equal(caps,capacity)
    identity=(rows[0]["hash"],rows[0]["seed"],digest(reference["history"].tobytes()),
              digest(reference["opening"].tobytes()),digest(caps.tobytes()))
    return h,rows,dict(system=ix,archived_logp_error=record["max_error"],**errors),identity


def cosine(a,b):
    den=np.linalg.norm(a)*np.linalg.norm(b)
    return float(a@b/den) if den else None


def influence(pairs,arm):
    """An arm enters three dependent pairs. Delete them only for sensitivity analysis."""
    require(0<=arm<4 and pairs.ndim==3 and pairs.shape[:2]==(3,2)
            and np.isfinite(pairs).all(),"arm or pairs")
    vec=pairs.reshape(6,-1)
    mask=np.array([arm in pair for pair in ORDER])
    full=vec.mean(0)
    part=vec[mask].sum(0)/6.
    without=vec[~mask].mean(0)
    delta=full-without
    n=np.linalg.norm(full)
    denom=np.linalg.norm(vec,axis=1).sum()
    return dict(pairs=[list(p) for p in ORDER if arm in p],count=int(mask.sum()),
        arithmetic_weight=mask.mean(),all_norm=n,incident_fixed_norm=np.linalg.norm(part),
        surviving_fixed_norm=np.linalg.norm(.5*without),without_norm=np.linalg.norm(without),
        incident_projection=float(part@full/(n*n)) if n else None,
        incident_norm_share=np.linalg.norm(vec[mask],axis=1).sum()/denom if denom else None,
        delete_delta=np.linalg.norm(delta),relative_delta=np.linalg.norm(delta)/n if n else None,
        cosine=cosine(full,without))


def effects(h,d,rows):
    results=[]
    for i,batch in enumerate(rows):
        for arm,r in enumerate(batch):
            drain=r["elapsed_physical"]-86400.
            data=dict(system=r["index"],arm=arm,requests=r["requests"],area=r["total"],
                      delay=r["delay"],peak=r["backlog"],drain_s=drain,
                      severe=bool(r["backlog"]>10000 or drain>900.))
            for tag,kernel in (("raw",h),("direction",d)):
                details=influence(kernel[i],arm)
                data.update({tag+"_"+k:v for k,v in details.items() if k!="pairs"})
            data["incident_pairs"]=" ".join(f"{a}{b}" for a,b in ORDER if arm in (a,b))
            results.append(data)
    triggered=[]
    for row in results:
        if not row["severe"]:
            continue
        k=SYSTEMS.index(row["system"])
        arms=[r for r in results if r["system"]==row["system"]]
        norms=np.linalg.norm(h[k].reshape(6,-1),axis=1)
        ranking={}
        for tag in ("raw","direction"):
            for metric in ("delete_delta","relative_delta","cosine","incident_projection"):
                key_name=tag+"_"+metric
                values=[r[key_name] for r in results if r[key_name] is not None]
                if not values or row[key_name] is None:
                    continue
                v=np.asarray(values)
                ranking[key_name]=dict(among=len(v),smaller=int((v<row[key_name]).sum()),
                    equal=int((v==row[key_name]).sum()),quantiles_05_50_95=np.quantile(v,[.05,.5,.95]))
        triggered.append(dict(arm=row,quartet=arms,raw_norms=norms,rank=ranking,
            raw_six_mean_cos_direction=cosine(h[k].mean((0,1)),d[k].mean((0,1)))))
    return results,triggered


def mixed_dot(u,v,counts):
    """Ordered cross-system dot. Repeated bootstrap slots include repeated observations."""
    c=np.asarray(counts,dtype=float)
    require(u.shape==v.shape and u.ndim==2 and c.ndim==2 and c.shape[1]==len(u)
            and (c.sum(1)>1).all() and (c>=0).all(),"mixed input")
    m=c.sum(1)
    products=u@v.T
    # Subtract one diagonal contribution per slot only.
    return (np.einsum("bi,bj,ij->b",c,c,products)-c@products.diagonal())/(m*(m-1))


def supplementary(h,d,raw,unit,*,draws=DRAWS,seed=SEED):
    """Paired resamples for ratios and mixed dot, synchronized to fv.report."""
    n=len(h)
    require(n>=3,"at least three systems for leave-one")
    u,v=h.mean((1,2)),d.mean((1,2))
    ht,dt=fv._terms(h),fv._terms(d)
    def values(c):
        result={}
        for tag,terms in (("raw",ht),("direction",dt)):
            est=fv._estimates(terms,c)
            var=est["variance_2x2"]
            require((var>0).all(),"undefined fractional variance gain")
            result[tag+"_fraction"]=est["gain"]/var
            result[tag+"_gain"]=est["gain"]
            result[tag+"_cross"]=est["cross_dot"]
        result["h_cross_d"]=mixed_dot(u,v,c)
        return result
    w=np.ones((1,n))
    full=values(w)
    leave=values(w-np.eye(n))
    rng=np.random.default_rng(seed)
    sample={k:np.empty(draws) for k in full}
    for start in range(0,draws,256):
        m=min(draws-start,256)
        counts=np.zeros((m,n))
        ids=rng.integers(0,n,size=(m,n))
        np.add.at(counts,(np.arange(m)[:,None],ids),1.)
        for k,x in values(counts).items():
            sample[k][start:start+m]=x
    out={k:dict(mean=float(full[k][0]),ci95=np.quantile(sample[k],[.025,.975]),
                leave_one=[leave[k].min(),leave[k].max()],deleted_values=leave[k])
         for k in full}
    for tag,stats in (("raw",raw),("direction",unit)):
        for name in ("gain","cross_dot"):
            field=out[tag+("_gain" if name=="gain" else "_cross")]
            np.testing.assert_allclose(field["ci95"],stats["ci95"][name])
            np.testing.assert_allclose(field["leave_one"],stats["leave_one"][name])
            np.testing.assert_allclose(field["mean"],stats[name])
    out["sample_mean_cosine"]=cosine(u.mean(0),v.mean(0))
    return out


def verify(a,b):
    """Compare the whole first-party variance report including per-system deletions."""
    if isinstance(b,dict):
        require(a.keys()==b.keys(),"report keys")
        for k,v in b.items():
            verify(a[k],v)
    elif isinstance(b,list):
        require(len(a)==len(b),"report length")
        for left,right in zip(a,b,strict=True):
            verify(left,right)
    elif isinstance(b,float):
        require(abs(a-b)<=1.e-14+1.e-11*abs(b),"archived estimator mismatch")
    else:
        require(a==b,"archive mismatch")


def analyze(name,original,hashes):
    hs,batches,evidence,identities=[],[],[],[]
    for ix in SYSTEMS:
        h,rows,errors,identity=quartet(ix,name,hashes)
        hs.append(h)
        batches.append(rows)
        evidence.append(errors)
        identities.append(identity)
    h=np.stack(hs)
    d=normalize(h)
    raw=fv.report(h,draws=DRAWS,seed=SEED)
    verify(raw,original["estimate"])
    direction=fv.report(d,draws=DRAWS,seed=SEED)
    # The original textual disclaimers in fv.report are specific to h.
    direction["notes"]=[
        "Applied to d per pair. This estimates the trace variance of an average of normalized "
        "pair vectors, not the raw cost gradient or the normalization of a six-pair average.",
        "Sampling assumptions, interval construction, signs and limitations in the top-level notes."]
    extra=supplementary(h,d,raw,direction)
    influences,severe=effects(h,d,batches)
    captured_error=max(v["archived_logp_error"] for v in evidence)
    requests=sum(r["requests"] for r in influences)
    total=sum(r["area"] for r in influences)
    raw_pass=(extra["raw_fraction"]["mean"]>=.1 and raw["ci95"]["gain"][0]>0
              and raw["leave_one"]["gain"][0]>0)
    replay=dict(supported=raw_pass,maximum_error=captured_error,requests=requests,
        delay=total/requests,episodes=len(influences),fraction=extra["raw_fraction"]["mean"],
        failed=len(severe),severe=sum(r["peak"]>10000 for r in influences),
        drain=sum(r["drain_s"]>900 for r in influences),
        area_share_failed=sum(r["area"] for r in influences if r["severe"])/total)
    verify(replay,{k:v for k,v in original.items() if k!="estimate"})
    for row in severe:
        i=SYSTEMS.index(row["arm"]["system"])
        row["delete_entire_system"]={k:v["deleted_values"][i] for k,v in extra.items()
                                     if isinstance(v,dict)}
    return dict(raw=raw,direction=direction,supplementary=extra,severe_arms=severe,
                reconstruction=evidence,original_summary=replay,
                max_prefix_relative_l2=max(r["prefix_relative_l2"] for r in evidence),
                max_prefix_abs=max(r["prefix_max_abs"] for r in evidence),
                max_stored_abs=max(r["stored_max_abs"] for r in evidence)),influences,identities


def scalar(x):
    return x.tolist() if isinstance(x,np.ndarray) else x.item()


def destination(name):
    result=OUT/name
    require(Path.cwd()==ROOT and re.fullmatch("quartet_variance_[A-Za-z0-9_]+",name)
            and result.resolve().parent==OUT.resolve() and not result.exists(),"fresh quartet_variance_ directory")
    return result


def main(argv=None):
    cli=argparse.ArgumentParser(allow_abbrev=False)
    cli.add_argument("--out",required=True)
    out=destination(cli.parse_args(argv).out)
    priority=low_priority()
    out.mkdir()
    start,clock=time.perf_counter(),time.process_time()
    hashes={}
    original=metadata(hashes)
    summary=dict(note=NOTES,source="four_a",revision=original["run.json"]["revision"],
        model_steps=MODELS,systems_in_order=SYSTEMS,pair_order=ORDER,epsilon=EPS,priority=priority,
        numpy=np.__version__,python=platform.python_version(),results={})
    identities=None
    for name in MODELS:
        data,arms,shared=analyze(name,original["summary.json"]["results"][name],hashes)
        require(identities is None or shared==identities,"cross-checkpoint physical identity")
        identities=shared
        with (out/(name+"_arms.csv")).open("x",encoding="utf-8",newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=list(arms[0]))
            writer.writeheader()
            writer.writerows(arms)
        summary["results"][name]=data
        print(name,"fraction raw and unit",data["supplementary"]["raw_fraction"]["mean"],
              data["supplementary"]["direction_fraction"]["mean"],"severe",len(data["severe_arms"]),flush=True)
    require(original["summary.json"]["support"]==all(data["original_summary"]["supported"]
            for data in summary["results"].values()),"original joint decision")
    with (out/"sources.json").open("x",encoding="utf-8") as stream:
        json.dump(dict(files=hashes,design=original["design.json"]),stream,indent=2)
    summary.update(wall_s=time.perf_counter()-start,cpu_s=time.process_time()-clock,
                   files={p.name:digest(p.read_bytes()) for p in out.iterdir()})
    with (out/"summary.json").open("x",encoding="utf-8") as stream:
        json.dump(summary,stream,default=scalar,indent=2,allow_nan=False)
    print(out,summary["wall_s"],summary["cpu_s"])


if __name__=="__main__":
    main()
