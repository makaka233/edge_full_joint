"""Offline frozen-policy and paired-archive audit of bracket_a.

python -B -m research.REBUILD192.bracket_audit

Never instantiate World or run physical events. Only reconstruct cold observations,
prefix scores, choices, static exposures and accounting from the archived evidence.
"""
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import subprocess
import time
from types import SimpleNamespace

for var in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"

from .paired_runs import ROOT, digest, folder, read, require, percentile, TAIL
import numpy as np
import torch
from simulation.catalog192 import AP,B,BUS,M,draw,key,provision
from training import agent192 as agent, bracket192 as bracket
from training.management192 import LAYERS
from training.validate192 import get


BASE, FIT, OUT = [folder(n) for n in ("bracket_a","h5_exposure","bracket_audit_a")]
FIRST, N, U, K = 19283000,64,256,32
MODES = ("point","aggregate","composition")
PAIRS = ((0,1),(0,2),(1,2))
INPUTS = {}


def record(p):
    INPUTS[p.relative_to(ROOT).as_posix()] = digest(p.read_bytes())


def verify_sources():
    for name in ("run.json","inputs.json","summary.json"):
        record(BASE/name)
    record(FIT/"run.json")
    record(FIT/"w00256.pt")
    meta = read(BASE/"run.json")
    require(digest((BASE/"run.json").read_bytes()) ==
            "f687c6a5ce4ad699211825b588e696d1603fbc60ed45b7c296a3ec746ebc3ce1" and
            digest((FIT/"run.json").read_bytes()) ==
            "05539e461b38fa91042119a2b5a045fb87699831ea5ef0b168dec783d0635247" and
            digest((ROOT/"native"/meta["dll"]).read_bytes()) ==
            "423c680b726b21f4022bd49fb7b6dcf48efacb9c16ff3f1ba68bf70f79f92d54", "wrong archive")
    root = Path(__file__).resolve().parents[2]
    for name in ("training/bracket192.py","training/mixture192.py","training/agent192.py",
                 "training/noise192.py","training/validate192.py","training/forecast192.py",
                 "training/management192.py","simulation/catalog192.py","simulation/world192.py",
                 "simulation/edge192/decision.cpp","simulation/edge192/engine.cpp"):
        data = subprocess.check_output(["git","--no-replace-objects","cat-file","blob",
                                        meta["revision"]+":"+name],cwd=root)
        require(digest(data)==meta["hashes"][Path(name).name] and
                data==(root/name).read_bytes(),f"wrong source {name}")
    inp = read(BASE/"inputs.json")
    actor,fore,resp,factor,sha = get(FIT.name,U,"base",snapshot=True)
    require(not factor and resp.extend and not resp.scale and
            (inp["source"],inp["update"],inp["weights"],inp["first"],inp["K"],tuple(inp["modes"])) ==
            (FIT.name,U,sha,FIRST,K,MODES),"wrong frozen policy")
    rates = agent.estimate(fore,np.zeros((0,AP,B))).double().numpy()
    np.testing.assert_array_equal(rates,inp["rates"])
    counts = []
    seen = set()
    with (FIT/"episodes.jsonl").open("rb") as f:
        for u in range(1,U+1):
            for j in range(2):
                index = key("fit",192941,("estate",u,j))
                require(index not in seen,"repeated history source")
                seen.add(index)
                past = []
                for arm in (0,1):
                    row = json.loads(f.readline())
                    require((row["split"],row["index"],row["update"],row["arm"],row["seed"]) ==
                            ("fit",index,u,arm,192941),"wrong history source")
                    path = FIT/f"e{u:05d}_{index}_{arm}.npz"
                    record(path)
                    with np.load(path,allow_pickle=False) as z:
                        past.append(z["history"][:8])
                np.testing.assert_array_equal(*past)
                counts.append(past[0].sum((0,1)))
    data = np.stack(counts)
    np.testing.assert_array_equal(data,inp["training_counts"])
    require(digest(data.tobytes())==inp["sha"],"wrong training observations")
    return actor,resp,rates,data


def market(data,mu,index):
    ids = np.random.default_rng(key("audit",index,"past_counts")).choice(len(data),K,replace=False)
    x = data[ids].astype(float)
    volume = x.sum(1,keepdims=True)
    markets = dict(point=mu[None],aggregate=volume/volume.mean()*mu,composition=x/x.mean(0)*mu)
    selected,actual = bracket.scenarios(data,mu,index)
    np.testing.assert_array_equal(ids,selected)
    for k,m in markets.items():
        np.testing.assert_array_equal(m,actual[k])
        np.testing.assert_allclose(m.mean(0),mu,rtol=1.e-12,atol=1.e-13)
    a,b = [markets[n].sum(1) for n in MODES[1:]]
    return ids,markets,dict(max_mean_error=max(float(abs(m.mean(0)-mu).max()) for m in markets.values()),
            volume_relative_rms=float(np.sqrt(np.mean((a-b)**2))/mu.sum()),
            max_total_gap=float(abs(a-b).max()),cv_aggregate=float(a.std()/a.mean()),
            cv_composition=float(b.std()/b.mean()),scenario_ids=ids.tolist())


def cold(s,caps):
    def check(x):
        require(x.shape==(M,s.n) and (x<=1).all() and x.any(1).all(),"illegal matrix")
        for capacity in (s.ram,s.disk):
            require((capacity[:M]@x<=capacity[M:]).all(),"illegal memory or storage")
    zero = np.zeros((M,s.n),np.uint8)
    # Expose ONLY frame zero and the physical constants. No future frame,
    # arrivals, hidden rates, registration totals or past execution results.
    fields = ("n","edges","paths","work","entry","ram","disk","mb","route","dst")
    obs = SimpleNamespace(**{k:getattr(s,k) for k in fields})
    return SimpleNamespace(s=obs,caps=caps[:1],t=0,previous=zero,last=None,pins=zero,
                           cached=zero,residual=np.zeros((caps.shape[1],2)),check=check)


def ledger(s,r,z):
    q,history,f,work,pairs,area,hist = [z[k] for k in
                                     ("x","history","frames","resources","pairs","exposure","hist")]
    n = r["requests"]
    require(q.dtype==np.uint8 and len(z["ids"])==q.sum()+1==len(z["logp"])
            and z["ids"][-1]==M*s.n and r["copies"]==q.sum() and np.isfinite(z["logp"]).all(),
            "inconsistent action")
    np.testing.assert_array_equal(np.bincount(z["ids"][:-1],minlength=q.size),q.ravel())
    np.testing.assert_array_equal(history.sum((1,2)),f[:,0])
    np.testing.assert_array_equal(np.cumsum(f[:,0]-f[:,1]),f[:,23])
    np.testing.assert_array_equal(f[:-1,4],f[:-1,23])
    np.testing.assert_array_equal(work[:,0],work[:,5])
    np.testing.assert_array_equal(work[-AP:,0],2*history.sum((0,2)))
    np.testing.assert_array_equal(pairs[:,:,0].sum(1),history.sum((0,1))[BUS])
    np.testing.assert_array_equal(pairs[:,:,0].sum(0),work[:s.n,0])
    require(not pairs[:,:,0][q==0].any() and int(pairs[:,:,0].sum())==r["decisions"]
            and f[-1,23]==0 and f[-1,4]==r["drain"] and f[:,4].max()==r["backlog"]
            and n==history.sum()==hist.sum()==f[:,1].sum() and all(r[k]==percentile(hist,p) for k,p in TAIL.items())
            and f[-1,18]==7200 and f[-1,19]==r["elapsed_physical"]>=7200,
            "inconsistent dispatch, inventory or settlement")
    np.testing.assert_allclose([*f[-1,20:23],f[:,2].sum(),f[:,3].sum(),area.sum(),
        work[:,2].sum()+area[0,-1],n*r["delay"]],r["total"],rtol=2e-8)
    np.testing.assert_allclose(work[:,2],area[0,:-1],rtol=2e-8,atol=1e-6)
    np.testing.assert_allclose(f[:,8:11].sum(0)/n,r["cpu_wire_radio"],rtol=2e-8)
    np.testing.assert_allclose([r["copies"],(q.sum(1)@LAYERS)*8.388608],z["pulls"][0],rtol=1e-11)
    cpu = work[:s.n,1]/(900*z["caps"][:,:s.n].sum(0))
    np.testing.assert_array_equal(cpu,z["cpu"])
    require(r["cpu_ratio"]==cpu.max() and 0<=r["error"]<=1e-7,"CPU/replay mismatch")


def audit(index,actor,resp,rates,data):
    path = BASE/f"{index}.json"
    record(path)
    rows = read(path)
    require([(r["trial"],r["arm"],r["mode"]) for r in rows]==
            [(t,a,m) for t in range(2) for a in range(2) for m in MODES],"wrong paired order")
    ids,markets,info = market(data,rates.sum(0),index)
    estate = provision(draw("audit",index))
    identities = []
    for t in (0,1):
        ix = index if t==0 else key("audit",index,"second_tape")
        s = replace(estate,index=ix)
        caps = s.exogenous(8)[1]
        w = cold(s,caps)
        history = None
        for r in rows[6*t:6*t+6]:
            a,m = r["arm"],r["mode"]
            seed = key("audit",index,("cold_action",a))
            require((r["index"],r["ix"],r["action_seed"])==(index,ix,seed),"crossed seed key")
            path = BASE/f"{index}_{t}_{a}_{m}.npz"
            record(path)
            with np.load(path,allow_pickle=False) as raw:
                z = {k:raw[k] for k in raw.files}
            np.testing.assert_array_equal(z["obs"],ids)
            np.testing.assert_array_equal(z["caps"],caps)
            identity = (r["hash"],r["requests"],digest(z["history"].tobytes()))
            if history is None:
                history = identity
            require(identity==history,"different requests across arms")
            ledger(s,r,z)
            rng = np.random.default_rng(seed)
            if m=="point":
                tr = agent.sample(w,actor,resp,rates,rng)
                pick,_ = tr.replay(actor)
                err = float(abs(pick.numpy()-tr.logp).max())
            else:
                tr,err = bracket.policy(w,actor,resp,rates,rng,markets[m])
            for k in ("ids","logp","x","load"):
                np.testing.assert_array_equal(getattr(tr,k),z[k])
            require(err==r["error"] and tr.underflow==r["underflow"] and tr.max_range==r["span"],
                    "wrong replay diagnostics")
        identities.append(history)
    require(identities[0]!=identities[1],"duplicate external realization")
    return rows,dict(index=index,external=identities,**info)


def compare(records, first, a, b, archived):
    n = len(records)
    idx = np.random.default_rng(first).integers(0,n,size=(4000 if n==32 else 20000,n))
    def cols(mode, col):
        return np.array([[r[col] for r in estate if r["mode"]==mode] for estate in records])
    x,y = [cols(m,"total") for m in (a,b)]
    base,new = x.sum(1),y.sum(1)
    requests = cols(a,"requests")
    np.testing.assert_array_equal(requests,cols(b,"requests"))
    s,t = [cols(m,"backlog") for m in (a,b)]
    u,v = [cols(m,"elapsed_physical")-7200 for m in (a,b)]
    high = (s>10000)|(t>10000)
    stable = ~high & (u<=900)&(v<=900)
    strict = np.maximum(s,t)<=20
    effect = base-new
    total = float(effect.sum())
    def interval(z):
        return np.quantile(z,[.025,.975]).tolist()
    def subset(mask):
        left,right = (np.where(mask,c,0.).sum(1) for c in (x,y))
        counts = int(requests[mask].sum())
        net = float((left-right).sum())
        item = dict(n=int(mask.sum()),requests=counts,wins=int((x[mask]>y[mask]).sum()),
                    net_share=net/total if total else None,seconds_per_all_request=net/int(requests.sum()))
        if counts:
            l,r = left[idx].sum(1),right[idx].sum(1)
            keep = l>0.
            item.update(gain=float(1-right.sum()/left.sum()),base_delay=left.sum()/counts,new_delay=right.sum()/counts,
                        ci95=interval(1-r[keep]/l[keep]),empty_bootstrap=int((~keep).sum()))
        return item
    def risk(p,q):
        diff = q.astype(int)-p.astype(int)
        return dict(before=int(p.sum()),after=int(q.sum()),new=int((q&~p).sum()),removed=int((p&~q).sum()),
                    systems_before=int(p.any(1).sum()),systems_after=int(q.any(1).sum()),
                    delta=float(diff.mean()),ci95=interval(diff[idx].mean((1,2))))
    left = 1-(new.sum()-new)/(base.sum()-base)
    gain = float(1-new.sum()/base.sum())
    ci = interval(1-new[idx].sum(1)/base[idx].sum(1))
    wins = int((base>new).sum())
    order = np.argsort(-effect)
    omit = [dict(index=first+j,point_gain=float(left[j]),saved_s_per_request=float(effect[j]/requests.sum()))
            for j in range(n)]
    detail = dict(gain=gain,ci95=ci,system_wins=wins,system_ties=int((base==new).sum()),
                  base_delay=base.sum()/requests.sum(),new_delay=new.sum()/requests.sum(),
                  requests=int(requests.sum()),severe=risk(s>10000,t>10000),
                  unstable=risk((s>10000)|(u>900),(t>10000)|(v>900)),
                  any_severe=subset(high),neither_severe=subset(~high),both_stable=subset(stable),
                  both_le20=subset(strict),base_only_severe=subset((s>10000)&(t<=10000)),
                  new_only_severe=subset((t>10000)&(s<=10000)),both_severe=subset((s>10000)&(t>10000)),
                  any_unstable=subset(~stable),leave_one_min=omit[left.argmin()],leave_one_max=omit[left.argmax()],
                  leave_one_nonpositive=int((left<=0).sum()),leave_one=omit,
                  top=[omit[j] for j in order[:5]],worst=[omit[j] for j in order[-5:][::-1]],
                  gross_positive_s=float(effect[effect>0].sum()/requests.sum()),
                  gross_negative_s=float(effect[effect<0].sum()/requests.sum()),
                  top_net_share={str(k):float(effect[order[:k]].sum()/total) if total else None for k in (1,3,5)},
                  wins_per_system=np.bincount((x>y).sum(1),minlength=5).tolist(),
                  gain_by_trial_arm=(1-y.sum(0)/x.sum(0)).tolist())
    if archived is not None:
        tag = archived["paired"][a+"_"+b]
        np.testing.assert_allclose([gain,*ci,wins,detail["system_ties"]],
                                   [tag["gain"],*tag["ci95"],tag["wins"],tag["ties"]],rtol=1e-13)
        for name,m in (("strict","both_le20"),("stable","both_stable")):
            for k in ("gain","wins","n"):
                np.testing.assert_allclose(detail[m][k],tag[name][k],rtol=1e-13)
        for mode in (a,b):
            s0 = archived["groups"][mode]
            cost,req = cols(mode,"total"),cols(mode,"requests")
            backlog = cols(mode,"backlog")
            np.testing.assert_allclose([s0[k] for k in ("cases","requests","delay","median","copies","severe",
                                       "over_cpu","peak","drain_s","replay","underflow")],
                 [4*n,req.sum(),cost.sum()/req.sum(),np.median(cost.sum(1)/req.sum(1)),cols(mode,"copies").mean(),
                  (backlog>10000).sum(),(cols(mode,"cpu_ratio")>1).sum(),backlog.max(),
                  cols(mode,"elapsed_physical").max()-7200,cols(mode,"error").max(),cols(mode,"underflow").sum()],
                 rtol=1.e-13)
            np.testing.assert_allclose((cols(mode,"cpu_wire_radio")*req[:,:,None]).sum((0,1))/req.sum(),
                                       s0["cpu_wire_radio"],rtol=1.e-13)
    return detail


@torch.no_grad()
def main():
    require(not OUT.exists(),"output exists")
    start = time.perf_counter()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    params = verify_sources()
    summary = read(BASE/"summary.json")
    data,sites = [],[]
    for j in range(N):
        rows,info = audit(FIRST+j,*params)
        data.append(rows)
        sites.append(info)
        if (j+1)%8==0:
            print(j+1,"estates",round(time.perf_counter()-start,3),flush=True)
    report = {}
    for panel,l,r in (("first",0,32),("second",32,64),("combined",0,64)):
        source = None if panel=="combined" else summary["panels"][l//32]
        report[panel] = {MODES[i]+"_"+MODES[j]:compare(data[l:r],FIRST+l,MODES[i],MODES[j],source)
                         for i,j in PAIRS}
    report["observations"] = {k:dict(zip(("min","median","max"),np.quantile([s[k] for s in sites],[0,.5,1]).tolist()))
                              for k in ("max_mean_error","volume_relative_rms","max_total_gap","cv_aggregate","cv_composition")}
    report.update(estates=N,unique_trials=2*N,unique_cold_requests=sum(t[1] for s in sites for t in s["external"]),
                  static_policy_replays=N*12,training_systems=len(params[-1]),
                  historical_systems_used=len({i for s in sites for i in s["scenario_ids"]}),
                  script_sha256=digest(Path(__file__).read_bytes()),seconds=time.perf_counter()-start,
                  notes=[
        "Positive gain = 1 - later/earlier by all requests. Each site has two tapes crossed with two actor seeds.",
        "Four records per arm are not independent. Resample whole sites, 4000 panel draws or 20000 pooled draws.",
        "Intervals condition on the H5 checkpoint and training history. One 32-vector draw per site. No alternate-draw variance estimate.",
        "Strict, stable and failure partitions condition on outcomes. Signed net shares can be negative or exceed one.",
        "Leave-one-out is a diagnostic. No system excluded from the primary results. Combined results are supplementary.",
        "The point forecast per business is unchanged. Aggregate and composition do not generally preserve each sampled total.",
        "Frozen inference reads only the static estate, initial supply and empty history. No physical event simulation or training.",
        "Archived histories and stream hashes agree across arms. No regeneration of per-arrival timestamps."])
    OUT.mkdir()
    for name,content in (("report",report),("sites",sites),("sources",INPUTS)):
        with (OUT/(name+".json")).open("x",encoding="utf8") as f:
            json.dump(content,f,allow_nan=False,indent=2)
    print(OUT,report["seconds"])


if __name__=="__main__":
    main()
