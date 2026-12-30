"""Frozen H7 group mass intervention. See OBLIGATION.md."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from simulation.catalog192 import provision, draw, key, M
from simulation.world192 import OUT, STEP, World
from training import agent192 as agent
from training.admission192 import Opening, frozen
from training.ensemble192 import integrate
from training.mixture192 import Mixture
from training.session192 import sensor
from training.management192 import config
from training.persistlogin192 import digest
from training.run192 import start, write
from training.calibration192 import LABELS
from training.bracket192 import policy
from training.stall192 import WINDOWS, schedule, identify
from research.REBUILD192.paired_runs import require

PANEL = tuple(range(19648000, 19648024))
FIXED = {"ext_full_1":(1000,"4be12f2cee25ca9a547b69a5d6a5081cd077efb8543d64ff40643acc4b29d6fe"),
         "h7_login":LABELS["h7_login"][::2]}


def obligation(logits, mask, x):
    """Preserve every within-group odds ratio and all legal continuations."""
    new = logits.copy()
    n = x.shape[1]
    first = (mask[:-1].reshape(x.shape) & ~x.any(1, keepdims=True)).ravel()
    size = int(first.sum())
    if mask[-1] != (size == 0):
        raise ValueError("unexpected support")
    if size:
        values = new[:-1][first]
        shift = values-values.max()
        new[:-1][first] = shift - np.log(np.exp(shift).sum()) + new[-1] + np.log(size/n)
    return new


def logits_at_prefix(raw, mask, ids, n):
    rows = raw[:,:-1].reshape(-1,M,n)
    entered = ids.new_zeros((len(ids),M))
    entered[1:].scatter_(1,(ids[:-1]//n).unsqueeze(1),1)
    first = ((entered.cumsum(0)==0)[:,:,None] & mask[:,:-1].reshape_as(rows)).flatten(1)
    k = first.sum(1,keepdim=True)
    if not torch.equal(k[:,0]==0,mask[:,-1]):
        raise ValueError("inconsistent prefix")
    src = raw[:,:-1]
    allowed = src.masked_fill(~first,-torch.inf)
    # Fully covered states bypass the U normalizer, including in the backward pass.
    normal = torch.logsumexp(allowed.masked_fill(k==0,0.),dim=1,keepdim=True)
    within = src-normal + raw[:,-1:] + torch.log(k.clamp_min(1).to(raw.dtype)/n)
    new = torch.where(first,within,src)
    return torch.cat((new,raw[:,-1:]),1).masked_fill(~mask,-torch.inf)


class Trace(agent.Trace):
    def replay(self, net):
        b,c = net(self.z)
        h = torch.from_numpy(self.dynamic)
        raw = b+(h*c).sum(-1)
        chosen = torch.from_numpy(self.ids)
        lp = logits_at_prefix(raw,torch.from_numpy(self.mask),chosen,self.x.shape[1]).log_softmax(-1)
        return lp.gather(1,chosen[:,None])[:,0],lp

@torch.no_grad()
def draw_trace(w,actor,response,rates,rng,market=None):
    s=w.s
    n=s.n
    size=M*n
    z=agent.features(w,rates)
    b,c=(y.numpy() for y in actor(z))
    rates=np.ascontiguousarray(rates,dtype='d')
    mix=None
    if market is not None:
        if w.t:
            raise ValueError('opening data after first step')
        np.testing.assert_allclose(market.mean(0),rates.sum(0),rtol=1.e-12,atol=1.e-13)
        mix=Mixture(s.work,w.caps[w.t,:n],response.table[0],market)
    lib=agent._flow()
    flow=lib.e192_flow(n,s.edges,*map(agent.ptr,(s.route,s.dst,s.entry,s.work,s.mb,w.caps[w.t],rates,response.table)))
    if not flow:
        raise agent.native_error()
    prev=-1
    ids,lp,masks,dyn=[],[],[],[]
    x=np.zeros((M,n),np.uint8)
    load=np.zeros(n+s.edges)
    lost=0
    span=0.
    try:
        with agent.Prefix(s,w.pins) as prefix:
            for _ in range(size+1):
                mask=prefix.choices(prev).astype(bool)
                raw=np.zeros((size+1,5),dtype='d')
                if lib.e192_next(flow,prev,agent.ptr(mask),agent.ptr(raw),agent.ptr(load)):
                    raise agent.native_error()
                if mix is not None and mask[:-1].any():
                    allow=mask[:-1]
                    cpu=mix.delta().ravel()[allow]
                    if len(market)==1:
                        np.testing.assert_allclose(cpu,np.sinh(raw[:-1,3][allow])/40,
                                                   rtol=2.e-11,atol=2.e-12)
                    else:
                        raw[:-1,3][allow]=np.arcsinh(40*cpu)
                d=agent.contextual(raw,mask,n)
                scores=obligation(b+np.einsum("ij,ij->i",d,c),mask,x)
                scores[~mask]=-np.inf
                shifted=scores-scores.max()
                valid=shifted[mask]
                if not len(valid) or not np.isfinite(valid).all():
                    raise ArithmeticError('nonfinite scores')
                span=max(span,-float(valid.min()))
                vanish=int((np.exp(valid)==0).sum())
                lost+=vanish
                normal=np.logaddexp.reduce(valid) if vanish else np.log(np.exp(shifted).sum())
                j=int(np.argmax(scores+agent.race(rng,len(scores))))
                if not mask[j]:
                    raise ValueError('invalid action')
                ids.append(j)
                masks.append(mask)
                dyn.append(d)
                lp.append(shifted[j]-normal)
                if j==size:
                    break
                x.flat[j]=1
                if mix is not None:
                    mix.add(*divmod(j,n))
                prev=j
    finally:
        lib.e192_finish(flow)
    if ids[-1]!=size:
        raise ValueError('stop missing')
    w.check(x)
    if mix is not None:
        np.testing.assert_allclose(mix.load.mean(0),load[:n],rtol=1.e-12,atol=1.e-13)
    return Trace(z,np.stack(masks),np.stack(dyn),np.asarray(ids),np.asarray(lp),x,load,False,lost,span)


@torch.no_grad()
def episode(s, tape, model, seed, arm, fork):
    actor,base,resp,counts,beta = model
    fore = Opening(base,sensor(s),beta)
    scores = []
    error = 0.
    with World(s,STEP*12,tape=tape,management=config(s,100.)) as w:
        for t in range(12):
            rate = agent.estimate(fore,w.history[:w.t]).double().numpy()
            rng = np.random.default_rng(key(s.split,s.index,("actor",seed,arm,t)))
            market = integrate(s.split,s.index,counts,rate.sum(0))[0] if not t else None
            if t>=fork:
                tr = draw_trace(w,actor,resp,rate,rng,market)
            elif t:
                tr = agent.sample(w,actor,resp,rate,rng)
            else:
                tr,_ = policy(w,actor,resp,rate,rng,market)
            selected,lp = tr.replay(actor)
            dev = float(np.max(np.abs(selected.numpy()-tr.logp)))
            require(dev<=1.e-7 and torch.isfinite(lp[tr.mask]).all().item()
                    and torch.isneginf(lp[~tr.mask]).all().item(),"action log probability")
            error = max(error,dev)
            w.advance(tr.x)
            np.testing.assert_array_equal(w.previous,tr.x)
            scores.append((tr.ids,tr.logp,tr.x,rate,tr.mask[-1].sum()==1,tr.underflow))
            del tr
        row = w.summary()
        ids,prob,x,rates,forced,lost = zip(*scores)
        row.update(index=s.index,arm=arm,steps=12,seed=seed,split=s.split,
                   copies=float(np.stack(x).sum()/12),forced=int(sum(forced)),
                   lost=int(sum(lost)),error=error)
        z = dict(history=w.history,frames=w.out,exposure=np.asarray(w.exposure),
                 hist=w.hist,pulls=np.asarray(w.pulls),paths=np.concatenate(ids),logp=np.concatenate(prob),
                 x=np.stack(x),count=np.array(list(map(len,ids))),rates=np.stack(rates),
                 resources=w.resources_sum,pairs=w.pairs_sum)
        require(z["history"].sum()==row["requests"]==z["hist"].sum(),"count")
        np.testing.assert_allclose(z["exposure"].sum(),row["total"],rtol=2.e-8)
        return row,z


def read_archive(name,u,r):
    src = OUT/name/f"e{u:05d}_{r['index']}_{r['arm']}.npz"
    with np.load(src,allow_pickle=False) as f:
        return r, {k:f[k] for k in ("history","frames","exposure","x","count","logp","paths","rates","hist")}


def before_hit(row,z,n):
    peak = z["frames"][:,4].reshape(12,STEP).max(1)
    flagged = peak>10000
    flagged[-1] |= row["elapsed_physical"]>87300
    wire = cpu = False
    if flagged.any():
        main = int(z["exposure"][int(flagged.argmax())].argmax())
        wire = n<=main<len(z["exposure"][0])-33
        cpu = main<n
    return dict(failed=bool(flagged.any()),wire_onset=wire,cpu_onset=cpu,peak=peak)


def compare(s, tape, model, seed, arm, first, where, key_id, old=None):
    a,y = old if old is not None else episode(s,tape,model,seed,arm,12)
    b,z = episode(s,tape,model,seed,arm,first)
    require(a["hash"]==b["hash"] and a["requests"]==b["requests"] and a["index"]==b["index"],"stream")
    np.testing.assert_array_equal(y["history"],z["history"])
    np.testing.assert_array_equal(y["rates"],z["rates"])
    m = int(y["count"][:first].sum())
    for k,n in (("x",first),("count",first),("paths",m),("logp",m),
                ("exposure",first),("frames",STEP*first)):
        np.testing.assert_array_equal(y[k][:n],z[k][:n])
    trial = []
    for mode,r,arr in (("original",a,y),("group",b,z)):
        path = where/f"{key_id}_{mode}.npz"
        np.savez_compressed(path,**arr)
        trial.append(dict(row=r,at=identify(s,arr,first),sha=digest(path),
                          **before_hit(r,arr,s.n)))
    write(where/f"{key_id}.json",trial)
    return trial


def overall(pairs):
    def collect(field):
        return np.array([[i["row"][field] for i in pair] for pair in pairs])
    def totals(field):
        return np.array([[i[field] for i in pair] for pair in pairs],int).sum(0)
    requests = collect("requests").sum(0)
    delay = collect("total").sum(0)/requests
    failed = totals("failed")
    return dict(arms=len(pairs),requests=requests,delay=delay,severe=(collect("backlog")>10000).sum(0),
        median=np.median(collect("delay"),0), peak=collect("backlog").max(0),
        long=(collect("elapsed_physical")>87300).sum(0),failures=failed,
        cpu=totals("cpu_onset"),wire=totals("wire_onset"),copies=collect("copies").mean(0),
        median_system_p99=np.median(collect("p99"),0),wins=int((collect("delay")[:,1]<collect("delay")[:,0]).sum()),
        new_incidents=sum(b["failed"] and not a["failed"] for a,b in pairs),
        anomalous_step_relieved=sum(a["at"]["peak"]>10000>=b["at"]["peak"] for a,b in pairs),
        component=(collect("cpu_wire_radio")*collect("requests")[:,:,None]).sum(0)/requests[:,None])


def unselected(group):
    require(len(group)==len(PANEL) and tuple(a["row"]["index"] for a,b in group)==PANEL,"incomplete panel")
    q = overall(group)
    cost = np.array([[x["row"]["total"]for x in pair] for pair in group])
    sample = np.random.default_rng(19299817).integers(len(group),size=(10000,len(group)))
    d = cost[sample].sum(1)
    q.update(ci=np.quantile(1.-d[:,1]/d[:,0],[.025,.975]),pass_panel=bool(
        not q["new_incidents"] and all(q[k][1]<=q[k][0] for k in ("severe","long","cpu","wire"))
        and all(q[k][1]<=1.02*q[k][0] for k in ("delay","median"))))
    return q


def main(argv):
    cli = argparse.ArgumentParser(allow_abbrev=False)
    cli.add_argument("--run",required=True)
    args = cli.parse_args(argv)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    out = start(args)
    meta = json.loads((out/"run.json").read_bytes())
    write(out/"design.json",dict(models=FIXED,panel=PANEL,windows=WINDOWS,
          protocol=digest(Path("research/REBUILD192/OBLIGATION.md"))))
    tick = time.perf_counter()
    results = {}
    for name,(n,stamp) in FIXED.items():
        src = OUT/name/"run.json"
        orig = json.loads(src.read_bytes())
        require(digest(src)==LABELS[name][1] and orig["dll"]==meta["dll"] and
                all(meta["hashes"].get(k)==v for k,v in orig["hashes"].items()),"source")
        cases = []
        for u,(rows,onsets) in schedule(name).items():
            model,tag = frozen(name,u-1)
            for j,k in onsets.items():
                r = rows[j]
                s = provision(draw("fit",r["index"]))
                tape = s.exogenous(12*STEP)
                cases.append(compare(s,tape,model,r["seed"],r["arm"],k,out,
                    f"{name}_{u}_{j}_{k}",read_archive(name,u,r)))
            print(name,u,len(cases),round(time.perf_counter()-tick,2),flush=True)
        def last(pair):
            a = pair[0]["at"]
            return a["matched"] and a["opening_position"]==a["copies"]-1
        instances = [p for p in cases if last(p)]
        remainder = [p for p in cases if not last(p)]
        require(len(instances) and len(remainder) and (name!="ext_full_1" or len(instances)==6),"full origin")
        cases_stats = dict(all=overall(cases),last=overall(instances),others=overall(remainder))
        write(out/f"{name}_cases.json",cases_stats)
        model,tag = frozen(name,n)
        require(tag==stamp,"not the selected weights")
        unseen = []
        for ix in PANEL:
            s = provision(draw("audit",ix))
            unseen.append(compare(s,s.exogenous(12*STEP),model,key("audit",ix,"eval"),0,0,out,f"{name}_{ix}"))
        results[name] = dict(**cases_stats,unselected=unselected(unseen))
        write(out/f"{name}_panel.json",results[name])
    last = results["ext_full_1"]["last"]
    passes = bool(last["anomalous_step_relieved"]>=5 and last["failures"]<=2 and
                  all(r["unselected"]["pass_panel"] and r["all"]["delay"][1]<r["all"]["delay"][0]
                      for r in results.values()))
    write(out/"summary.json",dict(wall=time.perf_counter()-tick,results=results,candidate=passes))
