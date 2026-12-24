"""Frozen measured input checks. All diagnostic state is discarded on exit."""
from contextlib import closing
from copy import deepcopy
from dataclasses import replace
import json
import math
from time import perf_counter as now

import numpy as np
import psutil
import torch

from agents.deployment.decision168 import Decision
from agents.deployment.value169 import Critic, features, values, value_loss
from training.credit169 import Window, history, replay, performance, losses, vector, batch
from training.live168 import Session, digest
from training.physical169 import Scale, observed, auxiliary, combine, denominators
from training.verify168 import emit
from oracle169 import compare, error


def reject(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("bad record accepted")


def controls():
    z = torch.zeros(3)
    r = torch.tensor([3.,4.,0.])
    for name,g,a,on,k in (("above",r,r,True,.1),("below",r,r*.01,True,1.),
                          ("off",r,r,False,0.),("zero_R",z,r,True,0.),("zero_A",r,z,True,0.)):
        result,stats = combine(g,a,on)
        compare(result,g+k*a)
        assert abs(stats["factor"]-k)<1e-14
        emit("CAP",case=name,**stats)
    p = torch.ones(22,32,2,4,requires_grad=True)
    empty = dict(y=np.full((22,32,4),np.nan),mask=np.zeros((22,32,2,4),bool))
    base = Scale()
    assert auxiliary(p,empty,base)[0] is None and not denominators([empty]).any()
    label = deepcopy(empty)
    label["mask"][:,:,0,0] = True
    label["y"][:,:,0] = 0.
    label["y"][0,0,0] = 1e-13
    label["mask"][:,:,0,1] = True
    label["y"][:,:,1] = .25
    past = base.after([label])
    assert past.count==(704,32,0,0) and past.units()==(1.,)*4
    copy = Scale.restore(json.loads(json.dumps(past.state())))
    reject(lambda:Scale.restore(dict(past.state(),schema=0)))
    future = deepcopy(label)
    future["y"][:,:,0] += 1e6
    a = auxiliary(p,label,past)[0]
    after = past.after([future])
    assert past==copy and after!=past and torch.equal(a,auxiliary(p,label,copy)[0])
    assert torch.isfinite(a) and torch.isfinite(torch.autograd.grad(a,p)[0]).all()
    emit("MISSING",skip=1,unit=past.units(),valid=past.count,version=past.version)
    # Invalid history/zero Y have different flag values even with all-zero counts.
    return base


def oracle_label(sample,scale,counts,pred):
    label = sample.label
    d,dt = label["delta"],label["exposure"]
    x = sample.decision["x"]
    a = np.arange(22)[:,None]
    j = np.arange(32)[None,:]
    wire = d["wire"]
    actual = [(d["finish"]+d["live"]-d["radio"])/dt,
              np.broadcast_to(d["shared"][:32]/dt,x.shape),
              np.divide(d["shared_wire"],wire,out=np.zeros_like(wire),where=wire>0),d["live"]/dt]
    forecast = pred.detach().numpy()[a,j,x]
    expect = np.zeros(4)
    for k in range(4):
        valid = wire>0 if k==2 else np.ones(x.shape,dtype=bool)
        np.testing.assert_array_equal(label["mask"][a,j,x,k],valid)
        np.testing.assert_allclose(actual[k][valid],label["y"][...,k][valid],atol=1e-10,rtol=1e-10)
        if valid.any():
            diff = forecast[...,k][valid]-(actual[k][valid]-scale.mean[k])/scale.units()[k]
            expect[k] = math.fsum(float(v)**2 for v in diff)/int(counts[k])
    return torch.tensor(expect)


def check_stats(old,labels):
    assert old.version==0
    new = old.after(labels)
    for k in range(4):
        samples = []
        for label in labels:
            m = label["mask"][...,k].any(2)
            y = label["y"][...,k]
            samples.append(y[0,m.any(0)] if k==1 else y[m])
        v = np.concatenate(samples)
        assert v.size==new.count[k]
        if v.size:
            np.testing.assert_allclose([new.mean[k],new.units()[k]],
                [v.mean(),v.std() if v.std()>=1e-8 else 1.],atol=1e-10,rtol=1e-10)
    assert Scale.restore(json.loads(json.dumps(new.state())))==new
    emit("SCALE",version=new.version,mean=new.mean,sd=new.units(),count=new.count)
    return new


def check_targets(w,s):
    assert not w.target.requires_grad
    tail = w.bootstrap
    terminal = w.samples[-1].row["terminal"]
    assert (tail is None)==terminal
    base = [0.,0.] if terminal else tail.tolist()
    expected = []
    for i,t in enumerate(w.samples):
        suffix = w.samples[i:]
        expected.append([math.fsum(r.row[k] for r in suffix)+base[j] for j,k in enumerate(("c","f"))])
    truth = torch.tensor(expected)
    err = compare(w.target,truth)
    worst = np.zeros(3)
    for lam in (0.,1.,3.25):
        ret = -w.target[:,0]-lam*w.target[:,1]
        independent = torch.tensor([math.fsum(-u.row["c"]-lam*u.row["f"] for u in w.samples[i:])
                                    -base[0]-lam*base[1] for i in range(len(expected))])
        worst = np.maximum(worst,compare(ret,independent))
        if w.full:
            worst = np.maximum(worst,compare(ret,torch.tensor(s.book.returns(lam))))
    emit("TARGET",full=w.full,first=w.first+1,version=w.scale.version,terminal=terminal,
         bootstrap=None if tail is None else base,labels=w.target.tolist(),tail_calls=len(w.tails),
         error=err,returns=worst.tolist(),seal=w.seal)


def inspect_row(w,i,r,counts):
    t = w.samples[i]
    true = oracle_label(t,w.scale,counts,r["prediction"])
    channels = torch.stack([v if v is not None else torch.tensor(0.) for v in r["channels"]])
    channel_error = compare(channels,true)
    mse_error = compare(r["aux"],true.sum()/int((counts>0).sum()))
    logits = r["raw"].detach().numpy()
    c,f = w.target[i].tolist()
    bce = np.logaddexp(0.,logits[:,1])-logits[:,1]*f
    expected = np.column_stack((((logits[:,0]-c)/30)**2,bce))
    value_error = compare(r["parts"],torch.tensor(expected))
    v = values(r["raw"])
    assert v.shape==(2,2) and (v[:,0]>=0).all() and ((v[:,1]>=0)&(v[:,1]<=1)).all()
    assert not r["adv"].requires_grad and not r["old"].requires_grad
    compare(v.detach(),r["old"])
    u = v.detach().numpy()
    adv = torch.tensor([-c-w.lam*f+a+w.lam*b for a,b in u])
    compare(adv,r["adv"])
    compare(r["main"],-torch.dot(adv,r["record"].logs[1:].detach()))
    emit("ROW",task=t.row["task"],gs=t.row["gs"],full=w.full,action=t.row["action"],
         c=t.row["c"],f=t.row["f"],exposure=t.label["exposure"],counts=denominators([t.label]).tolist(),
         logs=r["record"].logs.tolist(),Y=digest(r["y"]),replay_error=0,
         channel=channels.detach().tolist(),values=u.tolist(),advantage=adv.tolist(),
         terms=r["parts"].detach().tolist(),channel_error=channel_error,mse=mse_error,value_error=value_error)

def probes(lib,s,w,c,i):
    p = s.policy
    t = w.samples[i]
    counts = denominators(u.label for u in w.samples)
    ps,cs = tuple(p.parameters()),tuple(c.parameters())
    positions = []
    hooks = [m.register_forward_pre_hook(lambda _,args:positions.append(args[0]))
             for m in p.actor.layers]
    start = now()
    try:
        r = losses(w,i,c,counts,True)
    finally:
        for h in hooks:
            h.remove()
    elapsed = now()-start
    h,sc,y,x = r["h"],r["sc"],r["y"],r["record"].x
    for k in ("version","catalog","prediction","gamma"):
        fake = dict(t.decision)
        fake[k] = "invalid" if isinstance(fake[k],str) else fake[k]+.1
        reject(lambda:replay(p,fake))
    reject(lambda:replace(t,row=dict(t.row,c=-1.)).verify())
    assert not any(v.requires_grad for v in features(h,sc))
    assert not set(map(id,ps)).intersection(map(id,cs))
    for loss in (r["main"],r["aux"]):
        assert all(g is None for g in torch.autograd.grad(loss,cs,allow_unused=True,retain_graph=True))
    assert all(g is None for g in torch.autograd.grad(r["critic"],ps,allow_unused=True,retain_graph=True))
    assert not any(v.grad is not None for v in (*ps,*cs))
    pred = r["prediction"]
    direct = torch.autograd.grad(r["aux"],pred,retain_graph=True)[0]
    mask = torch.as_tensor(t.label["mask"])
    assert torch.isfinite(direct).all() and not direct[~mask].count_nonzero() and direct[mask].norm()>0
    impossible = ~p.actor.feasible
    assert not mask[impossible][:,1].any() and not direct[impossible][:,1].count_nonzero()
    assert not mask[...,2].all(2).any() and (~mask[...,2].any(2)).any()
    emit("MASK",invalid_nonzero=int(direct[~mask].count_nonzero()),impossible=int(impossible.sum()),
         no_wire=int((~mask[...,2].any(2)).sum()),valid_norm=float(direct[mask].norm()))
    # Permute equal-cost stage rows. Neither policy execution nor labels use this diagnostic.
    altered = x.clone()
    for group in p.actor.groups:
        altered[group] = x[list(reversed(group))]
    assert not torch.equal(altered,x)
    alt_y = torch.stack([altered[group].sum(0) for group in p.actor.groups])
    assert torch.equal(alt_y,y)
    before = features(h,sc)
    flags = []
    hook = c.node.register_forward_pre_hook(lambda _,a:flags.append(float(a[0][:,-1].mean())))
    with torch.no_grad():
        start = now()
        pair = torch.stack((c(before),c(before,y)))
        value_time = now()-start
        hook.remove()
        assert flags==[0.,1.]
        assert torch.equal(pair[0],c(before)) and torch.equal(pair[1],c(before,alt_y))
        # The only accepted arguments are detached history and optional counts.
        for forbidden in ({"B":altered},{"z":1},{"outcome":-1}):
            try:
                c(before,y,**forbidden)
            except TypeError:
                continue
            raise AssertionError("critic accepted an outcome or identity")
        delta = float((pair[1]-c(before,y.roll(1,1))).abs().max())
        assert delta>1e-12
    emit("CONDITION",y_shape=list(y.shape),different_B=int((x!=altered).sum()),flags=flags,
         same_Y_error=0,location_change=delta,critic_seconds=value_time,losses_forward=elapsed)
    probes = dict(rates=h.rates,cpu=h.split,risk=h.risk_bins,links=h.links)
    for j,v in enumerate(positions):
        probes[f"H{j}"] = v
    for j,layer in enumerate(p.actor.layers):
        probes[f"round{j+1}"] = layer.qkv.weight
        probes[f"path{j+1}"] = layer.path.weight
        probes[f"chain{j+1}"] = layer.flow.weight
    probes.update(time_map=p.actor.time_map.weight,physical=p.actor.physical168.weight,
                  prediction=p.actor.predict[2].weight,fusion=p.actor.fuse.weight,
                  gate=sc.gate,resource=sc.psi,position=sc.a,identity=r["record"].phi)
    directions = {}
    for k in ("main","aux","critic"):
        terms = ps if k!="critic" else cs
        start = now()
        directions[k] = vector(r[k],terms,True)
        elapsed = now()-start
        assert torch.isfinite(directions[k]).all() and directions[k].norm()>0
        report = {}
        if k!="critic":
            gradients = torch.autograd.grad(r[k],tuple(probes.values()),allow_unused=True,retain_graph=True)
            for (name,v),g in zip(probes.items(),gradients):
                if g is None:
                    assert k=="aux" and name in ("fusion","gate","resource","position","identity")
                    report[name] = None
                else:
                    assert torch.isfinite(g).all()
                    val = g.norm(dim=-1) if name.startswith("H") else g
                    report[name] = [float(g.norm()),int(val.count_nonzero()),val.numel()]
        emit("GRADIENT",loss=k,norm=float(directions[k].norm()),seconds=elapsed,modules=report)
    logs = r["record"].logs
    gx,gy,gb = [vector(v,ps,True) for v in logs]
    score = compare(gy+gb,gx,2e-9,2e-9,True)
    sign = compare(-directions["main"],gy*r["adv"][0]+gb*r["adv"][1],2e-9,2e-9,True)
    emit("SCORE",add=score,sign=sign,posterior_delta=float((r["record"].xi-r["record"].gamma).abs().max()))
    finite_difference(lib,s,c,w,t,r,counts,directions,i)


@torch.no_grad()
def finite_difference(lib,s,c,w,t,r,counts,directions,i):
    other = Decision(lib,s.initial,s.config["model"])
    vc = deepcopy(c)
    generator = torch.Generator().manual_seed(16903)
    def perturb(module):
        named = dict(module.named_parameters())
        direction = torch.randn(sum(v.numel() for v in named.values()),generator=generator)
        direction /= direction.norm()
        chunks = direction.split([v.numel() for v in named.values()])
        def at(offset):
            return {name:v.detach().clone()+offset*d.reshape_as(v)
                    for (name,v),d in zip(named.items(),chunks)}
        return direction,at
    da,actor_at = perturb(s.policy)
    dc,critic_at = perturb(c)
    fixed = features(r["h"],r["sc"])
    def evaluate(e):
        other.load_state_dict(actor_at(e))
        vc.load_state_dict(critic_at(e))
        sc = other.encode(r["h"])
        rec = other.score(sc,action=r["record"].x)
        aux = auxiliary(sc.forecast[...,:8].reshape(22,32,2,4),t.label,w.scale,counts)[0]
        raw = torch.stack((vc(fixed),vc(fixed,r["y"])))
        critic = value_loss(raw,w.target[i]).sum(1).mean()
        # Subtract a constant before reducing to limit subtraction error.
        return torch.stack((performance(rec.logs-r["record"].logs,r["adv"]),aux,critic))
    ref = torch.stack([directions[k]@(dc if k=="critic" else da) for k in ("main","aux","critic")])
    step = 1e-4
    fd = (evaluate(step)-evaluate(-step))/(2*step)
    emit("FD",analytic=ref.tolist(),central=fd.tolist(),error=error(fd,ref),
         absolute=(fd-ref).abs().tolist(),relative=((fd-ref).abs()/ref.abs().clamp_min(1e-15)).tolist())
    compare(fd,ref,2e-8,2e-5)
    assert error(fd,ref)[2]<2e-5

def evaluate(w,c,mode):
    start = now()
    out = batch([w],c,1,inspect=inspect_row)
    elapsed = now()-start
    g,a = out["performance_ascent"],out["auxiliary_ascent"]
    v = out["critic_descent_gradient"]
    norm = np.linalg.norm
    alpha = min(1.,norm(g.numpy())/(10*norm(a.numpy()))) if g.norm() and a.norm() else 0.
    limited_error = compare(out["actor_ascent"],torch.tensor(g.numpy()+alpha*a.numpy()))
    assert out["stats"]["limited"]<=out["stats"]["main"]*.1+1e-12
    assert out["budget"]==(1 if w.full else 8)
    mem = psutil.Process().memory_info()
    emit("BATCH",mode=mode,count=len(w.samples),first=w.first+1,stats=out["stats"],
         loss=out["loss"],budget=out["budget"],valid=out["counts"],skipped=out["skipped"],
         critic_gradient=float(v.norm()),limit_error=limited_error,seconds=elapsed,
         current_MiB=mem.rss/2**20,process_peak_MiB=mem.peak_wset/2**20)


def verify(dll,lib,cfg,folder):
    base = controls()
    torch.manual_seed(169000+cfg["scene"])
    c = Critic().eval()
    with closing(Session(dll,lib,cfg)) as s:
        pair = [s.policy.fingerprint(),digest(c.state_dict())]
        emit("INIT",actor=pair[0],critic=pair[1],catalog=s.policy.catalog_id,
             critic_parameters=sum(p.numel() for p in c.parameters()),
             scene=cfg["scene"],stream=cfg["stream"],arm=cfg["arm"],horizon=cfg["periods"])
        full = Window(s,c,base,1.,full=True)
        online = Window(s,c,base,1.,full=False)
        first = Window(s,c,base,1.,full=False)
        target_time = 0.
        while not s.b.stop:
            assert len(s.trace)<(14 if cfg["arm"] else 5),"engineering limit, no artificial terminal"
            item = s.step()
            full.record(s,item)
            online.record(s,item)
            if len(s.trace)==1:
                first.record(s,item)
                first.finish(s)
                check_targets(first,s)
                evaluate(first,c,"one")
            emit("PHYSICAL",gs=item["gs"],tail=item["tail"],end=s.b.report.time,
                 high=s.b.risk["high"],pending=s.b.report.pending,reason=s.b.risk["reason"],
                 done=s.b.report.done,elapsed=item["labels"]["exposure"],
                 forecast=item["decision"] is not None,action=item["action"],
                 settled=item["settlement"] is not None,area=s.b.risk["area"])
            if item["tail"]:
                assert item["decision"] is None and full.tails[-1][0]==full.samples[-1].row["action"]
            if online.pending:
                reject(lambda:online.finish(s))
            if item["bootstrap"] is not None:
                start = now()
                online.finish(s)
                target_time += now()-start
                check_targets(online,s)
                if not s.b.stop:
                    assert len(online.samples)==8 and online.bootstrap is not None
                    with torch.no_grad():
                        h,_,_ = s.inputs()
                        compare(online.bootstrap,values(c(features(h,s.policy.encode(h)))))
                evaluate(online,c,"online")
                if not s.b.stop:
                    scale = check_stats(base,[u.label for u in online.samples])
                    assert online.scale==base
                    online = Window(s,c,scale,1.,full=False)
        start = now()
        full.finish(s)
        target_time += now()-start
        check_targets(full,s)
        assert len(full.samples)==len(s.book.records)
        if cfg["arm"]:
            assert len(full.samples)==10 and full.tails and s.b.report.done and online.first==8
        else:
            assert s.b.risk["reason"] and s.book.terminal["f"]==1
        check_stats(base,[u.label for u in full.samples])
        evaluate(full,c,"complete")
        index = len(full.samples)-1
        start = now()
        replay(s.policy,full.samples[index].decision)
        seconds = now()-start
        probes(lib,s,full,c,index)
        after = [s.policy.fingerprint(),digest(c.state_dict())]
        assert after==pair and all(v.grad is None for v in (*c.parameters(),*s.policy.parameters()))
        emit("FINAL",actor=after[0],critic=after[1],actor_updates=0,critic_updates=0,
             cost=s.book.terminal["cost"],failure=s.book.terminal["f"],actions=len(full.samples),
             target_seconds=target_time,replay_seconds=seconds)
