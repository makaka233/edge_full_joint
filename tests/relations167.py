"""Paired structural diagnostics. No simulator calls or reward selection."""
import json
import time
import psutil
from dataclasses import replace
import numpy as np
import torch

from agents.deployment.policy165 import Policy
from agents.deployment.temporal167 import OrderedHistory, inputs
from live166_check import tag


def emit(label, **kv):
    print("METRIC",json.dumps(dict(label=label,**kv),allow_nan=False),flush=True)


def tensor(x):
    return torch.as_tensor(x).clone()


def read(path):
    with np.load(path) as f:
        h=OrderedHistory(**{k:tensor(f[k]) for k in OrderedHistory.__dataclass_fields__})
        return h,tensor(f["x"]),f["frame_before"],f["observation"]


def pair(kernel,seed,new):
    torch.manual_seed(seed)
    return Policy(kernel,ordered=new).eval()


def norm(x):
    return float(torch.linalg.vector_norm(x.detach().double()))


def edits(h, **changes):
    out={}
    for k,ops in changes.items():
        v=getattr(h,k).clone()
        for index,value in ops:
            v[index]=value
        out[k]=v
    return replace(h,**out)


def fixtures(h,net):
    # Counterfactual observation edits, NEVER installed in the environment.
    # Dyadic entries guarantee identical legacy floating point summaries.
    t=torch.arange(24)
    trend=(t[1:]>=12).double()*.5
    trend[11]=.25
    seq=torch.cat([torch.tensor([.25]),trend])
    rev=torch.cat([seq[:1],seq[1:].flip(0)])
    def history(*columns):
        return edits(h,rates=[((slice(None),a,k),x) for a,k,x in columns])
    c={}
    c["E1"]=(history((0,0,seq)),history((0,0,rev)))
    c["E2"]=(history((0,0,.75),(24,0,0)),history((0,0,0),(24,0,.75)))
    c["E3"]=(history((0,0,.75),(0,7,0)),history((0,0,0),(0,7,.75)))
    def move(a,b,flip):
        return [(a,0,rev if flip else seq),(b,0,seq if flip else rev)]
    c["E4"]=tuple(history(*move(0,24,i)) for i in (0,1))
    lo,hi=int(h.cpu.argmin()),int(h.cpu.argmax())
    assert lo!=hi
    cpu=edits(h,cpu=[(lo,h.cpu[hi]),(hi,h.cpu[lo])])
    c["E5"]=(h,cpu)
    # A checkerboard swap within a real resource class preserves every row
    # sum, every column count and the complete Y of the previous action.
    x=h.cells[:,:,5]
    swaps=[]
    for g in net.groups:
        for a in g:
            for b in g:
                pos=(x[a]>x[b]).nonzero()
                neg=(x[a]<x[b]).nonzero()
                if len(pos) and len(neg):
                    swaps.append((a,b,int(pos[0,0]),int(neg[0,0])))
    a,b,i,j=swaps[0]
    swap=edits(h,cells=[((s,n,5),1-x[s,n]) for s in (a,b) for n in (i,j)])
    for dim in (0,1):
        assert torch.equal(x.sum(dim),swap.cells[:,:,5].sum(dim))
    c["E6"]=(h,swap)
    assert torch.equal(net.stage[0,13:],net.stage[9,13:])
    assert not torch.equal(h.demand[0],h.demand[9])
    c["E7"]=(h,edits(h,demand=[(0,h.demand[9]),(9,h.demand[0])]))
    # Direct link on an actual chain path versus an equally rated distant link.
    u=int(x[0].nonzero()[0,0])
    v=next(int(y) for y in x[1].nonzero().flatten() if int(y)!=u)
    on=net.routes[u,v].bool()
    e=int(on.nonzero()[0,0])
    distances=net.routes[u].sum(-1)
    candidates=(~on & (net.bandwidth==net.bandwidth[e])).nonzero().flatten()
    f=int(max(candidates,key=lambda k:float(distances[net.routes[:,:,k].bool().any(1)].max())))
    def congest(base,edge):
        empty=torch.tensor([0.,0.])
        return edits(base,links=[(e,empty),(f,empty),(edge,torch.tensor([2.,.75]))])
    c["E8"]=(congest(h,e),congest(h,f))
    def queue(base,i,j):
        return edits(base,cells=[((i,j,3),torch.log1p(torch.expm1(base.cells[i,j,3])+32)),
                                  ((i,j,4),torch.log1p(torch.expm1(base.cells[i,j,4])+64))])
    c["E9"]=(queue(h,0,u),queue(h,1,v))
    c["E10"]=(history((0,0,seq),(0,7,seq)),history((0,0,seq),(0,7,rev)))
    c["E11"]=(h,replace(queue(cpu,0,u),rates=c["E4"][1].rates,links=c["E8"][0].links))
    zeros=torch.zeros_like(h.rates)
    c["E12"]=(replace(h,rates=zeros,valid=h.valid&False),replace(h,rates=zeros))
    c["mask8_24"]=(replace(h,rates=zeros,valid=h.valid&(t[:,None,None]<8)),c["E12"][1])
    # Additional temporal collisions: pulse timing and a permutation of equal mass.
    pulse=torch.zeros(24)
    pulse[2]=1.
    c["pulse"]=(history((0,0,pulse)),history((0,0,pulse.roll(18))))
    c["cycle"]=(history((0,0,seq)),history((0,0,torch.cat([seq[:1],seq[1:].roll(7)]))))
    for name in ("E1","E2","E3","E4","E10","pulse","cycle"):
        a1,b1=c[name]
        assert abs(float(a1.rates.sum()-b1.rates.sum()))<1e-10
    # Change the paired service's previous host while keeping row totals fixed.
    s=next(s for s in (20,9) if not torch.equal(x[s],x[0]))
    prev=edits(h,cells=[((0,slice(None),5),x[s]),((s,slice(None),5),x[0])])
    interactions={
        "demand_cpu":(c["E2"],"cpu",(h.cpu,cpu.cpu)),
        "chain_path":((h,prev),"links",tuple(q.links for q in c["E8"])),
        "services_wire":(c["E10"],"links",tuple(q.links for q in c["E8"])),
        "pending_cpu":(c["E9"],"cpu",(h.cpu,cpu.cpu))}
    squares={k:[replace(z,**{field:y}) for z in ab for y in vals]
             for k,(ab,field,vals) in interactions.items()}
    squares["regional_moves"]=[history(*move(0,24,i),*move(8,16,j)) for i in (0,1) for j in (0,1)]
    return c,squares,(u,v,e,f)


def encode(net,h):
    if net.time_map is None:
        sid=net.stage[:,:8].argmax(1)
        return inputs(h,sid)[0]
    return h


def trace(policy,h):
    net=policy.actor
    h=encode(net,h)
    stages=[]
    hooks=[net.layers[0].register_forward_pre_hook(lambda m,a:stages.append(a[0]))]
    hooks.extend(layer.register_forward_hook(lambda m,a,y:stages.append(y)) for layer in net.layers)
    hooks.append(net.fuse.register_forward_hook(lambda m,a,y:stages.append(y)))
    try:
        sc=net(h)
    finally:
        for hook in hooks:
            hook.remove()
    time_code=(h.cells[:,:,:3] if net.time_map is None else
               inputs(h,net.service_id)[1])
    rep=dict(time=time_code,H0=stages[0],H1=stages[1],H2=stages[2],H3=stages[3],
             forecast=sc.forecast,fused=stages[4],a0=sc.a[0],a1=sc.a[1],
             gate=sc.gate.softmax(0),psi=sc.psi)
    return sc,rep


def geometry(h):
    m=h.flatten(0,1)
    s=torch.linalg.svdvals(m-m.mean(0))
    w=s.square()/s.square().sum()
    unit=torch.nn.functional.normalize(m,dim=1)
    return dict(effective=float(torch.exp(-torch.special.xlogy(w,w).sum())),
                centered=norm(s)/norm(m),
                cosine=float((unit.sum(0).square().sum()-len(m))/(len(m)*(len(m)-1))))


def logs(policy,sc,x):
    r=policy.score(sc,action=x)
    assert torch.equal(r.x,x) and abs(float((r.logs[0]-r.logs[1:].sum()).detach()))<1e-10
    assert torch.isfinite(r.logs).all()
    return r


def delta(h,k):
    return {n:norm(v.double()-getattr(k,n).double()) for n,v in vars(h).items()}


@torch.no_grad()
def examine(policy,cases,squares,xs,old,folder):
    net=policy.actor
    results={}
    collisions={"E1","E4","E10","pulse","cycle","mask8_24"}
    for name,(a,b) in cases.items():
        sa,ra=trace(policy,a)
        sb,rb=trace(policy,b)
        differences={k:norm(ra[k]-rb[k]) for k in ra}
        assert sum(delta(a,b).values())>0
        rows=[]
        for x in xs:
            la,lb=logs(policy,sa,x),logs(policy,sb,x)
            assert la.y==lb.y
            rows.append(dict(A=la.logs.tolist(),B=lb.logs.tolist(),d=(lb.logs-la.logs).tolist(),
                             phi=norm(la.phi-lb.phi),postA=la.gamma.tolist(),postB=lb.gamma.tolist()))
        mx=np.abs([r["d"] for r in rows]).max(0)
        if old and name in collisions:
            assert max(differences.values())==0 and max(mx)==0, (name,differences,mx)
        elif name.startswith("E") or not old:
            assert min(mx)>1e-10,(name,mx)
        results[name]=dict(raw=delta(a,b),distance=differences,records=rows,maxabs=mx.tolist())
        emit("contrast",old=old,case=name,d=mx.tolist(),H=differences["H3"])
    for name,states in squares.items():
        table=torch.stack([logs(policy,net(encode(net,z)),xs[0]).logs for z in states])
        mixed=table[3]-table[2]-table[1]+table[0]
        emit("mixed",old=old,case=name,d=mixed.tolist(),table=table.tolist())
        if not old:
            assert abs(mixed[0].item())>1e-10
    (folder/("legacy.json" if old else "ordered.json")).write_text(json.dumps(results,allow_nan=False))


def gradient(p,h,x,indices,new,folder):
    n=p.actor
    u,v,e,f=indices
    keys=("rates","cells","nodes","links","cpu","demand","clock")
    leaf={k:getattr(h,k).clone().requires_grad_() for k in keys}
    z=replace(h,**leaf)
    sc=n(encode(n,z))
    r=logs(p,sc,x)
    args=tuple(leaf.values())
    # An individual score includes global messages, without the policy normalizer.
    ga,gl=torch.autograd.grad(sc.a[0,1,v],(leaf["cells"],leaf["links"]),retain_graph=True)
    gd=torch.autograd.grad(r.logs[0],args+((n.time_map.weight,) if new else ()))
    g=dict(zip(keys,gd))
    assert all(torch.isfinite(y).all() for y in gd)
    temporal=g["rates"].flatten(1).norm(dim=1)
    residual=norm(g["rates"][1:]-g["rates"][1:].mean(0))
    assert (residual>1e-9 if new else residual<1e-12)
    data={k:y.numpy() for k,y in g.items()}
    np.savez_compressed(folder/("grad-new.npz" if new else "grad-old.npz"),**data,
                        local_cells=ga.numpy(),local_links=gl.numpy())
    emit("gradient",new=new,time=temporal.tolist(),order=residual,
         access=g["rates"].transpose(0,1).flatten(1).norm(dim=1).tolist(),
         service=g["rates"].permute(2,0,1).flatten(1).norm(dim=1).tolist(),
         rms={k:norm(y)/y.numel()**.5 for k,y in g.items()},
         scaled={k:norm(y*leaf[k].detach()) for k,y in g.items()},
         prior=norm(g["cells"][:,:,5]),pending=norm(g["cells"][:,:,3:5]),
         local=[norm(ga[1,v]),norm(ga[0,u]),norm(ga[20,(v+16)%32]),norm(gl[e]),norm(gl[f])],
         chain=[norm(g["cells"][0,u]),norm(g["cells"][1,v]),norm(g["cells"][20,(v+16)%32])],
         links=[norm(g["links"][e]),norm(g["links"][f])],
         ids=list(indices))
    if not new:
        return
    # Three independent derivatives of normalized log probabilities for the new map.
    # functional_call avoids mutation, including version counters.
    w=n.time_map.weight
    dw=torch.randn_like(w)
    dw=dw/dw.norm()
    dr=torch.randn_like(h.rates)*h.rates
    dr=dr/dr.norm()
    analytic=[]
    hg=leaf["rates"]
    rec=p(replace(h,rates=hg),action=x)
    for t in rec.logs:
        gw,gr=torch.autograd.grad(t,(w,hg),retain_graph=True)
        analytic.append([(gw*dw).sum().item(),(gr*dr).sum().item()])
    with torch.no_grad():
        step=1e-4
        def at(dt):
            first=torch.func.functional_call(p,{"actor.time_map.weight":w+dt*dw},(h,),{"action":x})
            second=p(replace(h,rates=h.rates+dt*dr),action=x)
            return torch.stack((first.logs,second.logs),1)
        fd=(at(step)-at(-step))/(2*step)
        diff=(fd-torch.tensor(analytic)).abs()
        emit("FD",analytic=analytic,fd=fd.tolist(),err=diff.max().item())
        torch.testing.assert_close(torch.tensor(analytic),fd,atol=2e-8,rtol=2e-5)


@torch.no_grad()
def inspect(p,h,states,xs,new,cases):
    n=p.actor
    s,trace0=trace(p,h)
    rep=[geometry(trace0["H"+str(i)]) for i in range(4)]
    alpha=s.gate.softmax(0)
    # Isolate the prediction path using the same state's other features.
    base=logs(p,s,xs[0])
    hook=n.predict.register_forward_hook(lambda m,a,y:torch.zeros_like(y))
    try:
        blocked=p(encode(n,h),action=xs[0])
    finally:
        hook.remove()
    # Freeze forecasts at A while moving from A to B.
    ha,hb=cases["E4"]
    sa,_=trace(p,ha)
    sb,_=trace(p,hb)
    anchor=sa.forecast[...,:8]
    hook=n.predict.register_forward_hook(lambda m,a,y:anchor)
    try:
        frozen=p(encode(n,hb),action=xs[0])
    finally:
        hook.remove()
    act=logs(p,sb,xs[0])
    response=act.logs-logs(p,sa,xs[0]).logs
    ratio=[]
    for x in xs:
        r=logs(p,s,x)
        ratio.append(((r.gamma/alpha).log()).tolist())
    # Swap rows 0/9 with identical costs. No deployment or reselection.
    alt=xs[0].clone()
    alt[[0,9]]=alt[[9,0]]
    assert not torch.equal(alt,xs[0])
    odds=[]
    for q in cases["E7"]:
        sc=n(encode(n,q))
        r1,r2=[logs(p,sc,y) for y in (xs[0],alt)]
        assert r1.y==r2.y and abs(float(r1.logs[1]-r2.logs[1]))<1e-11
        odds.append(float(r1.logs[0]-r2.logs[0]))
    assert abs(odds[1]-odds[0])>1e-10
    real=[]
    for z,x in states:
        rr=p(encode(n,z),action=x)
        real.append(rr.logs.tolist())
    emit("graph",new=new,geometry=rep,component_log_ratio=ratio,alpha=alpha.tolist(),
         zero_prediction=(base.logs-blocked.logs).tolist(),via_prediction=(act.logs-frozen.logs).tolist(),
         total=response.tolist(),identity_log_odds=odds,real=real)
    if new:
        # Isolate the common mask scale on precisely this state and these weights.
        def binary(module,args):
            a,=args
            return (torch.cat((a[...,:24],a[...,24:]*(24**.5)),-1),)
        hook=n.time_map.register_forward_pre_hook(binary)
        try:
            unscaled,raw=trace(p,h)
            ref=logs(p,unscaled,xs[0])
        finally:
            hook.remove()
        alt_rep=[geometry(raw["H"+str(i)]) for i in range(4)]
        emit("scale",unscaled=alt_rep,normalized=rep,delta=(base.logs-ref.logs).tolist())
        # Singular values in ORIGINAL mask units, before scaling.
        m=torch.cat((n.encode.weight,n.time_map.weight[:,:24],n.time_map.weight[:,24:]/(24**.5)),dim=1)
        sv=torch.linalg.svdvals(m)
        assert int(torch.linalg.matrix_rank(m))==79
        emit("rank",minimum=float(sv[-1]),maximum=float(sv[0]))
        assert abs(float((act.logs-frozen.logs)[0]))>1e-10
        for z,x in states:
            # Missing slots carry no signal even with hostile padding.
            clean=n(z)
            poison=n(replace(z,rates=z.rates.masked_fill(~z.valid,torch.nan)))
            for key in ("a","gate","psi","hidden","forecast"):
                assert torch.equal(getattr(clean,key),getattr(poison,key))
        # Restore the exact raw history and replay using the same snapshot, never its successors.
        from agents.deployment.temporal167 import from_observation
        from agents.deployment.network165 import History
        single=replace(h,valid=h.valid&(torch.arange(24)[:,None,None]==0))
        one=inputs(single,n.service_id)[0]
        assert one.cells[:,:,1].count_nonzero()==0 and torch.isfinite(n(single).a).all()
        for i,(z,x) in enumerate(states):
            raw=z.rates.masked_fill(~z.valid,torch.nan).numpy().reshape(-1)
            plain=History(**{k:getattr(z,k) for k in History.__dataclass_fields__})
            restored=from_observation(plain,raw.copy(),i*8)
            assert torch.equal(n(restored).a,n(z).a)
        # Strict gradient masking for all missing buckets.
        for z,_ in states[:3]:
            rates=z.rates.clone().requires_grad_()
            with torch.enable_grad():
                score=n(replace(z,rates=rates)).a
                g,=torch.autograd.grad(score.sum(),rates)
            assert g[~z.valid].count_nonzero()==0


def bench(p,h,seed,new):
    proc=psutil.Process()
    before=proc.memory_info().rss
    timings={}
    h=encode(p.actor,h)
    for grad in (False,True):
        dt=[]
        for j in range(9):
            tick=time.perf_counter()
            if grad:
                rec=p(h,seed=seed*100+j)
                out=torch.autograd.grad(rec.logs[1]*.37-rec.logs[2]*1.13,tuple(p.parameters()))
                del rec,out
            else:
                p.infer(h,seed*100+j)
            dt.append((time.perf_counter()-tick)*1000)
        timings["back" if grad else "infer"]=dt[2:]
    m=proc.memory_info()
    emit("timing",new=new,params=sum(w.numel() for w in p.parameters()),start=before,
         peak=m.peak_wset,rss=m.rss,**timings)


def run(lib,a,folder):
    frames=[read(a.snapshot/("step-%03d.npz"%i)) for i in range(4)]
    states=[(h,x) for h,x,_,_ in frames]
    kernel=lib.Kernel(frames[0][2].tolist())
    for i,(z,x,frame,obs) in enumerate(frames):
        r=obs[:6144].reshape(24,32,8)
        assert np.array_equal(z.rates.numpy(),np.nan_to_num(r))
        assert np.array_equal(z.valid.numpy(),np.isfinite(r))
        assert int(z.valid.sum())==i*8*256
        assert np.array_equal(frame[32:96],frames[0][2][32:96])
        assert (x.sum(1)>0).all() and (x<=1).all()
        assert (x.numpy().T@np.array(kernel.catalog()["need"])<=frame[32:96].reshape(2,32).T).all()
    h=states[-1][0]
    if a.task!="audit":
        bench(pair(kernel,a.seed,a.task=="new"),h,a.seed,a.task=="new")
        return
    old,new=[pair(kernel,a.seed,y) for y in (False,True)]
    for name,w in old.named_parameters():
        assert torch.equal(w,new.get_parameter(name))
    cases,squares,indices=fixtures(h,new.actor)
    xs=[states[j][1] for j in (3,0,2)]
    # Paired probes all use real installed matrices with the same physical support.
    if a.seed==16701:
        rows=[json.loads(t) for t in (a.snapshot/"steps.jsonl").read_text().splitlines()]
        with torch.no_grad():
            for j,(obs,x) in enumerate(states):
                replay=new(obs,action=x)
                assert abs(replay.logs[0].item()-rows[j+1]["logpi"])<1e-9
                assert torch.equal(new.infer(obs,rows[j+1]["draw"]),x)
        emit("restore",decisions=len(states))
    for k,z in enumerate((old,new)):
        was=tag(z)
        for i,(obs,x) in enumerate(states):
            derived=inputs(obs,new.actor.service_id)[0].cells
            torch.testing.assert_close(derived,obs.cells,atol=1e-13,rtol=1e-13)
            with torch.no_grad():
                if not k:
                    torch.testing.assert_close(z.actor(obs).a,z.actor(encode(z.actor,obs)).a,rtol=1e-12,atol=1e-12)
        inspect(z,h,states,xs,bool(k),cases)
        gradient(z,h,xs[0],indices,bool(k),folder)
        examine(z,cases,squares,xs,not k,folder)
        assert tag(z)==was and all(w.grad is None for w in z.parameters())
