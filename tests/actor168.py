"""Fixed-action probes only. No optimizer or changes to the deployed weights."""
from contextlib import ExitStack, closing
from dataclasses import replace
import random
from time import perf_counter

import psutil
import torch

from agents.deployment.decision168 import Decision
from training.live168 import Session, digest
from training.live166 import require, same
from continuity168 import check_state, summary, errors, rejected
from reference165 import Reference


def difference(a,b):
    return errors(a.detach().numpy(),b.detach().numpy())


def gradient(p,other,h,x):
    h = replace(h,**{k:getattr(h,k).clone().requires_grad_() for k in ("rates","split","risk_bins")})
    begin = perf_counter()
    sc = p.encode(h)
    rec = p.score(sc,action=x)
    elapsed = perf_counter()-begin
    params = (*p.parameters(),h.rates,h.split,h.risk_bins)
    def grad(t):
        return torch.cat([v.flatten() for v in torch.autograd.grad(t,params,retain_graph=True)])
    begin = perf_counter()
    first = grad(rec.logs[0])
    backward = perf_counter()-begin
    print("TIMES seconds fixed-forward backward",elapsed,backward,flush=True)
    ref = Reference(p.kernel.catalog())
    truth,xi,gamma = ref.dense(sc,x,rec.y,p.actor.phi(sc,ref.encode(x)))
    torch.testing.assert_close(truth,rec.logs,atol=2e-10,rtol=0)
    torch.testing.assert_close(xi,rec.xi,atol=1e-10,rtol=1e-9)
    torch.testing.assert_close(gamma,rec.gamma,atol=1e-10,rtol=1e-9)
    print("DENSE",rec.logs.tolist(),difference(rec.logs,truth),difference(rec.xi,xi),
          difference(rec.gamma,gamma),"mixture",xi.tolist(),gamma.tolist(),flush=True)
    for i in range(3):
        a,b = first if i==0 else grad(rec.logs[i]),grad(truth[i])
        torch.testing.assert_close(a,b,atol=2e-9,rtol=2e-9)
        rel = float((a-b).norm()/b.norm())
        require(rel<1e-8,"gradient norm")
        j = ((a-b).abs()/b.abs().clamp_min(1e-15)).argmax()
        print("GRAD",i,difference(a,b),rel,"worst relative pair",a[j].item(),b[j].item(),flush=True)
    step = 1e-4
    gen = torch.Generator().manual_seed(168)
    for name in ("actor.time_map.weight","actor.physical168.weight","actor.predict.2.weight"):
        w = p.get_parameter(name)
        d = torch.randn(w.shape,generator=gen)
        d /= d.norm()
        analytic = torch.stack([(torch.autograd.grad(l,w,retain_graph=True)[0]*d).sum()
                                for l in rec.logs])
        with torch.no_grad():
            def evaluate(offset):
                return torch.func.functional_call(other,{name:w.detach().clone()+offset*d},
                                                  (h,),{"action":x}).logs
            fd = (evaluate(step)-evaluate(-step))/(2*step)
        print("DIRECTION",name,analytic.tolist(),fd.tolist(),difference(analytic,fd),flush=True)
        torch.testing.assert_close(fd,analytic,atol=2e-8,rtol=2e-5)
        require(float(analytic.abs().max())>1e-10,"inactive projection")


@torch.no_grad()
def probes(p,h,x):
    def measure(item):
        layers = []
        hooks = [v.register_forward_pre_hook(lambda _,args:layers.append(args[0])) for v in p.actor.layers]
        try:
            sc = p.encode(item)
        finally:
            for hook in hooks:
                hook.remove()
        return layers,p.score(sc,action=x).logs
    layers,base = measure(h)
    print("LAYER centered stable ranks",end=" ")
    for val in layers:
        m = val.flatten(0,1)
        s = torch.linalg.svdvals(m-m.mean(0))
        print(float((s/s[0]).square().sum()),end=" ")
    print(flush=True)
    def test(name,a,b):
        u,r = measure(a)
        v,s = measure(b)
        delta = float((u[0]-v[0]).abs().max())
        print("CONTRAST",name,delta,(r-s).tolist(),flush=True)
        require(delta>1e-10 and abs(float(r[0]-s[0]))>1e-10,name)
    require(h.valid[:8].all() and not h.valid[8:].any(),"partial history")
    flipped = h.rates.clone()
    flipped[1:8] = h.rates[1:8].flip(0)
    test("time",h,replace(h,rates=flipped))
    empty = torch.zeros_like(h.rates)
    test("mask",replace(h,rates=empty),replace(h,rates=empty,valid=torch.zeros_like(h.valid)))
    require(torch.equal(measure(replace(h,rates=h.rates.masked_fill(~h.valid,777.)))[1],base),
            "masked future payload")
    split = torch.zeros_like(h.split)
    split[:,0] = h.nodes[:,0]
    test("CPU",replace(h,split=split),replace(h,split=split.flip(1)))
    bins = torch.zeros_like(h.risk_bins)
    bins[0] = .5
    clock = h.clock.clone()
    clock[1] = 450/3600
    test("high",replace(h,risk_bins=bins,clock=clock),replace(h,risk_bins=bins.flip(0),clock=clock))
    hook = p.actor.predict.register_forward_hook(lambda m,a,v:torch.zeros_like(v))
    try:
        muted = measure(h)[1]
    finally:
        hook.remove()
    print("PREDICTION delta", (base-muted).tolist(),flush=True)
    require(abs(float((base-muted)[0]))>1e-10,"inactive forecast")


def suite(dll,lib,cfg):
    with ExitStack() as stack:
        envs = []
        for i in range(4):
            c = dict(cfg,scene=cfg["scene"]+i,stream=cfg["stream"]+i,task=f"env-{i}")
            s = stack.enter_context(closing(Session(dll,lib,c,envs[0].policy if i else None)))
            envs.append(s)
        p = envs[0].policy
        require(len({e.policy.catalog_id for e in envs})==4,"distinct catalogs")
        require(len({digest(e.initial[32:96]) for e in envs})==4,"distinct quotas")
        require(len({e.version for e in envs})==1,"shared version")
        require(len({e.policy.actor.host.data_ptr() for e in envs})==4,"buffer alias")
        print("SHARED",p.fingerprint(),sum(v.numel() for v in p.parameters()),flush=True)
        for i in (2,0,3,1):
            e = envs[i]
            require(all(x is y for x,y in zip(p.parameters(),e.policy.parameters(),strict=True)),
                    "parameter alias")
            require(e.stream.getstate()==random.Random(e.config["stream"]).getstate(),"stream bleed")
            with torch.no_grad():
                check_state(e)
            result = e.step()
            require(result["decision"]["draw"]==random.Random(e.config["stream"]).getrandbits(64),"draw")
            print("ENV",i,e.policy.catalog_id,summary(e)["x"],e.timings[-1],flush=True)
        print("FOUR rss",psutil.Process().memory_info().rss,flush=True)
        s = envs[0]
        require(not s.b.stop,"no real partial history")
        h,_,_ = s.inputs()
        rejected(lambda:envs[1].policy.encode(h))
        other = Decision(lib,s.initial,cfg["model"])
        other.load_state_dict(p.state_dict(),strict=True)
        with torch.no_grad():
            check_state(s)
            for e in reversed(envs):
                d = e.trace[0]["decision"]
                from agents.deployment.decision168 import Input
                state = Input(**{k:torch.from_numpy(v) if k!="catalog_id" else v for k,v in d["inputs"].items()})
                rec = e.policy(state,action=torch.from_numpy(d["x"]))
                same(rec.logs.numpy(),d["logs"],"interleaved replay")
        second = s.step()
        x = torch.from_numpy(second["decision"]["x"])
        gradient(p,other,h,x)
        probes(other,h,x)
        require(all(e.policy.fingerprint()==e.version for e in envs),"frozen fingerprint")
        require(other.fingerprint()==p.fingerprint(),"temporary perturbation escaped")
        print("FROZEN updates=0",p.fingerprint(),flush=True)
