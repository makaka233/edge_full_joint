"""Frozen network-to-kernel verification at tiny and production geometry."""
import math
import time
from dataclasses import replace

import torch

from agents.deployment.network165 import History
from agents.deployment.policy165 import Policy


def check(cond,why):
    if not cond:
        raise AssertionError(why)


def close(a,b,atol=1e-10,rtol=1e-9):
    torch.testing.assert_close(a,b,atol=atol,rtol=rtol)
    return (a-b).abs().max().item()


def observation(net,seed):
    # Normalized deterministic stress inputs. No future data or engine step.
    gen = torch.Generator().manual_seed(seed)
    def rand(*shape):
        return torch.rand(*shape,generator=gen)
    x = rand(net.s,net.n,7)
    x[...,2] = 1
    x[...,5:] = 0  # first decision, no prior layout
    return History(x,rand(net.n,2),rand(net.e,2),rand(3))


def physical(cat,x):
    req = torch.tensor(cat["need"],dtype=torch.int64)
    caps = torch.tensor(cat["caps"],dtype=torch.int64)
    check(x.dtype==torch.uint8 and x.shape==(len(req),len(caps)),"matrix contract")
    check(x.max()<=1 and (x.sum(1)>0).all() and (x.long().T@req<=caps).all(),"physical support")


def flatten(gs):
    return torch.cat([v.reshape(-1) for v in gs])


def derivative(obj,inputs,retain=True):
    gs = torch.autograd.grad(obj,inputs,retain_graph=retain)
    v = flatten(gs)
    check(torch.isfinite(v).all(),"nonfinite adjoint")
    return v


def smoke(lib,seed):
    for toy in [True,False]:
        k=lib.Kernel(seed,toy)
        c=k.catalog()
        n=len(c["caps"])
        s=len(c["need"])
        if not toy:
            assert (s,n,len(c["bandwidth"]))==(22,32,104)
            assert sum(sum(sum(row) for row in src) for src in c["routes"])==3488
        def identity(z,y):
            return [0.] * sum(len(c["subsets"][h][c["options"][j][idx][h]])
                              for h in range(len(c["groups"])) for j,idx in enumerate(y))
        args=([0.,0.],[[0.]*(s*n)]*2,[[0.]*sum(map(len,c["options"]))]*2,identity)
        r=k.call(*args,None,seed,False)
        assert r["x"]==k.call(*args,None,seed,True)["x"]
        assert r["logs"]==k.call(*args,r["x"],seed,False)["logs"]
        assert len(r["jac"])==3 and len(r["x"])==s*n
        print("binding",s,n,"log_pi",r["logs"][0],flush=True)


def basic(pol,h,seed):
    net = pol.actor
    cat = pol.kernel.catalog()
    sc = net(h)
    check(sc.a.shape==(2,net.s,net.n) and sc.hidden.shape==(2,net.s,net.n,128),"head shape")
    check((sc.forecast[~net.feasible][:,4:]==0).all(),"impossible event forecast")
    r = pol.score(sc,seed=seed)
    physical(cat,r.x)
    check(torch.equal(r.x,pol.infer(h,seed)),"sample vs inference")
    repeat = pol(h,action=r.x)
    close(r.logs,repeat.logs,1e-12,0)
    close(r.logs[0],r.logs[1:].sum())
    check(not r.entropy.requires_grad,"entropy diagnostic leak")
    check(not r.x.requires_grad and r.y==repeat.y,"action identity")
    params = tuple(net.parameters())
    total = derivative(r.logs[0],params)
    err = close(total,derivative(r.logs[1]+r.logs[2],params))
    close(total,derivative(repeat.logs[0],params))
    with torch.no_grad():
        for invalid in [torch.zeros_like(r.x),torch.ones_like(r.x),r.x.double()+.01]:
            try:
                pol.score(sc,action=invalid)
            except ValueError:
                continue
            raise AssertionError("invalid action accepted")
    print("full basic" if net.s==22 else "toy basic","parameters",total.numel(),
          "logpi",r.logs[0].item(),"replicas",r.x.sum().item(),"split_max_abs",err,flush=True)
    return r.x


def run(lib,seed):
    smoke(lib,seed)
    for toy in [True,False]:
        torch.manual_seed(seed)
        pol = Policy(lib.Kernel(seed,toy))
        h = observation(pol.actor,seed+1)
        x = basic(pol,h,seed+100)
