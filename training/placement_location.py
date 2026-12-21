"""REBUILD134. Fixed-count location sampling under two resource constraints."""
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import ExitStack
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from time import monotonic
from types import SimpleNamespace
import math

import numpy as np
import torch
from torch import nn

from agents.deployment.hierarchy import NEED, decision
from training.agent_d_run import (advance, compare, layout_digest, setup, sha, version,
                                  save_json, Simulation, Environment, PERIODS, read_catalog, read_routes)
from training.deployment_feedback import outcome
from training.graph_attention import state, Actor
from training.placement_dimension import (ROOT as OLD, MODELS, Probe, restore, chain_order,
                                          read, software, watchdog)

ROOT = OLD.parent/"REBUILD134"
PRIOR = "c545bc66ea51da7dd97ad32761974add94d34fccd49282d92df3eee977595507"
FIRST = 134790001
TEST = list(range(134791001,134791033))
ARMS = ("node","rank","full","cross")
EVAL = ("zero",*ARMS,"topology","chain")


def subset(x,k,rng):
    """Draw k of m items with probability proportional to exp(sum of scores)."""
    m = len(x)
    assert 1<=k<=m
    w = np.exp(x)
    z = np.zeros((m+1,k+1))
    z[:,0] = 1
    for j in range(m):
        z[j+1,1:] = z[j,1:]+w[j]*z[j,:-1]
    assert np.isfinite(z).all() and z[m,k]>0
    left,lp = k,0.
    chosen = np.zeros(m,bool)
    for j in range(m,0,-1):
        if not left:
            break
        yes,no = w[j-1]*z[j-1,left-1],z[j-1,left]
        take = left==j or rng.random()<yes/z[j,left]
        lp += math.log((yes if take else no)/z[j,left])
        if take:
            chosen[j-1] = True
            left -= 1
    assert not left and abs(lp-(x[chosen].sum()-np.log(z[m,k])))<1e-9
    return chosen,lp


def locate(base,caps,order,scores,rng=None,actual=None):
    """Each row's own original nodes remain feasible when releasing that row."""
    x = base.copy()
    free = caps-x.T@NEED
    assert (free>=0).all() and x.any(1).all() and sorted(order)==list(range(len(x)))
    available = np.zeros_like(x,bool)
    lp = 0.
    for i in order:
        k = int(base[i].sum())
        free += x[i,:,None]*NEED[i]
        ok = available[i] = (free>=NEED[i]).all(1)
        assert ok[x[i].astype(bool)].all()
        if actual is None:
            chosen,part = subset(scores[i,ok],k,rng)
            x[i] = 0
            x[i,ok] = chosen
            lp += part
        else:
            assert not actual[i,~ok].any()
            x[i] = actual[i]
        assert x[i].sum()==k
        free -= x[i,:,None]*NEED[i]
    assert (free>=0).all() and np.array_equal(free,caps-x.T@NEED)
    assert np.array_equal(x.sum(1),base.sum(1)) and np.isin(x,[0,1]).all()
    return x,lp,available


def probability(u,available,action):
    """Differentiable elementary symmetric polynomial for each row."""
    n,m = action.shape
    counts = torch.as_tensor(action.sum(1).astype(np.int64))
    z = u.new_zeros((n,int(counts.max())+1))
    z[:,0] = 1.
    weights = u.exp()*torch.as_tensor(available)
    for w in weights.T:
        z = z+torch.nn.functional.pad(z[:,:-1]*w[:,None],(1,0))
    total = z[torch.arange(n),counts]
    return (u*torch.as_tensor(action)).sum()-total.log().sum()


def project(raw,q,arm):
    # Row intercepts cancel at fixed cardinality.
    y = raw-raw.mean(1,keepdim=True)
    node = y.mean(0,keepdim=True).expand_as(y)
    if arm=="node":
        return node
    if arm=="rank":
        v = q-q.mean()
        return node+v[:,None]*(v@(y-node))[None,:]/v.square().sum().clamp_min(1e-12)
    return y


class Location(nn.Module):
    def __init__(self,catalog,routes,model,arm):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(model)
            self.g = Actor(catalog,routes,"gat").double()
            self.q = nn.Parameter(torch.randn(22,dtype=torch.double))
        self.arm = arm
        # Common uniform subset law at initialization.
        nn.init.zeros_(self.g.read.weight)
        nn.init.zeros_(self.g.read.bias)

    def forward(self,ctx,base,variant=None):
        h,_,node,work,link,clock = ctx
        # The empty previous-layout input is explicitly repurposed for this reference.
        x,access,path,work = self.g.encode((h,torch.as_tensor(base,dtype=h.dtype),node,work,link,clock))
        p = chain_order(self.g) if variant=="chain" else np.arange(22)
        u,_ = self.g((x[p],access[p],path,work[p]),torch.ones(22,32,dtype=torch.bool),32)
        raw = u[0,np.argsort(p)]
        return project(raw,self.q,self.arm)


def weights(rows,arm):
    r = np.array([0. if v["f"] else 1/(1+v["area"]/v["n"]) for v in rows]).reshape(-1,2)
    base = (r.sum()-r.sum(1,keepdims=True))/(r.size-2) if arm=="cross" else r[:,::-1]
    return (r-base).flatten()


def packed(x):
    return np.packbits(x).tobytes().hex()


def initialize(model,deadline):
    global sim,folder,index,template,cache,catalog,routes,train_ref,eval_ref,forwards
    watchdog(deadline-monotonic())
    sim = Simulation(setup(),limit=4000)
    catalog,routes = read_catalog(sim.dll),read_routes(sim.dll)
    index = MODELS.index(model)
    folder = ROOT/str(model)
    folder.mkdir()
    cache,train_ref,eval_ref,forwards = {},{}, {},0
    template = {}
    for k in MODELS:
        template[k] = restore(sim,OLD/str(k)/"A/policy-096.pt").agent
    checks = []
    for j in (0,1):
        row = sim.draw(Probe(template[model]),[133791001],stream=1330+j)[0][0]
        assert row==read(OLD/str(model)/"eval-A.json")["groups"][j][0]
        checks.append(row)
        forwards += 1
    return checks


def begin(arm):
    global net,optimizer
    net = Location(catalog,routes,MODELS[index],arm)
    head = [net.q,*net.g.read.parameters()]
    backbone = [v for v in net.parameters() if all(v is not p for p in head)]
    optimizer = torch.optim.Adam([dict(params=head,lr=.02),dict(params=backbone,lr=.003)])
    return layout_digest(net)


def cached(seed,env):
    global forwards
    obs,n = env.observe()
    frame = env.resources()
    assert n==0
    stamp = sha256(frame.tobytes()).hexdigest()
    if seed not in cache:
        ctx = state(obs,n,frame,0)
        caps = frame[32:96].reshape(2,32).T.astype(np.int64)
        with torch.no_grad():
            base,lp,_ = decision(template[MODELS[seed%2]].actor,ctx,tuple(map(tuple,caps)),
                                 np.random.default_rng([134,seed]))
        forwards += 1
        order = np.random.default_rng([1341,seed]).permutation(22)
        cache[seed] = ctx,caps,order,base,float(lp),stamp
    entry = cache[seed]
    assert stamp==entry[-1]
    return entry


def rollout(pairs,tag,training=False):
    global forwards
    rows,paths = [],[]
    for a in range(0,len(pairs),8):
        with ExitStack() as stack:
            pool = stack.enter_context(ThreadPoolExecutor(max_workers=8))
            jobs = []
            for seed,j in pairs[a:a+8]:
                env = stack.enter_context(Environment(sim.dll,seed,PERIODS,occupancy=True))
                ctx,caps,order,base,lp,stamp = cached(seed,env)
                info = dict(base=packed(base),rep=j)
                x = base
                if tag!="base":
                    rng = np.random.default_rng([1342 if training else 1343,seed,j])
                    with torch.no_grad():
                        u = net(ctx,base,tag)
                        forwards += 1
                        x,lp,mask = locate(base,caps,order,u.numpy(),rng)
                        exact = float(probability(u,mask,x))
                        assert abs(exact-lp)<1e-8 and exact<=1e-9
                        info.update(options=mask.sum(1).tolist(),error=abs(exact-lp),
                                    rms=float(u.square().mean().sqrt()),
                                    interaction=float((u-u.mean(0)).square().mean().sqrt()))
                    if training:
                        paths.append((ctx,caps,order,base,x,lp))
                assert sim.calls<4000 and forwards<=8000
                sim.calls += 1
                act = SimpleNamespace(action=x,logp=lp)
                jobs.append((seed,stamp,info,pool.submit(advance,env,act,0,(0,0.))))
            for seed,stamp,info,job in jobs:
                logs = [dict(job.result(),exogenous=stamp)]
                z = outcome(logs,1)
                assert z.failure is not None
                rows.append(dict(seed=seed,steps=logs,status=z.status,f=z.failure,pending=z.pending,
                                 n=z.arrivals,area=z.area,delay=z.delay,**info))
    return rows,paths


def match(x,y):
    compare(x,y)
    assert [r["base"] for r in x]==[r["base"] for r in y]


def sample(j):
    global buffer
    seeds = range(FIRST+(j-1)*4,FIRST+j*4)
    buffer = rollout([(s,t) for s in seeds for t in range(2)],net.arm,True)
    rows = buffer[0]
    match(rows[::2],rows[1::2])
    match(train_ref.setdefault(j,rows),rows)
    return rows,sim.calls,forwards


def learn(j):
    global forwards,buffer
    rows,paths = buffer
    del buffer
    w = weights(rows,net.arm)
    optimizer.zero_grad(set_to_none=True)
    errors = []
    for a,(ctx,caps,order,base,x,lp) in zip(w,paths):
        u = net(ctx,base)
        forwards += 1
        mask = locate(base,caps,order,None,actual=x)[2]
        value = probability(u,mask,x)
        errors.append(abs(float(value.detach())-lp))
        assert errors[-1]<1e-8
        (-a*value/len(w)).backward()
    norm = float(nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True))
    if norm>0:
        optimizer.step()
    assert all(torch.isfinite(p).all() for p in net.parameters()) and forwards<=8000
    info = dict(rows=rows,weights=w.tolist(),error=max(errors),norm=norm,updated=norm>0)
    save_json(folder/f"{net.arm}-{j:03}.json",info)
    if j%24==0:
        path = folder/f"{net.arm}-{j:03}.pt"
        torch.save(dict(source=version(),model=MODELS[index],arm=net.arm,batch=j,
                        state=net.state_dict(),optimizer=optimizer.state_dict(),digest=layout_digest(net)),path)
        obj = torch.load(path,map_location="cpu",weights_only=True)
        net.load_state_dict(obj["state"])
        optimizer.load_state_dict(obj["optimizer"])
        assert layout_digest(net)==obj["digest"]
    return norm>0,sim.calls,forwards

def evaluate(tag):
    global net
    ref = net
    if tag=="base":
        pairs = [(s,0) for s in TEST[index::2]]
    else:
        pairs = [(s,j) for s in TEST for j in range(4)]
    order = None
    if tag=="topology":
        net = deepcopy(ref)
        rng = np.random.default_rng(1344)
        p = rng.permutation(32)
        while (p==np.arange(32)).any():
            p = rng.permutation(32)
        net.g.route = net.g.route.reshape(32,32,104)[p][:,p].reshape(1024,104)
        order = p.tolist()
    if tag=="chain":
        order = chain_order(net.g).tolist()
    rows = rollout(pairs,tag)[0]
    net = ref
    if tag!="base":
        for j in range(4):
            match(eval_ref.setdefault("first",rows[::4]),rows[j::4])
    save_json(folder/f"eval-{tag}.json",dict(rows=rows,order=order,calls=sim.calls,forwards=forwards))
    return rows,sim.calls,forwards


def audit():
    files = sorted([*OLD.rglob("*.json"),*OLD.rglob("*.pt")])
    assert len(files)==845
    s = "".join(f"{p.relative_to(OLD).as_posix()} {sha(p)}\n" for p in files)
    assert sha256(s.encode()).hexdigest()==PRIOR
    # Exhaustive small conditional law, direct normalization and gradient.
    from itertools import combinations
    x = torch.tensor([[.2,-1.,.3,1.1,-.7]],dtype=torch.double,requires_grad=True)
    mask = np.array([[1,0,1,1,1]],bool)
    vectors = np.zeros((6,5),np.uint8)
    for v,ids in zip(vectors,combinations(np.where(mask[0])[0],2)):
        v[list(ids)] = 1
    u = torch.as_tensor(vectors,dtype=x.dtype) @ x[0]
    lp = torch.stack([probability(x,mask,v[None]) for v in vectors])
    torch.testing.assert_close(lp,u.log_softmax(0))
    torch.testing.assert_close(torch.autograd.grad(lp[0],x)[0],torch.autograd.grad(u.log_softmax(0)[0],x)[0])


def main():
    if not __debug__ or (ROOT/"manifest.json").exists():
        raise RuntimeError("fresh output and assertions required")
    t0 = monotonic()
    guard = watchdog(6900)
    ROOT.mkdir(parents=True,exist_ok=True)
    audit()
    meta = dict(sha=version(),entry=sha(Path(__file__)),software=software(),prior=PRIOR,
                done=False,calls=0,forwards=0,updates=0,progress=[],initial={})

    def record(tag,results=None):
        if results:
            meta.update(calls=sum(r[1] for r in results),forwards=sum(r[2] for r in results))
        space = sum(p.stat().st_size for p in ROOT.rglob("*") if p.is_file())
        t = monotonic()-t0
        assert meta["calls"]<=8000 and meta["forwards"]<=16000 and meta["updates"]<=768
        assert space<980_000_000
        meta.update(size=space,seconds=t)
        line = [tag,meta["calls"],meta["forwards"],round(t,1),space]
        meta["progress"].append(line)
        save_json(ROOT/"manifest.json",meta)
        if not tag.startswith("train-") or int(tag.split("-")[-1])%8==0:
            print(*line,flush=True)

    try:
        record("start")
        with ExitStack() as stack:
            pools = [stack.enter_context(ProcessPoolExecutor(max_workers=1)) for _ in MODELS]

            def pair(fn,*args):
                jobs = [p.submit(fn,*args) for p in pools]
                return [j.result() for j in jobs]

            jobs = [p.submit(initialize,m,t0+6900) for p,m in zip(pools,MODELS)]
            meta["checks"] = [job.result() for job in jobs]
            meta.update(calls=4,forwards=4)
            record("verified")
            pair(begin,"full")
            a,b = pair(evaluate,"base")
            base = sorted(a[0]+b[0],key=lambda x:x["seed"])
            record("base",[a,b])

            def test(tag):
                a,b = pair(evaluate,tag)
                for rows in (a[0],b[0]):
                    for j in range(4):
                        match(base,rows[j::4])
                match(a[0],b[0])
                if tag=="zero":
                    assert a[0]==b[0]
                record("eval-"+tag,[a,b])

            test("zero")
            first = None
            for arm in ARMS:
                meta["initial"][arm] = pair(begin,arm)
                for j in range(1,97):
                    a,b = pair(sample,j)
                    match(a[0],b[0])
                    if j==1:
                        if first is None:
                            first = a[0]
                        assert a[0]==b[0]==first
                    stats = pair(learn,j)
                    meta["updates"] += sum(int(r[0]) for r in stats)
                    record(f"train-{arm}-{j}",stats)
                test(arm)
                if arm=="full":
                    test("topology")
                    test("chain")
        assert meta["calls"]==7972 and meta["forwards"]==14916
        meta["done"] = True
        record("done")
    finally:
        guard.cancel()
