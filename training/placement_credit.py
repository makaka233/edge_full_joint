"""REBUILD136. Five-layer fixed-count placement with paired policy gradients."""
from concurrent.futures import ProcessPoolExecutor,ThreadPoolExecutor
from contextlib import ExitStack
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from time import monotonic
from types import SimpleNamespace
import math

import numpy as np
import torch
from torch import nn

from agents.deployment.hierarchy import decision, GROUPS
from training.agent_d_run import (advance,setup,sha,version,save_json,Environment,PERIODS,
                                  Simulation,layout_digest,read_catalog,read_routes)
from training.deployment_feedback import outcome
from training.graph_attention import Actor,state
from training.placement_dimension import restore, ROOT as AROOT
from training.placement_location import PRIOR as PRIOR133
from training.placement_pairs import (ROOT as OLD,MODELS,TEST as PREVIOUS,watchdog,packed,unpack,
                                      match,read,software,check,pair_space,redirect,schedule,
                                      log_probability,NEED)

ROOT = OLD.parent/"REBUILD136"
PRIOR = "6d560725f7fd465c9777a85710a5f3339e89b2389bbbe7f61df9ac6ec543afaa"
FIRST = 136790001
TEST = list(range(136791001,136791033))
ARMS = ("node","eight","node_cf","one_cf","eight_cf")
RANK = dict(node=0,one=1,eight=8)
EPOCHS = 96


class PairPolicy(nn.Module):
    """Same graph backbone and node term, plus centered bilinear interactions."""
    def __init__(self,cat,routes,model,arm):
        super().__init__()
        self.rank = RANK[arm.split("_")[0]]
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(model)
            self.g = Actor(cat,routes,"gat")
            self.g.read = nn.Identity()
            self.node = nn.Linear(16,1,bias=False)
            self.stage = nn.Linear(16,8,bias=False)
            self.host = nn.Linear(16,8,bias=False)
        nn.init.zeros_(self.node.weight)
        nn.init.zeros_(self.host.weight)
        self.double()

    def forward(self,ctx,b):
        h,_,node,work,link,clock = ctx
        inputs = (h,torch.as_tensor(b,dtype=h.dtype),node,work,link,clock)
        encoded = self.g.encode(inputs)
        z,_ = self.g(encoded,torch.ones(22,32,dtype=torch.bool),32)
        z = z.permute(1,2,0)
        host = z.mean(0)
        y = 2*(self.node(host).T/2).tanh()
        y = (y-y.mean()).expand(22,32)
        if self.rank:
            q = self.stage(z.mean(1))[:,:self.rank].tanh()
            k = self.host(host)[:,:self.rank].tanh()
            y = y+(q-q.mean(0))@(k-k.mean(0)).T/math.sqrt(self.rank)
        return y


def distribution(opts,diff):
    logits = opts @ diff
    w = np.exp(logits-logits.max())
    p = w/w.sum()
    assert np.isfinite(p).all() and (p>0).all() and abs(p.sum()-1)<1e-11
    return p


def sample_index(p,r):
    return min(int(np.searchsorted(np.cumsum(p),r,side="right")),len(p)-1)


def draw(b,caps,s,plan,noise,focus=None,alternate=None):
    """Fixed independent uniforms per layer/pair. Branch only at the focus."""
    x = b.copy()
    trace,info = [],None
    total,error = 0.,0.
    for t,layer in enumerate(plan):
        spaces = [pair_space(x,caps,u,v) for u,v in layer]
        active = [j for j,(_,_,n) in enumerate(spaces) if n>1]
        pos = None
        if focus is not None and t==focus[0]:
            if active:
                pos = active[int(focus[1]*len(active))]
            else:
                info = [int(t),-1,0,-1,1.,0.]
        for j,((u,v),(ids,opts,n)) in enumerate(zip(layer,spaces)):
            if n==1:
                assert np.array_equal(opts[0],x[ids,u])
                continue
            diff = s[ids,u]-s[ids,v]
            p = distribution(opts,diff)
            a = sample_index(p,noise[t,j])
            if j==pos:
                others = np.arange(n)!=a
                mass = float(p[others].sum())
                assert abs(mass+p[a]-1)<1e-11
                if alternate is not None:
                    a = int(np.flatnonzero(others)[sample_index(p[others]/mass,alternate)])
                info = [int(t),int(j),len(active),int(a),float(p[a]),mass]
            lp = math.log(p[a])
            error = max(error,abs(lp-(opts[a]@diff-np.logaddexp.reduce(opts@diff))))
            total += lp
            redirect(x,u,v,ids,opts[a])
        check(x,b,caps)
        trace.append(packed(x))
    assert error<1e-8 and len(trace)==5 and np.isfinite(total)
    return dict(trace=trace,lp=total,focus=info,error=float(error))


def paths(b,caps,s,seed,rep,cf=False,train=True):
    plan = schedule(seed,rep)[:5]
    rng = np.random.default_rng([1361 if train else 1362,seed,rep])
    a = rng.random((5,16))
    if not train:
        return [draw(b,caps,s,plan,a)]
    z = rng.random((5,16))
    if not cf:
        return [draw(b,caps,s,plan,noise) for noise in (a,z)]
    focus = (int(rng.integers(5)),rng.random())
    x,y = draw(b,caps,s,plan,a,focus),draw(b,caps,s,plan,a,focus,rng.random())
    t,j,m,k,_,mass = x["focus"]
    assert y["focus"][:3]==[t,j,m] and x["trace"][:t]==y["trace"][:t]
    if m:
        left,right = plan[t][j]
        changed = np.where((unpack(x["trace"][t])!=unpack(y["trace"][t])).any(0))[0]
        assert k!=y["focus"][3] and changed.tolist()==[left,right] and mass>0
    else:
        assert x["trace"]==y["trace"]
    return [x,y]


def replay(b,caps,s,plan,rec):
    """Recompute the on-policy path law, not the proposal law of the alternative."""
    x = b
    total = s.new_zeros(())
    target = rec["focus"]
    local = s.sum()*0.
    for t,layer in enumerate(plan):
        y = unpack(rec["trace"][t])
        assert np.array_equal(x[:,[u for u,v in layer]]+x[:,[v for u,v in layer]],
                              y[:,[u for u,v in layer]]+y[:,[v for u,v in layer]])
        for j,(u,v) in enumerate(layer):
            with torch.set_grad_enabled(target is None or target[:2]==[t,j]):
                lp = log_probability(x,caps,u,v,y,s)
            total = total+lp.detach()
            if target is None:
                local = local+lp
            elif target[:2]==[t,j]:
                assert abs(float(lp.detach().exp())-target[4])<1e-8
                local = lp
        x = y
    err = abs(float(total)-rec["lp"])
    assert err<1e-8
    return local,err


def reward(r):
    return 0. if r["f"] else 1/(1+r["area"]/r["n"])


def multiplier(a):
    if a["focus"] is None:
        return 1.
    _,_,m,_,_,mass = a["focus"]
    return 5*m*mass


def alternatives(b,caps,seed):
    candidates = []
    for g in GROUPS:
        for i,j in combinations(g,2):
            for u in np.flatnonzero(b[i]>b[j]):
                for v in np.flatnonzero(b[i]<b[j]):
                    candidates.append((i,j,u,v))
    ids = np.random.default_rng([1363,seed]).choice(len(candidates),4,replace=False)
    out = []
    for k in ids:
        i,j,u,v = candidates[k]
        x = b.copy()
        x[np.ix_([i,j],[u,v])] ^= 1
        assert np.array_equal(x.sum(0),b.sum(0)) and np.array_equal(x.T@NEED,b.T@NEED)
        check(x,b,caps)
        out.append(x)
    return out


def margin(s,x,y):
    # Score of y minus score of x. Both feasible at their only differing pair.
    return float(np.sum(s*(y.astype(int)-x)))


def validate_math():
    # Expected two-action gradient including exclusion and its importance weight.
    s = torch.tensor([-.8,.4,1.3],dtype=torch.double,requires_grad=True)
    r = torch.tensor([.2,.9,.4],dtype=torch.double)
    p = s.softmax(0)
    truth = torch.autograd.grad(p@r,s)[0]
    q = p.detach()
    g = torch.zeros_like(s)
    for i in range(3):
        for j in range(3):
            if i!=j:
                proposal = q[i]*q[j]/(1-q[i])
                eye = torch.eye(3,dtype=s.dtype)
                g += proposal*(1-q[i])*(r[i]-r[j])*(eye[i]-eye[j])/2
    torch.testing.assert_close(g,truth,rtol=1e-11,atol=1e-12)
    return float((g-truth).abs().max())


def audit():
    for folder,digest,patterns in [(OLD,PRIOR,["*.json"]),(AROOT,PRIOR133,["*.json","*.pt"])]:
        files = sorted(p for glob in patterns for p in folder.rglob(glob))
        text = "".join(f"{p.relative_to(folder).as_posix()} {sha(p)}\n" for p in files)
        assert sha256(text.encode()).hexdigest()==digest
    return validate_math()

def start(model,deadline):
    global sim,folder,index,template,cache,catalog,routes,common,forwards,allowance
    watchdog(deadline-monotonic())
    sim = Simulation(setup(),limit=4750)
    catalog,routes = read_catalog(sim.dll),read_routes(sim.dll)
    index = MODELS.index(model)
    folder = ROOT/str(model)
    folder.mkdir()
    cache,common,forwards,allowance = {},{},0,0
    template = {k:restore(sim,AROOT/str(k)/"A/policy-096.pt").agent.actor for k in MODELS}
    old = read(OLD/"5.json")
    checks = []
    for j in (index,index+2):
        r = old[4*j]
        seed = PREVIOUS[j]
        assert r["seed"]==seed
        with Environment(sim.dll,seed,PERIODS,occupancy=True) as env:
            _,n = env.observe()
            frame = env.resources()
            assert n==0 and sha256(frame.tobytes()).hexdigest()==r["steps"][0]["exogenous"]
            s = r["steps"][0]
            obj = read(OLD/f"space-{seed}.json")
            assert obj["traces"][0][4]["x"]==s["packed"]
            sim.calls += 1
            out = advance(env,SimpleNamespace(action=unpack(s["packed"]),logp=s["lp"]),0,(0,0.))
            assert dict(out,exogenous=s["exogenous"])==s
            checks.append(r)
    return checks,sim.calls,allowance,forwards


def begin(arm):
    global net,opt,tag
    tag = arm
    net = PairPolicy(catalog,routes,MODELS[index],arm)
    opt = torch.optim.Adam([dict(params=net.g.parameters(),lr=.0005),
                            dict(params=[net.stage.weight,net.host.weight,net.node.weight],lr=.005)])
    return layout_digest(net)


def count(n=1):
    global forwards,allowance
    forwards += 1
    allowance += n
    assert allowance<=10000


def context(seed,env):
    obs,n = env.observe()
    frame = env.resources()
    assert n==0
    stamp = sha256(frame.tobytes()).hexdigest()
    if seed not in cache:
        ctx = state(obs,0,frame,0)
        caps = frame[32:96].reshape(2,32).T.astype(np.int64)
        with torch.no_grad():
            count()
            b,lp,_ = decision(template[MODELS[seed%2]],ctx,tuple(map(tuple,caps)),
                              np.random.default_rng([136,seed]))
        cache[seed] = ctx,caps,b,stamp
    assert stamp==cache[seed][3]
    return cache[seed]


def diagnostics(s):
    h = s-s.mean(0)
    return dict(rms=float(np.square(s).mean()**.5),interaction=float(np.square(h).mean()**.5),
                singular=np.linalg.svd(h,compute_uv=False)[:9].tolist())


def proposals(seed,entry,kind):
    ctx,caps,b,stamp = entry
    if kind=="probe":
        return [dict(trace=[packed(x)],lp=None) for x in [b,*alternatives(b,caps,seed)]],{}
    training = kind=="train"
    with torch.no_grad():
        count(2 if training else 4)
        s = net(ctx,b).numpy()
        diag = diagnostics(s)
        assert np.isfinite(s).all() and diag["singular"][net.rank]<1e-8
        if kind=="zero":
            assert not s.any()
        if training:
            return paths(b,caps,s,seed,0,tag.endswith("_cf")),diag
        if kind!="zero":
            margins = []
            for y in alternatives(b,caps,seed):
                count()
                other = net(ctx,y).numpy()
                margins.append([margin(s,b,y),margin(other,b,y)])
            if net.rank==0:
                assert np.max(np.abs(margins))<1e-9
            diag.update(margins=margins)
        return [paths(b,caps,s,seed,j,train=False)[0] for j in range(4)],diag


def collect(seeds,kind):
    groups = []
    size = {"train":4,"probe":1}.get(kind,2)
    for k in range(0,len(seeds),size):
        with ExitStack() as stack:
            pool = stack.enter_context(ThreadPoolExecutor(max_workers=8))
            pending = []
            for seed in seeds[k:k+size]:
                def open_env():
                    e = stack.enter_context(Environment(sim.dll,seed,PERIODS,occupancy=True))
                    return e,context(seed,e)
                env,entry = open_env()
                ctx,caps,b,stamp = entry
                proposed,diag = proposals(seed,entry,kind)
                for j,p in enumerate(proposed):
                    if j:
                        env,_ = open_env()
                    assert sim.calls<sim.limit
                    sim.calls += 1
                    x = unpack(p["trace"][-1])
                    check(x,b,caps)
                    act = SimpleNamespace(action=x,logp=p["lp"])
                    future = pool.submit(advance,env,act,0,(0,0.))
                    pending.append((seed,stamp,packed(b),j,p,diag,future))
            for seed,stamp,ref,j,p,diag,job in pending:
                logs = [dict(job.result(),exogenous=stamp)]
                z = outcome(logs,1)
                assert z.failure is not None and logs[0]["packed"]==p["trace"][-1]
                r = dict(seed=seed,steps=logs,status=z.status,f=z.failure,pending=z.pending,n=z.arrivals,
                         area=z.area,delay=z.delay,base=ref,rep=j,**p)
                if not j:
                    groups.append(dict(seed=seed,diag=diag,rows=[]))
                else:
                    match([groups[-1]["rows"][0]],[r])
                groups[-1]["rows"].append(r)
    return groups


def leading(groups):
    return [g["rows"][0] for g in groups]


def evaluate(kind):
    groups = collect(TEST[index::2] if kind=="probe" else TEST,kind)
    save_json(folder/f"eval-{kind}.json",groups)
    return groups,sim.calls,allowance,forwards


def sample(j):
    global buffer
    seeds = range(FIRST+4*(j-1),FIRST+4*j)
    buffer = collect(list(seeds),"train")
    rows = leading(buffer)
    match(common.setdefault(j,rows),rows)
    if j==1:
        assert all(a["steps"]==b["steps"] and a["trace"]==b["trace"] for a,b in zip(common[j],rows))
    return rows


def update(j):
    global buffer
    opt.zero_grad(set_to_none=True)
    errors = []
    for g in buffer:
        seed = g["seed"]
        ctx,caps,b,_ = cache[seed]
        count(2)
        scores = net(ctx,b)
        plan = schedule(seed,0)[:5]
        x,y = g["rows"]
        assert (x["focus"] is None)==(not tag.endswith("_cf"))
        lp,ex = replay(b,caps,scores,plan,x)
        lq,ey = replay(b,caps,scores,plan,y)
        errors.extend([ex,ey])
        coeff = multiplier(x)*(reward(x)-reward(y))/2
        g["coefficient"] = coeff
        (-coeff*(lp-lq)/len(buffer)).backward()
    norm = float(nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True))
    if norm>0:
        opt.step()
    assert all(torch.isfinite(p).all() for p in net.parameters())
    save_json(folder/f"{tag}-{j:03}.json",dict(groups=buffer,norm=norm,error=max(errors),updated=norm>0))
    del buffer
    if j%24==0:
        path = folder/f"{tag}-{j:03}.pt"
        torch.save(dict(source=version(),model=MODELS[index],arm=tag,batch=j,state=net.state_dict(),
                        optimizer=opt.state_dict(),digest=layout_digest(net)),path)
        obj = torch.load(path,map_location="cpu",weights_only=True)
        net.load_state_dict(obj["state"])
        opt.load_state_dict(obj["optimizer"])
        assert layout_digest(net)==obj["digest"]
    return norm>0,sim.calls,allowance,forwards

def main():
    if not __debug__ or (ROOT/"manifest.json").exists():
        raise RuntimeError("fresh output and assertions required")
    t0 = monotonic()
    guard = watchdog(7800)
    ROOT.mkdir(parents=True,exist_ok=True)
    meta = dict(sha=version(),entry=sha(Path(__file__)),software=software(),prior=PRIOR,
                done=False,calls=0,allowance=0,forwards=0,updates=0,progress=[],initial={},
                expectation_error=audit())

    def record(label,values=None):
        if values:
            for i,name in enumerate(("calls","allowance","forwards"),1):
                meta[name] = sum(v[i] for v in values)
        size = sum(p.stat().st_size for p in ROOT.rglob("*") if p.is_file())
        t = monotonic()-t0
        assert size<980_000_000 and meta["calls"]<=9500 and meta["updates"]<=960
        assert meta["forwards"]<=meta["allowance"]<=20000
        meta.update(size=size,seconds=t)
        line = [label,meta["calls"],meta["allowance"],round(t,1),size]
        meta["progress"].append(line)
        save_json(ROOT/"manifest.json",meta)
        if not label.startswith("train-") or int(label.split("-")[-1])%8==0:
            print(*line,flush=True)

    try:
        record("start")
        with ExitStack() as stack:
            pools = [stack.enter_context(ProcessPoolExecutor(max_workers=1)) for _ in MODELS]

            def pair(fn,*args):
                jobs = [p.submit(fn,*args) for p in pools]
                return [j.result() for j in jobs]

            jobs = [p.submit(start,m,t0+7800) for p,m in zip(pools,MODELS)]
            checks = [j.result() for j in jobs]
            meta["checks"] = [r[0] for r in checks]
            record("verified",checks)
            pair(begin,"eight")
            probes = pair(evaluate,"probe")
            base = leading(sorted(probes[0][0]+probes[1][0],key=lambda z:z["seed"]))
            assert [r["seed"] for r in base]==TEST
            record("probe",probes)

            def test(arm):
                a,b = pair(evaluate,arm)
                for groups in (a[0],b[0]):
                    for j in range(4):
                        match(base,[g["rows"][j] for g in groups])
                if arm=="zero":
                    assert a[0]==b[0]
                record("eval-"+arm,[a,b])

            test("zero")
            for arm in ARMS:
                meta["initial"][arm] = pair(begin,arm)
                assert meta["initial"][arm]==meta["initial"][ARMS[0]]
                for j in range(1,EPOCHS+1):
                    a,b = pair(sample,j)
                    match(a,b)
                    if j==1:
                        assert a==b
                    r = pair(update,j)
                    meta["updates"] += sum(int(o[0]) for o in r)
                    record(f"train-{arm}-{j}",r)
                test(arm)
        assert (meta["calls"],meta["allowance"],meta["forwards"])==(9380,19008,10176)
        meta["done"] = True
        record("done")
    finally:
        guard.cancel()
