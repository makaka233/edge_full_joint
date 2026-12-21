"""REBUILD137. A two-action terminal decision with measured returns for both actions."""
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import monotonic, time
from types import SimpleNamespace

import numpy as np
import torch

from agents.deployment.hierarchy import decision, NEED
from training.agent_d_run import (Environment, PERIODS, Simulation, advance, layout_digest,
                                  read_catalog, read_routes, save_json, setup, sha, version)
from training.deployment_feedback import outcome
from training.graph_attention import state
from training.placement_credit import (AROOT, MODELS, PairPolicy, ROOT as OLD, TEST as PREVIOUS,
                                       alternatives, audit, check, match, packed, read, restore,
                                       reward, software, unpack, watchdog)

ROOT = OLD.parent/"REBUILD137"
PRIOR = "4367faa9ec553eb15477ff8ef315feaec1f8a46834f7629a25bdfb8b8fdd1edc"
TRAIN = list(range(137790001,137790385))
TEST = list(range(137791001,137791097))
ARMS = ("one","eight","eight_sign")


def verify():
    audit()
    files = sorted(p for ext in ("*.json","*.pt") for p in OLD.rglob(ext))
    lines = "".join(f"{p.relative_to(OLD).as_posix()} {sha(p)}\n" for p in files)
    assert sha256(lines.encode()).hexdigest()==PRIOR
    z = torch.tensor([-.9,0.,.7],dtype=torch.double,requires_grad=True)
    d = torch.tensor([.15,-.3,.6],dtype=torch.double)
    p = z.sigmoid()
    g, = torch.autograd.grad((d*p).sum(),z)
    err = float((g-d*p.detach()*(1-p.detach())).abs().max())
    assert err<1e-14
    return err


def validate_pair(b,x,caps):
    check(x,b,caps)
    diff = x.astype(int)-b
    assert np.count_nonzero(diff)==4 and not diff.sum(0).any()
    assert (diff!=0).any(0).sum()==(diff!=0).any(1).sum()==2
    assert not (diff.T@NEED).any()
    return diff


def prepare(dll,actors,seed):
    with Environment(dll,seed,PERIODS,occupancy=True) as env:
        obs,n = env.observe()
        assert n==0
        frame = env.resources()
        caps = frame[32:96].reshape(2,32).T.astype(np.int64)
        ctx = state(obs,0,frame,0)
        with torch.no_grad():
            b,_,_ = decision(actors[MODELS[seed%2]],ctx,tuple(map(tuple,caps)),
                             np.random.default_rng([136,seed]))
        check(b,b,caps)
        xs = [b,*alternatives(b,caps,seed)]
        assert len(set(map(packed,xs)))==5
        for x in xs[1:]:
            validate_pair(b,x,caps)
        info = dict(seed=seed,caps=caps.tolist(),stamp=sha256(frame.tobytes()).hexdigest(),
                    visible=[x.tolist() for x in ctx[2:]])
        return info,xs


def measure(dll,info,x):
    with Environment(dll,info["seed"],PERIODS,occupancy=True) as env:
        obs,n = env.observe()
        frame = env.resources()
        assert n==0 and sha256(frame.tobytes()).hexdigest()==info["stamp"]
        assert [v.tolist() for v in state(obs,0,frame,0)[2:]]==info["visible"]
        step = advance(env,SimpleNamespace(action=x,logp=None),0,(0,0.))
        step["exogenous"] = info["stamp"]
        z = outcome([step],1)
        assert z.failure is not None and packed(x)==step["packed"]
        return dict(seed=info["seed"],steps=[step],f=z.failure,n=z.arrivals,
                    area=z.area,delay=z.delay,pending=z.pending,status=z.status)


def collect(meta,record):
    sim = Simulation(setup(),limit=2420)
    actors = {m:restore(sim,AROOT/str(m)/"A/policy-096.pt").agent.actor for m in MODELS}
    refs = {g["seed"]:g["rows"] for m in MODELS
            for g in read(OLD/str(m)/"eval-probe.json")}
    with ThreadPoolExecutor(max_workers=15) as pool:
        def block(seeds,repro=False):
            assert sim.calls+len(seeds)*5<=sim.limit
            jobs = []
            for seed in seeds:
                info,xs = prepare(sim.dll,actors,seed)
                meta["forwards"] += 1
                jobs.append((info,packed(xs[0]),[pool.submit(measure,sim.dll,info,x) for x in xs]))
            for info,base,tasks in jobs:
                seed = info["seed"]
                rows = [dict(j.result(),base=base) for j in tasks]
                sim.calls += len(tasks)
                for j,r in enumerate(rows):
                    match([rows[0]],[r])
                    if repro:
                        old = refs[seed][j]
                        assert all(old[k]==v for k,v in r.items())
                save_json(ROOT/f"{seed}.json",dict(info,rows=rows))
            meta["calls"] = sim.calls

        block(PREVIOUS[:2],True)
        record("verified")
        for name,seeds in (("train",TRAIN),("test",TEST)):
            for start in range(0,len(seeds),3):
                block(seeds[start:start+3])
                record(f"{name}-{start+3}")
    assert sim.calls==2410 and meta["forwards"]==482


def example(seed):
    o = read(ROOT/f"{seed}.json")
    rows = o["rows"]
    assert seed==o["seed"] and len(rows)==5
    ctx = (torch.zeros(0,32,8,2),torch.zeros(22,32),*(torch.tensor(a) for a in o["visible"]))
    xs = [unpack(r["steps"][0]["packed"]) for r in rows]
    b = xs[0]
    diffs = []
    for r,x in zip(rows[1:],xs[1:]):
        match([rows[0]],[r])
        diffs.append(validate_pair(b,x,np.array(o["caps"])))
    d = torch.tensor([reward(r)-reward(rows[0]) for r in rows[1:]])
    return ctx,xs,torch.tensor(np.stack(diffs),dtype=torch.double),d


def choices(seed):
    rng = np.random.default_rng([1371,seed])
    return rng.integers(2,size=4),rng.random(4)


def fit(model,arm,deadline,source):
    watchdog(deadline-monotonic())
    dll = setup()
    net = PairPolicy(read_catalog(dll),read_routes(dll),model,arm)
    out = ROOT/f"{model}-{arm}"
    out.mkdir()
    opt = torch.optim.Adam([dict(params=net.g.parameters(),lr=.0005),
                            dict(params=[net.stage.weight,net.host.weight,net.node.weight],lr=.005)])
    cache = {s:example(s) for s in TRAIN+TEST}
    forwards,steps,history = 0,0,[]
    initial = layout_digest(net)

    def scores(seed,orient):
        nonlocal forwards
        ctx,xs,diffs,_ = cache[seed]
        values = []
        for j,k in enumerate(orient):
            assert forwards<10752
            s = net(ctx,xs[j+1 if k else 0])
            forwards += 1
            values.append((s*diffs[j]).sum())
        z = torch.stack(values)
        p = torch.sigmoid(z)
        with torch.no_grad():
            q = torch.stack((torch.zeros_like(z),z),1).softmax(1)[:,1]
            assert torch.isfinite(z).all() and torch.all((p>0)&(p<1))
            torch.testing.assert_close(p,q,rtol=1e-12,atol=1e-14)
        return z,p

    @torch.no_grad()
    def evaluate(epoch):
        records = []
        for seed in TEST+(TRAIN[:96] if epoch==4 else []):
            ref,u = choices(seed)
            logits,probs = [],[]
            for k in range(2):
                z,p = scores(seed,[k]*4)
                if epoch==0:
                    assert not z.any()
                logits.append(z.tolist())
                probs.append(p.tolist())
            r = np.array(probs)[ref,np.arange(4)]
            records.append(dict(seed=seed,ref=ref.tolist(),u=u.tolist(),p=probs,z=logits,
                                selected=(u<r).astype(int).tolist()))
        save_json(out/f"eval-{epoch}.json",records)

    evaluate(0)
    for epoch in range(4):
        order = np.random.default_rng([1372,epoch]).permutation(TRAIN).tolist()
        for j in range(0,len(order),4):
            opt.zero_grad(set_to_none=True)
            gains = []
            for seed in order[j:j+4]:
                ref = choices(seed)[0]^int(epoch%2)
                _,p = scores(seed,ref)
                d = cache[seed][-1]
                delta = d.sign() if arm.endswith("_sign") else d
                gain = ((p-.5)*delta).mean()
                (-gain/4).backward()
                gains.append(gain.item())
            norm = float(torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True))
            if norm>0:
                opt.step()
                steps += 1
            assert all(torch.isfinite(a).all() for a in net.parameters())
            history.append([epoch+1,j//4+1,norm,sum(gains)/4])
        path = out/f"policy-{epoch+1}.pt"
        digest = layout_digest(net)
        torch.save(dict(source=source,state=net.state_dict(),optimizer=opt.state_dict(),
                        model=model,arm=arm,digest=digest,epoch=epoch+1),path)
        obj = torch.load(path,map_location="cpu",weights_only=True)
        net.load_state_dict(obj["state"])
        opt.load_state_dict(obj["optimizer"])
        assert layout_digest(net)==digest
        evaluate(epoch+1)
        save_json(out/"learning.json",history)
        print(model,arm,epoch+1,steps,forwards,flush=True)
    assert forwards==10752 and steps<=384
    return dict(model=model,arm=arm,initial=initial,updates=steps,forwards=forwards)


def checked_measurements():
    meta = read(ROOT/"manifest.json")
    assert not meta["done"] and not meta["updates"] and meta["progress"][-1][0]=="measured"
    assert (meta["calls"],meta["forwards"])==(2410,482)
    assert meta["sha"]=="c6b85ad8855acb7075c65b3dba0a81fc0217459e"
    assert meta["entry"]=="59ca1297477a40f72eb3cc510419ea7a1e3af9ab727b8b9e4860e25c71fdafb9"
    assert meta["software"]==software() and meta["prior"]==PRIOR and meta["error"]==verify()
    assert not any(p.is_dir() for p in ROOT.iterdir())
    seeds = PREVIOUS[:2]+TRAIN+TEST
    digest = sha256("".join(f"{s}.json {sha(ROOT/f'{s}.json')}\n" for s in seeds).encode()).hexdigest()
    assert digest=="38db1bce23239ad4fd23f150567f988f91a80a25df3405f8002ef378754c5a87"
    for s in seeds:
        obj = read(ROOT/f"{s}.json")
        rows = obj["rows"]
        b = unpack(rows[0]["base"])
        assert len(rows)==5 and s==obj["seed"]
        for r,x in zip(rows,[b,*alternatives(b,np.array(obj["caps"]),s)]):
            assert r["seed"]==s and r["steps"][0]["packed"]==packed(x)
            match([rows[0]],[r])
            z = outcome(r["steps"],1)
            assert (r["f"],r["n"],r["area"])==(z.failure,z.arrivals,z.area)
    meta.update(measurement_sha=meta["sha"],measurement_entry=meta["entry"],measurements=digest,
                sha=version(),entry=sha(Path(__file__)))
    return meta


def main(resume=False):
    if not __debug__ or (ROOT/"manifest.json").exists()!=resume:
        raise RuntimeError("expected fresh output or measured-only recovery with assertions")
    t0 = monotonic()
    ROOT.mkdir(parents=True,exist_ok=True)
    if resume:
        meta = checked_measurements()
        t0 -= meta["seconds"]+max(0.,time()-(ROOT/"manifest.json").stat().st_mtime)
    else:
        meta = dict(sha=version(),entry=sha(Path(__file__)),software=software(),prior=PRIOR,
                    done=False,calls=0,updates=0,forwards=0,progress=[],error=verify())
    guard = watchdog(t0+3600-monotonic())

    def record(label):
        size = sum(p.stat().st_size for p in ROOT.rglob("*") if p.is_file())
        seconds = monotonic()-t0
        assert size<580_000_000 and meta["calls"]<=2420 and meta["updates"]<=2304
        assert meta["forwards"]<=70000 and seconds<3600
        line = [label,meta["calls"],meta["forwards"],round(seconds,1),size]
        meta["progress"].append(line)
        meta.update(size=size,seconds=seconds)
        save_json(ROOT/"manifest.json",meta)
        if len(meta["progress"])%4==0 or label in ("start","verified","measured","done"):
            print(*line,flush=True)

    try:
        if not resume:
            record("start")
            collect(meta,record)
            record("measured")
        else:
            print("verified measured-only recovery",meta["measurements"],flush=True)
        with ProcessPoolExecutor(max_workers=6) as pool:
            jobs = [pool.submit(fit,m,a,t0+3600,meta["sha"]) for m in MODELS for a in ARMS]
            runs = [j.result() for j in jobs]
        for m in MODELS:
            assert len({r["initial"] for r in runs if r["model"]==m})==1
        meta["runs"] = runs
        meta["forwards"] += sum(r["forwards"] for r in runs)
        meta["updates"] = sum(r["updates"] for r in runs)
        assert meta["forwards"]==64994
        meta["done"] = True
        record("done")
    finally:
        guard.cancel()
