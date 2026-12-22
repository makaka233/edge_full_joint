"""REBUILD139. Train on the old archive, then evaluate sealed checkpoints."""
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from training.placement_flow import DATA, ROOT, TRAIN, TEST, archive, prev, save
from training.placement_flow_net import FlowNet, losses, probability, difference
from training.placement_readout import (restore_net, Counter, layout_digest, choices,
                                        read_catalog, read_routes, legal_example)
from training.placement_terminal import reward

ARMS = ("return","flow","sharing")
SEEDS = (12401,12402,12403)
EPOCHS = 16


def visible(data):
    xs = np.stack([prev.unpack(r["steps"][0]["packed"]) for r in data["rows"]])
    node,work,link,clock = map(np.asarray,data["visible"])
    assert not (node[:,3:].any() or link.any() or clock.any())
    assert xs.shape==(5,22,32) and xs.sum(2).min()>0
    for b in xs[1:]:
        prev.validate_pair(xs[0],b,np.array(data["caps"]))
    return xs,node[:,0]*30,work


def targets(data,counts,bw):
    _,cpu,work = visible(data)
    rate = counts["dispatch"]/7200
    load = np.concatenate([(rate*work[None,:,:1]).sum(1)/cpu,
                           (counts["hops"]*work[None,:,1:]*100).sum(1)/(7200*bw)],1)
    shared = counts["shared"]/7200
    extra = np.log1p(np.maximum(0,counts["residence"]-counts["busy"])/7200)
    return np.array([reward(r) for r in data["rows"]]),rate,load,shared,extra


def training_case(s,bw):
    old = prev.read(prev.DATA/f"{s}-0.json")
    obs = visible(old)
    ys = []
    for i in range(4 if s in prev.REPLAY else 1):
        data = prev.read(prev.DATA/f"{s}-{i}.json")
        assert data["seed"]==s and data["flow"]==prev.stream(s,i)
        assert data["visible"]==old["visible"]
        assert not any(r["f"] for r in data["rows"])
        for j,r in enumerate(data["rows"]):
            prev.match([data["rows"][0]],[r])
            assert r["steps"][0]["packed"]==old["rows"][j]["steps"][0]["packed"]
        with np.load(prev.DATA/f"{s}-{i}.npz") as f:
            ys.append(targets(data,f,bw))
    return (*obs,*(np.mean(a,0) for a in zip(*ys)))


def tensors(cases):
    return tuple(torch.tensor(np.stack(v),dtype=(torch.bool if i==0 else
                        torch.float64 if i==3 else torch.float32)) for i,v in enumerate(zip(*cases)))


def batch(net,x,cpu,work):
    n,k = x.shape[:2]
    output = net(x.flatten(0,1),cpu.repeat_interleave(k,0),work.repeat_interleave(k,0))
    assert all(torch.isfinite(v).all() for v in output)
    y = tuple(v.unflatten(0,(n,k)) for v in output)
    assert torch.all(y[1][~x]==0)
    return y


def fit_one(cat,paths,seed,arm,cache):
    start = monotonic()
    net = FlowNet(cat,paths,seed)
    out = ROOT/f"{seed}-{arm}"
    out.mkdir()
    params = [dict(params=[net.entry],lr=.008),
              dict(params=[*net.edge.parameters(),*net.attn.parameters()],lr=.004),
              dict(params=net.share.parameters(),lr=.008),
              dict(params=net.head.parameters(),lr=.015)]
    opt = torch.optim.Adam(params)
    hist = []
    log = dict(sha=prev.version(),initial=layout_digest(net),updates=0,forwards=0,
               model=seed,arm=arm,history=hist,done=False)
    for e in range(EPOCHS):
        order = np.random.default_rng([1391,e]).permutation(len(TRAIN))
        stats = []
        for ids in order.reshape(-1,8):
            x,cpu,work,*y = (v[ids] for v in cache)
            opt.zero_grad(set_to_none=True)
            assert log["updates"]<960 and log["forwards"]<38400
            pred = batch(net,x,cpu,work)
            log["forwards"] += x.numel()//704
            if not log["updates"]:
                assert not pred[0].any()
            pg,flow,sharing = losses(pred,y)
            loss = 5*pg
            if arm!="return":
                loss = loss+flow
            if arm=="sharing":
                loss = loss+sharing
            loss.backward()
            norms = [torch.nn.utils.clip_grad_norm_(group["params"],1.,error_if_nonfinite=True)
                     for group in params]
            with torch.no_grad():
                z,p = probability(pred[0])
                hit = .5+((p-.5)*difference(y[0]).sign()).mean()
                stats.append([float(a) for a in (pg,flow,sharing,hit,*norms)])
            opt.step()
            log["updates"] += 1
        log["seconds"] = monotonic()-start
        hist.append(np.mean(stats,0).tolist())
        save(out/"training.json",log)
        print(seed,arm,e+1,*np.round(hist[-1][:4],6),round(log["seconds"],2),flush=True)
    assert log["updates"]==960 and log["forwards"]==38400
    log.update(digest=layout_digest(net),done=True)
    torch.save(dict(state=net.state_dict(),digest=log["digest"]),out/"policy.pt")
    log["file"] = prev.sha(out/"policy.pt")
    save(out/"training.json",log)


def fit(seed):
    assert seed in SEEDS
    torch.set_default_dtype(torch.float32)
    dll = prev.configure()
    cat,paths = read_catalog(dll),read_routes(dll)
    cache = tensors([training_case(s,cat.links[:,2]) for s in TRAIN])
    for arm in ARMS:
        fit_one(cat,paths,seed,arm,cache)


def old_inputs(item):
    xs,_,_ = visible(item)
    ctx = (torch.zeros(0,32,8,2),torch.zeros(22,32),*(torch.tensor(v) for v in item["visible"]))
    diffs = xs[1:].astype(int)-xs[0]
    return ctx,xs,torch.tensor(diffs,dtype=torch.double)


def records(scores):
    z,p = probability(scores)
    result = []
    for s,row,q in zip(TEST,z,p):
        ref,u = choices(s)
        picked = (u<q.numpy()).astype(int)
        result.append(dict(seed=s,ref=ref.tolist(),u=u.tolist(),selected=picked.tolist(),
                           p=[q.tolist()]*2,z=[row.tolist()]*2))
    return result


@torch.no_grad()
def evaluate(start):
    assert not (ROOT/"manifest.json").exists()
    log = prev.read(ROOT/"measured.json")
    assert log["done"] and log["digest"]==prev.digest(DATA,DATA.iterdir())
    runs = {}
    for seed in SEEDS:
        for arm in ARMS:
            key = f"{seed}-{arm}"
            rec = prev.read(ROOT/key/"training.json")
            assert rec["done"] and rec["file"]==prev.sha(ROOT/key/"policy.pt")
            assert rec["initial"]==runs.get(f"{seed}-return",rec)["initial"]
            runs[key] = rec
    dll = prev.configure()
    cat,routes = read_catalog(dll),read_routes(dll)
    probe = prev.REPLAY[75:76]
    meter = Counter(6160)
    items = {s:prev.read(DATA/f"{s}-0.json") for s in TEST}
    context = {s:old_inputs(d) for s,d in items.items()}
    for m in prev.MODELS:
        old = restore_net(cat,routes,m,"eight")
        replay = meter.predictions(old,{s:legal_example(s) for s in probe},probe)
        assert replay==prev.read(prev.OLD/f"{m}-eight/eval-4.json")[75:76]
        save(ROOT/f"{m}-eight.json",meter.predictions(old,context,TEST))
        print(m,"eight",meter.calls,flush=True)
    torch.set_default_dtype(torch.float32)
    xs = tensors([visible(items[s]) for s in TEST])
    count = 0
    for key,rec in runs.items():
        net = FlowNet(cat,routes,rec["model"])
        chk = torch.load(ROOT/key/"policy.pt",map_location="cpu",weights_only=True)
        net.load_state_dict(chk["state"])
        assert layout_digest(net)==chk["digest"]==rec["digest"]
        net.eval()
        saved = []
        for i in range(0,len(TEST),8):
            pred = batch(net,*(v[i:i+8] for v in xs))
            count += pred[0].numel()
            saved.append(pred)
        scores,rate,load,shared,extra = [torch.cat(parts) for parts in zip(*saved)]
        save(ROOT/f"{key}.json",records(scores))
        np.savez_compressed(ROOT/key/"predict.npz",scores=scores.numpy(),dispatch=rate.numpy(),
                            load=load.numpy(),shared=shared.numpy(),extra=extra.numpy())
        print(key,count,flush=True)
    size = sum(p.stat().st_size for p in ROOT.rglob("*") if p.is_file())
    updates = sum(r["updates"] for r in runs.values())
    total = log["forwards"]+meter.calls+sum(r["forwards"] for r in runs.values())+count
    assert updates==8640 and total==369427 and size<990_000_000
    save(ROOT/"manifest.json",dict(sha=prev.version(),measured=log["sha"],fit={r:a["sha"]
        for r,a in runs.items()},calls=log["calls"],forwards=total,updates=updates,size=size,
        seconds=monotonic()-start,done=True))


def run(args):
    start = prev.read(ROOT/"start.json")["start"]
    left = 6000-(monotonic()-start)
    assert left>0
    guard = prev.watchdog(left)
    prev.setup()
    archive()
    if len(args)==2 and args[0]=="fit":
        fit(int(args[1]))
    elif args==["evaluate"]:
        evaluate(start)
    else:
        raise ValueError(args)
    guard.cancel()
