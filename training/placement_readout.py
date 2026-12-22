"""Compare the archived pooled interaction with a position-wise GATv2 readout."""
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from training.placement_terminal import (TRAIN, PairPolicy, example, layout_digest,
                                        read_catalog, read_routes, choices)
from training.placement_visibility import (ROOT, OLD, DATA, FRESH, REPLAY, MODELS, archive,
    read, save_json, setup, sha, version, unpack, validate_pair, match, watchdog, digest)

ARMS = ("eight","position")


class PositionPolicy(PairPolicy):
    """Retain the original 16-dimensional representation at each stage and host."""
    def __init__(self,cat,routes,model):
        super().__init__(cat,routes,model,"eight")
        del self.stage,self.host,self.rank

    def forward(self,ctx,b):
        h,_,node,work,link,clock = ctx
        raw = (h,torch.as_tensor(b,dtype=h.dtype),node,work,link,clock)
        z,_ = self.g(self.g.encode(raw),torch.ones(22,32,dtype=torch.bool),32)
        return position_scores(z.permute(1,2,0),self.node)


def position_scores(z,head):
    return 2*(head(z).squeeze(-1)/2).tanh()


def legal_example(seed):
    # Construct evaluation inputs from pre-decision tensors and actions only.
    data = read(DATA/f"{seed}-0.json")
    assert data["seed"]==seed
    ctx = (torch.zeros(0,32,8,2),torch.zeros(22,32),*(torch.tensor(v) for v in data["visible"]))
    xs = [unpack(r["steps"][0]["packed"]) for r in data["rows"]]
    caps = np.asarray(data["caps"])
    diffs = []
    for j,r in enumerate(data["rows"][1:],1):
        match([data["rows"][0]],[r])
        diffs.append(validate_pair(xs[0],xs[j],caps))
    return ctx,xs,torch.tensor(np.stack(diffs),dtype=torch.double)


def policy(cat,routes,model,arm):
    if arm=="position":
        return PositionPolicy(cat,routes,model)
    assert arm=="eight"
    return PairPolicy(cat,routes,model,"eight")


def restore_net(cat,routes,model,arm):
    folder = OLD if arm=="eight" else ROOT
    net = policy(cat,routes,model,arm)
    obj = torch.load(folder/f"{model}-{arm}/policy-4.pt",map_location="cpu",weights_only=True)
    assert obj["model"]==model and obj["arm"]==arm and obj["epoch"]==4
    net.load_state_dict(obj["state"])
    assert layout_digest(net)==obj["digest"]
    return net.eval()


def pair_prob(z):
    p = z.sigmoid()
    with torch.no_grad():
        q = torch.stack((torch.zeros_like(z),z),1).softmax(1)[:,1]
        assert torch.isfinite(z).all() and torch.all((p>0)&(p<1))
        torch.testing.assert_close(p,q,rtol=1e-12,atol=1e-14)
    return p


class Counter:
    def __init__(self,limit):
        self.calls = 0
        self.limit = limit

    def forward(self,model,entry,ref):
        ctx,xs,diffs = entry[:3]
        z = []
        for j,k in enumerate(ref):
            assert self.calls<self.limit
            self.calls += 1
            s = model(ctx,xs[j+1 if k else 0])
            z.append((s*diffs[j]).sum())
        z = torch.stack(z)
        return z,pair_prob(z)

    @torch.no_grad()
    def predictions(self,model,cache,seeds):
        records = []
        for seed in seeds:
            ref,u = choices(seed)
            out = [self.forward(model,cache[seed],[k]*4) for k in range(2)]
            z = torch.stack([v[0] for v in out]).numpy()
            p = torch.stack([v[1] for v in out]).numpy()
            picked = (u<p[ref,np.arange(4)]).astype(int)
            records.append(dict(seed=seed,ref=ref.tolist(),u=u.tolist(),z=z.tolist(),
                                p=p.tolist(),selected=picked.tolist()))
        return records


def preflight():
    archive()
    dll = setup()
    return read_catalog(dll),read_routes(dll)


def fit():
    start = monotonic()
    assert not (ROOT/"fit.json").exists()
    measured = read(ROOT/"measured.json")
    assert measured["calls"]>=480
    guard = watchdog(1100)
    cat,routes = preflight()
    cache = {s:example(s) for s in TRAIN+REPLAY}
    meter = Counter(23040)
    meta = dict(sha=version(),entry=sha(Path(__file__)),initial={},updates=0,forwards=0,
                seconds=0,done=False)
    nets = {}
    for m in MODELS:
        net = PositionPolicy(cat,routes,m)
        pooled = PairPolicy(cat,routes,m,"eight")
        assert layout_digest(net.g)==layout_digest(pooled.g)
        meta["initial"][m] = layout_digest(net.g)
        nets[m] = net
        earlier = restore_net(cat,routes,m,"eight")
        records = meter.predictions(earlier,cache,REPLAY)
        assert records==read(OLD/f"{m}-eight/eval-4.json")[:96]
        initial = meter.predictions(net,cache,REPLAY)
        assert all(not np.any(x["z"]) for x in initial)
    print("verified both archived models and neutral initialization",meter.calls,flush=True)
    for m,net in nets.items():
        out = ROOT/f"{m}-position"
        out.mkdir()
        opt = torch.optim.Adam([dict(params=net.g.parameters(),lr=.0005),
                                dict(params=net.node.parameters(),lr=.005)])
        hist = []
        for e in range(4):
            order = np.random.default_rng([1372,e]).permutation(TRAIN).tolist()
            for j in range(0,384,4):
                opt.zero_grad(set_to_none=True)
                gains = []
                for seed in order[j:j+4]:
                    _,p = meter.forward(net,cache[seed],choices(seed)[0]^(e%2))
                    gain = ((p-.5)*cache[seed][-1]).mean()
                    (-gain/4).backward()
                    gains.append(gain.item())
                norm = float(torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True))
                if norm>0:
                    assert meta["updates"]<768
                    opt.step()
                    meta["updates"] += 1
                assert all(torch.isfinite(w).all() for w in net.parameters())
                hist.append([e+1,j//4+1,norm,sum(gains)/4])
            path = out/f"policy-{e+1}.pt"
            torch.save(dict(model=m,arm="position",epoch=e+1,source=meta["sha"],
                            state=net.state_dict(),optimizer=opt.state_dict(),digest=layout_digest(net)),path)
            obj = torch.load(path,map_location="cpu",weights_only=True)
            net.load_state_dict(obj["state"])
            opt.load_state_dict(obj["optimizer"])
            assert layout_digest(net)==obj["digest"]
            save_json(out/"learning.json",hist)
            save_json(out/f"eval-{e+1}.json",meter.predictions(net,cache,REPLAY))
            meta.update(forwards=meter.calls,seconds=monotonic()-start)
            save_json(ROOT/"fit.json",meta)
            print(m,e+1,meta["updates"],meter.calls,round(meta["seconds"],1),flush=True)
        save_json(out/"train.json",meter.predictions(net,cache,TRAIN[:96]))
    assert meter.calls==23040
    meta.update(done=True,forwards=meter.calls,seconds=monotonic()-start)
    save_json(ROOT/"fit.json",meta)
    guard.cancel()


def evaluate():
    start = monotonic()
    data,fit_log = [read(ROOT/f"{key}.json") for key in ("measured","fit")]
    assert data["done"] and fit_log["done"] and not (ROOT/"manifest.json").exists()
    used = data["seconds"]+fit_log["seconds"]
    guard = watchdog(3300-used)
    assert digest(DATA,DATA.iterdir())==data["digest"]
    cat,routes = preflight()
    cache = {seed:legal_example(seed) for seed in FRESH}
    meter = Counter(12288)
    for m in MODELS:
        for arm in ARMS:
            net = restore_net(cat,routes,m,arm)
            save_json(ROOT/f"{m}-{arm}.json",meter.predictions(net,cache,FRESH))
            print(m,arm,meter.calls,flush=True)
    size = sum(p.stat().st_size for p in ROOT.rglob("*") if p.is_file())
    total = data["forwards"]+fit_log["forwards"]+meter.calls
    assert total==35712 and size<590_000_000 and used+monotonic()-start<3300
    save_json(ROOT/"manifest.json",dict(sha=version(),measured=data["sha"],fit=fit_log["sha"],
              calls=data["calls"],updates=fit_log["updates"],forwards=total,size=size,
              seconds=used+monotonic()-start,done=True))
    guard.cancel()
