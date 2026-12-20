"""Small state-value comparisons on completed REBUILD118 observations."""
from hashlib import sha256
import json
from time import monotonic
import numpy as np
import torch
from torch import nn

from verify_rebuild118 import OUT, ROOT, prior, select

VERSIONS = ("risk", "delay", "shared", "weighted", "clock")
VALUE = ROOT/"value"


def features(key, row, t, x, score):
    # All ordinary features exist before the second action. Append the two
    # audit fields only for the final information diagnostic.
    frame = np.array(t["frame"])
    hist = np.array(t["occupancy"]).reshape(8,32,8)
    total = hist.sum((1,2))
    residual = np.maximum(0., np.array(t["residual"]))
    old = x.sum(1)
    flow = np.array(t["arrivals"]).reshape(8,32,8)
    assert key.split("-")[3] == row["mode"]
    a = [float(row["mode"] == "column"), row["rev"], score.mean(), score.std(),
         frame[:32].mean(), flow.sum((1,2)).mean(), old.sum(), (old == 1).sum(),
         *np.log1p([total[0],total[1],total.mean(),hist[0].sum(0).max(),
                    residual[:32].max(),residual[32:64].max(),residual[64:].max()]),
         np.log1p(t["risk"]["pending"]), t["risk"]["high"]/3600]
    return np.array(a)


def data():
    end = json.loads((OUT/"end.json").read_bytes())
    def read(name):
        return prior.load(OUT/name,end["files"][name])
    plan = read("design.json")
    file = OUT/"scores.npz"
    assert sha256(file.read_bytes()).hexdigest() == end["files"][file.name]
    z = np.load(file)
    assert str(z["sha"]) == plan["sha"] == end["sha"] and end["steps"] == 768
    rows, man, files = prior.source()
    keys = z["keys"].tolist()
    assert keys == list(select(rows))
    feats, risk, latency, levels, seconds = [], [], [], [], []
    for j,k in enumerate(keys):
        t = prior.load(prior.OLD/(k+".json"), files[k+".json"])["end"]
        x = prior.matrix(man,k)
        feats.append(features(k,rows[k],t,x,z["scores"][j]))
        levels.append(plan["actions"][k]["level"])
        for i in range(4):
            rec = read(k+f"-next{i}.json")
            assert rec["sha"] == end["sha"] and rec["key"] == k and rec["i"] == i
            assert rec["first"] == files[k+".json"]
            stop = rec["end"]["risk"]
            risk.append(int(stop["reason"] != 0))
            seconds.append(stop["time"]-7200)
            latency.append(np.nan if risk[-1] else (stop["area"]-t["risk"]["area"])/880200)
    risk, latency = [np.array(x).reshape(96,4) for x in (risk, latency)]
    assert np.array_equal(np.isnan(latency), risk.astype(bool))
    groups = np.array([int(k.split("-")[0]) for k in keys])
    return dict(keys=np.array(keys), group=groups, level=np.array(levels),
        param=z["param"].reshape(96,4,-1), positions=z["positions"].reshape(96,4,-1),
        x=np.stack(feats), risk=risk, latency=latency, seconds=np.array(seconds).reshape(96,4))


def predict(tag, seed, d, tr, hold, filename):
    x = d["x"] if tag == "clock" else d["x"][:,:-2]
    # Keep a fixed numerical floor to avoid magnifying nearly constant inputs.
    x = np.clip((x-x[tr].mean(0))/np.maximum(x[tr].std(0),1e-6),-5.,5.)
    x = torch.from_numpy(x)
    r = torch.tensor(d["risk"][tr],dtype=torch.float64)
    y = torch.tensor(np.nan_to_num(d["latency"][tr]))
    scale = (y.square().sum()/(1-r).sum()).sqrt()
    assert scale > 0
    y = y/scale
    w = torch.ones_like(r)
    if tag == "weighted":
        w = torch.tensor((d["param"][tr]**2).sum(2))
    torch.manual_seed(seed)
    single = tag in ("risk","delay")
    net = nn.Sequential(nn.Linear(x.size(1),16), nn.Tanh(), nn.Linear(16,1 if single else 2))
    opt = torch.optim.Adam(net.parameters(),lr=.01)
    hist = []
    for it in range(200):
        pred = net(x[tr])
        loss = 0.
        if tag != "delay":
            loss = loss+((pred[:,0:1].sigmoid()-r).square()*w).sum()/w.sum()
        if tag != "risk":
            loss = loss+((pred[:, -1:]-y).square()*(1-r)*w).sum()/((1-r)*w).sum()
        assert torch.isfinite(loss)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if it in (0,49,99,149,199):
            hist.append(loss.item())
    with torch.no_grad():
        pred = net(x[hold])
        a = pred[:,0].sigmoid().numpy() if tag != "delay" else None
        # Conditional mean of a nonnegative random variable.
        b = (pred[:,-1]*scale).clamp(min=0).numpy() if tag != "risk" else None
    torch.save(dict(net=net.state_dict(), scale=scale.item(), seed=seed, tag=tag,
                    train=np.flatnonzero(tr).tolist(),history=hist),filename)
    return a,b,hist


def fit(sha):
    start = monotonic()
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    torch.use_deterministic_algorithms(True)
    d = data()
    VALUE.mkdir(parents=True,exist_ok=False)
    assert len(set(d["group"])) == 4
    labels = ["constant","separate","shared","weighted","clock"]
    pred = np.full((5,2,96,2),np.nan)
    logs = {}
    for group in sorted(set(d["group"])):
        test = d["group"] == group
        tr = ~test
        for m in (0,1):
            same = d["x"][:,0] == m
            ref = tr & same
            pred[0,:,test & same,:] = [d["risk"][ref].mean(), np.nanmean(d["latency"][ref])]
        for j, seed in enumerate((11841,11842)):
            for tag in VERSIONS:
                name = f"{group}-{seed}-{tag}.pt"
                assert len(logs)<40 and not (VALUE/name).exists()
                r,y,hist = predict(tag,seed,d,tr,test,VALUE/name)
                k = 1 if tag in ("risk","delay") else labels.index(tag)
                if r is not None:
                    pred[k,j,test,0] = r
                if y is not None:
                    pred[k,j,test,1] = y
                logs[name] = dict(loss=hist, train=int(tr.sum()), test=int(test.sum()))
        print("held out",group,int(test.sum()),len(logs),flush=True)
    assert np.isfinite(pred).all() and len(logs) == 40
    with (VALUE/"results.npz").open("xb") as f:
        np.savez(f,sha=sha,labels=labels,pred=pred,**d)
    prior.save(VALUE/"end.json",dict(sha=sha,seconds=monotonic()-start,updates=8000,
            models=logs, torch=str(torch.__version__), source=sha256((OUT/"end.json").read_bytes()).hexdigest(),
            result=sha256((VALUE/"results.npz").read_bytes()).hexdigest()))
