"""Analysis of saved out-of-scene predictions and score vectors, no forward passes."""
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import numpy as np

BASE = Path("runs/results/REBUILD118")
VALUE = BASE/"value"


def load():
    meta = json.loads((VALUE/"end.json").read_bytes())
    file = VALUE/"results.npz"
    assert meta["result"] == sha256(file.read_bytes()).hexdigest()
    assert meta["source"] == sha256((BASE/"r1/end.json").read_bytes()).hexdigest()
    source = json.loads((BASE/"r1/end.json").read_bytes())
    assert len(source["files"]) == 386 and source["steps"] == 768
    for name, digest in source["files"].items():
        assert sha256((BASE/"r1"/name).read_bytes()).hexdigest() == digest
    assert meta["updates"] == 8000
    with np.load(file) as f:
        d = dict(f)
    assert len(meta["models"]) == 40 and str(d["sha"]) == meta["sha"]
    r, y = d["risk"], d["latency"]
    pred, labels = d["pred"], d["labels"].tolist()
    assert np.array_equal(np.isnan(y),r.astype(bool)) and np.isfinite(pred).all()
    assert len(set(d["keys"])) == 96
    np.testing.assert_array_equal(pred[0,0],pred[0,1])
    for test in sorted(set(d["group"])):
        for mode in [0,1]:
            same = d["x"][:,0] == mode
            tr = (d["group"] != test) & same
            idx = (d["group"] == test) & same
            ref = [r[tr].mean(),np.nanmean(y[tr])]
            np.testing.assert_allclose(pred[0,0,idx],np.tile(ref,(idx.sum(),1)))
    return d


def subsets(d):
    yield "all", np.ones(96,bool)
    for level in ("high","middle","low"):
        yield level, d["level"] == level
    for mode,i in [("tree",0),("column",1)]:
        yield mode, d["x"][:,0] == i
    for group in sorted(set(d["group"])):
        yield str(group), d["group"] == group
    k = d["risk"].sum(1)
    yield "mix", (k > 0)&(k < 4)
    yield "no_stop", k == 0
    yield "all_stop", k == 4


def quality(d):
    r, y = d["risk"], d["latency"]
    out = {}
    for key, a in subsets(d):
        if not a.any():
            continue
        full = np.isfinite(y[a])
        z = dict(states=int(a.sum()), outcomes=np.bincount(r[a].sum(1),minlength=5).tolist(),
                 fail=int(r[a].sum()), complete=int(full.sum()),
                 risk_spread=float(r[a].var(axis=1,ddof=1).mean()))
        if full.any():
            z.update(q=np.quantile(y[a][full],[0,.25,.5,.75,1]).tolist(), mean=float(np.nanmean(y[a])))
        for tag, pred in zip(d["labels"],d["pred"]):
            res = {}
            for i in range(2):
                p = pred[i,a,0,None]
                mu = pred[i,a,1,None]
                res[str(i)] = [float(np.mean((r[a]-p)**2)),
                                float(np.sqrt(np.nanmean((y[a]-mu)**2))) if full.any() else None,
                                float(np.mean(p))]
            z[tag] = res
        z["others_risk"] = float(np.mean((r[a]-(r[a].sum(1,keepdims=True)-r[a])/3)**2))
        n = full.sum(1,keepdims=True)-full.astype(int)
        selected = full & (n > 0)
        mu = (np.nansum(y[a],axis=1,keepdims=True)-np.nan_to_num(y[a]))/np.maximum(1,n)
        z["others_delay_n"] = int(selected.sum())
        if selected.any():
            z["delay_spread"] = float(np.average(
                [np.var(row[np.isfinite(row)],ddof=1) for row in y[a] if np.isfinite(row).sum()>1],
                weights=[int(row.sum()) for row in full if row.sum()>1]))
            z["others_delay_rmse"] = float(np.sqrt(np.mean((y[a]-mu)[selected]**2)))
            z["shared_same_rmse"] = float(np.mean([np.sqrt(np.mean(
                (y[a]-d["pred"][2,i,a,1,None])[selected]**2)) for i in range(2)]))
        out[key] = z
    return out


def axis(d, field):
    g = d[field]
    if field == "positions":
        return np.ones((96,704))/np.sqrt(704)
    x = g-g.mean(1,keepdims=True)
    keys = [k.split("-") for k in d["keys"]]
    axes = []
    for i,k in enumerate(keys):
        subset = [j for j,h in enumerate(keys) if h[0]!=k[0] and h[1]==k[1] and h[3]==k[3]]
        assert len(subset) > 0
        a = x[subset].reshape(-1,x.shape[-1])
        b = a[:,-1] @ a
        axes.append(b/np.linalg.norm(b))
    return np.stack(axes)


def variables(d):
    r, y = d["risk"], d["latency"]
    c = d["pred"][0,0,:,1]
    target = np.stack([-r.astype(float), np.where(r,0.,c[:,None]-y)],axis=2)
    yield "zero",target,None
    for tag, pred in zip(d["labels"], d["pred"]):
        p, mu = pred[:,:,0],pred[:,:,1]
        yield str(tag),target,np.stack([-p,(1-p)*(c-mu)],axis=-1)
    yield "others",target,None


def estimate(g, target, tag, baseline, ix):
    a = target[:,ix,:]
    if tag == "others":
        b = (a.sum(axis=1,keepdims=True)-a)/(len(ix)-1)
        y = (a-b)[None]
    elif baseline is None:
        y = a[None]
    else:
        y = a[None]-baseline[:,:,None,:]
    result = np.einsum("snht,nhp->sntp", y, g[:,ix])/len(ix)
    return np.broadcast_to(result,(2,*result.shape[1:]))


def direction(u,v,seed_count=2):
    uv = (u*v).sum(-1)
    n1,n2 = np.linalg.norm(u,axis=-1),np.linalg.norm(v,axis=-1)
    ok = (n1>1e-10)&(n2>1e-10)
    cos = uv[ok]/(n1[ok]*n2[ok])
    return dict(defined=float(ok.sum()/seed_count), positive=float((uv[ok]>0).sum()/seed_count),
                median=float(np.median(cos)) if cos.size else None,
                inner=float(uv.mean()), variance2=float(((u-v)**2).sum(-1).mean()/2))


def analyze(d):
    out, shape = {}, {}
    pairs = [((0,k), tuple(j for j in (1,2,3) if j!=k)) for k in (1,2,3)]
    for field in ("param","positions"):
        g = d[field]
        axes = axis(d,field)
        dev = g-g.mean(1,keepdims=True)
        for m in (0,1):
            sub = d["x"][:,0]==m
            shape[f"{field}-{m}"] = float(np.sum((dev[sub]*axes[sub,None,:]).sum(-1)**2)/
                                             np.sum(dev[sub]**2))
        for tag, target, b in variables(d):
            halves = np.stack([[estimate(g,target,tag,b,ix) for ix in two] for two in pairs])
            whole = estimate(g,target,tag,b,[0,1,2,3])
            # split, part, network seed, state, target, parameter
            for name, a in subsets(d):
                if not a.any():
                    continue
                v = halves[:,:,:,a]
                u,w = v[:,0],v[:,1]
                joint = (u[:,:,:,0]*w[:,:,:,1]).sum(-1)
                joint2 = (w[:,:,:,0]*u[:,:,:,1]).sum(-1)
                dest = dict(cross=float((joint+joint2).mean()/2))
                for t,label in enumerate(("risk","delay")):
                    x,y = u[:,:,:,t],w[:,:,:,t]
                    ax = axes[a]
                    proj_x,proj_y = (x*ax).sum(-1),(y*ax).sum(-1)
                    info = direction(x,y)
                    info["first"] = direction(x[0],y[0])
                    info["seeds"] = [direction(x[:,i:i+1],y[:,i:i+1],1) for i in range(2)]
                    info["parallel"] = direction(proj_x[...,None],proj_y[...,None])
                    info["residual"] = direction(x-proj_x[...,None]*ax,y-proj_y[...,None]*ax)
                    info["variance4"] = float((whole[:,a,t]**2).sum(-1).mean()-info["inner"])
                    if tag!="others":
                        assert np.isclose(info["variance4"],info["variance2"]/2,atol=1e-7)
                    dest[label] = info
                out[f"{field}-{tag}-{name}"] = dest
    return out, shape


def retrospective(d):
    # Descriptive cross-check against previously documented matched histories.
    oldfile = BASE.parent/"REBUILD117/r1-summary.json"
    assert sha256(oldfile.read_bytes()).hexdigest() == "6eb95dbb2bbda174129ade5722046434065b0002cb378a390797d468835cad5b"
    old = json.loads(oldfile.read_bytes())["physical"]
    idx = {k:i for i,k in enumerate(d["keys"])}
    flags = {}
    for case in old:
        i = idx[case["a"]]
        assert d["level"][i]=="high"
        if d["risk"][i].sum()==4:
            np.testing.assert_allclose(d["seconds"][i], case["earliest"], atol=1e-6,rtol=0)
        flags.setdefault(case["pattern"],[]).append(int(d["risk"][i].sum()))
    design = json.loads((BASE/"r1/design.json").read_bytes())
    summary = {}
    for k in ["116790001-11501-1-tree-5","116790004-11501-1-column-4"]:
        i = idx[k]
        first = json.loads((BASE.parent/"REBUILD116/r1"/(k+".json")).read_bytes())["end"]
        row = []
        for j in range(4):
            end = json.loads((BASE/"r1"/(k+f"-next{j}.json")).read_bytes())["end"]
            n = end["report"]["arrived"]-first["report"]["arrived"]
            row.append(dict(seconds=float(d["seconds"][i,j]), risk=end["risk"]["reason"],
                            pending=end["report"]["pending"], arrivals=n,
                            seconds_per_arrival=None if d["risk"][i,j] else float(d["latency"][i,j]*880200/n)))
        summary[k] = row
    records = [v["packed"] for group in design["actions"].values() for v in group["choices"]]
    return dict(cases=summary,unique=len(set(records)),
                transitions={k:np.bincount(x,minlength=5).tolist() for k,x in flags.items()},
                spread100=int(np.sum(np.ptp(d["latency"],axis=1)>100)))


if __name__ == "__main__":
    if not __debug__:
        raise ValueError("requires assertions")
    d = load()
    grad, share = analyze(d)
    print(json.dumps(dict(quality=quality(d), gradient=grad, share=share, prior=retrospective(d)),
                     ensure_ascii=True, allow_nan=False, indent=2))
