"""REBUILD117. Read completed records only, no simulation or model evaluation."""
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import json
import numpy as np

BASE = Path("runs/results/REBUILD116")
OUT = Path("runs/results/REBUILD117")
SRC = "3337522629754a7adfeb970a679df07463e78ec087110d04384f3239a99d4f3f"
NAMES = ["risk", "risk_pending", "duration", "hit", "observed", "full_pairs"]


def read(path, digest=None):
    raw = path.read_bytes()
    if digest:
        assert sha256(raw).hexdigest() == digest
    return json.loads(raw)


def inputs():
    src = read(BASE/"r1-summary.json", SRC)
    end = read(BASE/"r1/end.json", src["source"])
    rows = {}
    for v in src["rows"]:
        k = "-".join(str(v[s]) for s in ("seed", "init", "rev", "mode", "j"))
        first = read(BASE/"r1"/(k+".json"), end["files"][k+".json"])["end"]
        stop = first["risk"]
        assert v["risk"] == stop["reason"] and v["pending"] == stop["pending"]
        high = stop["high"]/3600.
        assert stop["reason"] in (0, 2) and 0 <= high <= 1.000001
        rows[k] = dict(v, high=stop["high"], area=stop["area"],
                       labels=[-float(bool(v["risk"])), -float(bool(v["risk"]) or v["pending"] >= 73350),
                               -high, float(v["hit"]), -stop["area"]/880200, -stop["area"]/880200])
    return rows


def paired(rows):
    root = OUT/"r2"
    end = read(root/"end.json")
    def item(f):
        return read(root/f, end["files"][f])
    cfg = item("design.json")
    assert cfg["source"] == SRC and end["sha"] == cfg["sha"]
    results = {}
    for i, (x, y) in enumerate(cfg["tasks"]):
        z = item(f"{i:03}.json")
        assert (z["a"], z["b"], z["sha"]) == (x, y, end["sha"])
        risk, rep = z["end"]["risk"], z["end"]["report"]
        dt = rep["time"]-7200
        results[x, y] = dict(risk=risk["reason"], seconds=dt, pending=rep["pending"],
                             high=risk["high"], area=risk["area"]-rows[x]["area"],
                             arrivals=rep["arrived"]-rows[x]["arrived"])
    cases = []
    for a, b in cfg["pairs"].items():
        r = rows[a]
        assert r["pending"] >= 73350 and not r["risk"] and rows[b]["hit"]
        aa, ab, bb = results[a,a], results[a,b], results[b,b]
        pattern = "".join(str(int(bool(k["risk"]))) for k in (aa, ab, bb))
        for first, z in ((a, aa), (a, ab), (b, bb)):
            assert z["risk"] in (0, 2)
            if z["risk"] == 2:
                assert z["seconds"] >= 3600-rows[first]["high"]-1e-6
        cases.append(dict(a=a, b=b, seed=r["seed"], mode=r["mode"], high=r["high"],
                          pending=r["pending"], earliest=3600-r["high"], pattern=pattern,
                          aa=aa, ab=ab, bb=bb))
    assert len(cases) == 40 and len(results) == 108
    return cases


def cosine(a, b):
    z = np.linalg.norm(a)*np.linalg.norm(b)
    return float(a@b/z) if z > 1e-18 else None


def describe(cos):
    vals = [v for v in cos if v is not None]
    return dict(n=len(cos), defined=len(vals), positive=sum(v > 0 for v in vals),
                q=np.quantile(vals, [0, .25, .5, .75, 1]).tolist() if vals else [])


def estimates(g, target, ok):
    # Pair U-statistic. On all rows identical to leave-one-out centering.
    i, j = np.triu_indices(len(g), 1)
    diff = target[i]-target[j]
    diff[:, -1] *= ok[i] & ok[j]
    estimate = diff.T @ (g[i]-g[j])/(2*len(i))
    coef = (target-target.mean(0))/(len(g)-1)
    np.testing.assert_allclose(estimate[:-1], (coef.T @ g)[:-1], atol=1e-10, rtol=1e-9)
    return estimate


def audit(rows):
    path = OUT/"gradient"
    end = read(path/"end.json")
    assert end["source"] == SRC and end["backward"] == 384
    z = np.load(path/"scores.npz")
    assert str(z["sha"]) == end["sha"]
    idx = {k:i for i,k in enumerate(z["keys"])}
    assert set(idx) == set(rows)
    mats = {k:z[k] for k in ["param", "positions"]}
    records = defaultdict(list)
    for k in sorted(rows):
        records[k.rsplit("-", 1)[0]].append(k)
    splits = [((0,)+ij, tuple(k for k in range(1, 6) if k not in ij))
              for ij in combinations(range(1, 6), 2)]
    assert splits[0] == ((0,1,2),(3,4,5))
    out = {}
    for method in ("tree", "column"):
        sets = [q for q in records.values() if rows[q[0]]["mode"] == method]
        assert len(sets) == 32
        full = np.array([[not rows[k]["risk"] for k in q] for q in sets])
        labels = np.array([[rows[k]["labels"] for k in q] for q in sets])
        seed = np.array([rows[q[0]]["init"] for q in sets])
        for kind, mat in mats.items():
            gs = np.array([[mat[idx[k]] for k in q] for q in sets])
            def est(indices):
                return np.array([estimates(x[list(indices)], y[list(indices)], w[list(indices)])
                                 for x,y,w in zip(gs,labels,full)])
            six = est(range(6))
            # First axis split, second side, then group, signal, parameter.
            halves = np.array([[est(u), est(v)] for u,v in splits])
            pooled = np.stack([halves[:,:,seed == s].mean(2) for s in sorted(set(seed))], axis=2)
            for j, name in enumerate(NAMES):
                def dirs(h):
                    return [[cosine(x, y) for x,y in zip(lo[:,j], hi[:,j])] for lo,hi in h]
                within, shared = dirs(halves), dirs(pooled)
                flat = lambda x: [v for part in x for v in part]
                contribution = []
                for i,q in enumerate(sets):
                    weights = labels[i,:,j]
                    mask = full[i] if j == len(NAMES)-1 else np.ones(6, bool)
                    mean = weights[mask].mean() if mask.any() else 0.
                    # Sum of squared individual contributions to six-draw estimate.
                    size = np.sum(gs[i]**2, axis=1)*((weights-mean)*mask*mask.sum()/30)**2
                    for k, mag in zip(q, size):
                        row = rows[k]
                        contribution.append((float(mag), "risk" if row["risk"] else
                            "hit" if row["hit"] else "over100" if row["y"] > 100 else "other"))
                denom = sum(t[0] for t in contribution)
                share = {k: sum(t for t,c in contribution if c == k)/denom if denom else None
                         for k in ("risk", "hit", "over100", "other")}
                result = dict(active=int((np.linalg.norm(six[:,j],axis=1)>1e-10).sum()),
                              main=describe(within[0]), all=describe(flat(within)), share=share,
                              main_pool=shared[0], pool=describe(flat(shared)),
                              by_init=[describe(list(y)) for y in zip(*shared)])
                out[f"{method}-{kind}-{name}"] = result
            # Agreement on held-out risk, not an observed policy improvement.
            for j, name in enumerate(NAMES):
                test = [cosine(x[j], y[0]) for halves2 in pooled for l in (0,1)
                        for x,y in zip(halves2[l], halves2[1-l])]
                out[f"{method}-{kind}-{name}"]["held_risk"] = describe(test)
    return out


def shared_direction():
    # Post-hoc diagnostic on saved derivatives, not a trained model.
    z = np.load(OUT/"gradient/scores.npz")
    out = {}
    for mode in ("tree", "column"):
        for seed in range(11501,11505):
            choose = [i for i,k in enumerate(z["keys"]) if k.split("-")[1] == str(seed)
                      and k.split("-")[3] == mode]
            choose.sort(key=lambda i:str(z["keys"][i]))
            assert len(choose) == 48
            for field in ("param", "positions"):
                x = z[field][choose].reshape(4,2,6,-1)
                x = (x-x.mean(2,keepdims=True)).reshape(4,12,-1)
                t = x[:,:,-1] if field == "param" else x.sum(2)
                # Fit one vector on the other three scenes and test on one.
                errs, norms = [], []
                for i in range(4):
                    other = np.arange(4)!=i
                    u = t[other].ravel()
                    b = (u @ x[other].reshape(len(u),-1))/(u@u)
                    errs.append(float(np.sum((x[i]-t[i,:,None]*b)**2)))
                    norms.append(float(np.sum(x[i]**2)))
                out[f"{mode}-{seed}-{field}"] = [1-sum(errs)/sum(norms),
                                               [1-v/w for v,w in zip(errs,norms)]]
    return out


if __name__ == "__main__":
    if not __debug__:
        raise ValueError("requires assertions")
    r = inputs()
    print(json.dumps(dict(physical=paired(r), gradients=audit(r), shift=shared_direction()),
                     allow_nan=False, indent=2))
