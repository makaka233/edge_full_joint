"""Recompute REBUILD120 diagnostics from saved full-graph scores and physical reports."""
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import numpy as np

import report_rebuild119 as audit

ROOT = Path("runs/results/REBUILD120/r1")
SOURCE = "7956a72fdb50baa3a20370312352f82bad557e73be1a6ecb625f6973572bcdc0"
STEPS = ("old", "one", "step2", "step3", "fresh")
ARMS = (*audit.ARMS, "fresh")


def read_record(tag, k, i):
    rec = audit.read(ROOT/(tag+"-"+k+f"-{i}.json"))
    assert (rec["key"], rec["tag"], rec["i"]) == (k, tag, i)
    return rec["end"]


def source():
    audit.read(audit.ROOT/"end.json", SOURCE)
    design, rows = audit.records()
    config = audit.read(ROOT/"config.json")
    assert config["source"] == SOURCE and config["engine"] == design["engine"]
    assert config["sources"] == list(ARMS)
    keys = config["train"]+config["test"]
    assert len(keys) == len(set(keys)) == 96
    d = {k:[r for r in rows if r["key"]==k] for k in keys}
    assert all([r["i"] for r in z]==list(range(4)) for z in d.values())
    assert {k for k in keys if d[k][0]["split"]=="train"} == set(config["train"])
    path = audit.PREV/"scores.npz"
    end = audit.read(audit.PREV/"end.json",design["source"])
    assert sha256(path.read_bytes()).hexdigest() == end["files"][path.name]
    with np.load(path) as f:
        scores = dict(zip(f["keys"].tolist(), f["param"].reshape(96,4,-1)))
    g = {k:np.array([s["a"] for s in d[k]]) @ scores[k]/4 for k in keys}
    return config, d, g


def signs(a):
    a = np.asarray(a, float)
    return dict(n=int(a.size), positive=int((a>0).sum()), negative=int((a<0).sum()),
                zero=int((a==0).sum()), median=float(np.median(a)) if a.size else None)


def angles(x, y):
    lengths = np.linalg.norm(x,axis=1)*np.linalg.norm(y,axis=1)
    ok = lengths>1e-20
    cos = (x[ok]*y[ok]).sum(1)/lengths[ok]
    return dict(**signs(cos), undefined=int((~ok).sum()), cos=cos.tolist())


def contributions(u, v):
    """Separate same-state and different-state terms, under the same normalizer."""
    a, b = u.sum(0), v.sum(0)
    norm = np.linalg.norm(a)*np.linalg.norm(b)
    if norm<1e-20:
        return None
    same = (u*v).sum()/norm
    other = ((u@v.T).sum()-(u*v).sum())/norm
    np.testing.assert_allclose(same+other, (a@b)/norm, atol=1e-10)
    common = np.linalg.norm(u,axis=1)*np.linalg.norm(v,axis=1)>1e-20
    return dict(same=float(same), other=float(other), common=int(common.sum()),
                positive=int(((u*v).sum(1)>0).sum()))


def group_summary(config, d, g):
    groups = config["groups"]
    train, test = config["train"], config["test"]
    def selected(keys, group):
        return [k for k in keys if d[k][0]["group"]==group]
    parts = {}
    for group in groups:
        tr = selected(train,group)
        te = selected(test,group)
        x = np.stack([g[k] for k in tr])
        total = x.sum(0)
        active = x[np.linalg.norm(x,axis=1)>1e-10]
        pairs = (active@active.T)[np.triu_indices(len(active),1)]
        have = [k for k in te if np.linalg.norm(g[k])>1e-10]
        parts[group] = dict(pair=pairs.tolist(), own=(active@total).tolist(),
                            other=(active@total-(active**2).sum(1)).tolist(),
                            held=[float(g[k]@total) for k in have])
    combined = {field:signs([n for p in parts.values() for n in p[field]])
                for field in ("pair","own","other","held")}
    changes = {}
    for which, keys in [("train",train),("test",test)]:
        changes[which] = {a:signs([np.mean([np.expm1(r["log"][a].sum())*r["a"] for r in d[k]])
                                  for k in keys if np.linalg.norm(g[k])>1e-10])
                          for a in audit.ARMS[1:]}
    return dict(terms=parts, signs=combined, finite=changes)


def training(config, d, g, last=4):
    keys, groups = config["train"], config["groups"]
    members = {a:[i for i,k in enumerate(keys) if d[k][0]["group"]==a] for a in groups}
    flags = [np.array([[r["old"]["f"] for r in d[k]] for k in keys])]
    grads = [np.stack([g[k] for k in keys])]
    for step in range(2,last+1):
        tag = "batch"+str(step)
        with np.load(ROOT/(tag+".npz")) as f:
            grads.append(np.stack([f[k] for k in keys]))
        flags.append(np.array([[int(bool(read_record(tag,k,i)["risk"]["reason"])) for i in range(4)]
                               for k in keys]))
    flags, grads = np.stack(flags), np.stack(grads)
    mixed = np.ptp(flags,axis=2)>0
    assert not np.any(grads[~mixed])
    # Zero-gradient states retain their weight in the group denominator.
    means = np.stack([grads[:,m].mean(1) for m in members.values()], axis=1)
    norm = np.linalg.norm(means,axis=2)
    update = .01*means*np.minimum(1.,1.5/np.maximum(norm,1e-16))[:,:,None]
    if last==4:
        with np.load(ROOT/"trajectory.npz") as f:
            traj = np.stack([f[g] for g in groups],axis=1)
        np.testing.assert_allclose(np.diff(traj,axis=0),update,atol=1.e-10,rtol=1.e-8)
    result = {}
    for i in range(last):
        seen = mixed[:i].any(0)
        level = dict(stop=int(flags[i].sum()), active=int(mixed[i].sum()),
                     new=int((mixed[i]&~seen).sum()), seen=int((seen|mixed[i]).sum()),
                     active_by_group=[int(mixed[i,m].sum()) for m in members.values()],
                     zero=[groups[z] for z in np.flatnonzero(norm[i]<1e-10)],
                     capped=int((norm[i]>1.5).sum()), norm=norm[i].tolist())
        if i:
            level["group"] = angles(means[i-1],means[i])
            level["state"] = angles(grads[i-1],grads[i])
            level["group_first"] = angles(means[0],means[i])
            level["by_group"] = {a:angles(means[i-1,j:j+1],means[i,j:j+1])["median"]
                                 for j,a in enumerate(groups)}
            level["contributions"] = {a:contributions(grads[i-1,m], grads[i,m])
                                      for a,m in members.items()}
            level["old_gradient_new_sample"] = (update[i-1]*means[i]).sum(1).tolist()
            level["old_gradient_same_sample"] = (update[i-1]*means[i-1]).sum(1).tolist()
        result[str(i+1)] = level
    total = update.sum(0)
    path = np.linalg.norm(update,axis=2).sum(0)
    direct = np.linalg.norm(total,axis=1)
    return dict(steps=result,coverage=np.bincount(mixed.sum(0),minlength=last+1).tolist(),
                path=path.tolist(), direct=direct.tolist(), fraction=(direct/path).tolist(),
                initial_to_total=angles(update[0],total))

def evaluate(config,d):
    test = config["test"]
    choices = audit.read(ROOT/"test.json")["choices"]
    rows = []
    with np.load(ROOT/"cross.npz") as f:
        logs = np.stack([f[k] for k in test])
    assert logs.shape == (42,7,5,4) and np.isfinite(logs).all()
    for k in test:
        pending = audit.read(audit.FIRST/(k+".json"))["end"]["risk"]["area"]
        cache = {}
        for i,row in enumerate(d[k]):
            t = read_record("test",k,i)
            r = t["risk"]
            full = not r["reason"]
            row["fresh"] = dict(f=int(not full), n=r["pending"], t=r["time"]-7200,
                                d=(r["area"]-pending)/880200 if full else None,
                                x=audit.unpack(choices[k][i]))
            for a in ARMS:
                x = row[a]
                key = x["x"].tobytes()
                val = (x["f"],x["d"],x["n"],x["t"])
                assert cache.setdefault(key,val)==val
            rows.append(row)
    return rows, logs


def contrast(logs, flags, targets):
    # Every h has four draws for each of five sampling distributions. Use
    # known proposal probabilities, including multiplicities of coincident draws.
    p = np.exp(logs-logs[:,:5].max(1,keepdims=True))
    weights = p/p[:,:5].mean(1,keepdims=True)
    np.testing.assert_allclose(weights[:,:5].mean(1),1.,rtol=0,atol=1e-12)
    assert np.isfinite(weights).all() and weights[:,:5].max() <= 5.0000000001
    n = len(logs)
    out = {}
    for a,b in [(0,j) for j in range(1,7)]+[(j,4) for j in (1,2,3)]+[(1,5),(5,6),(6,4)]:
        # Positive = fewer stops for b relative to a.
        dw = weights[:,b]-weights[:,a]
        score = dw*(.5-flags)
        gain = score.mean((1,2))
        tv = np.abs(dw).mean((1,2))/2
        assert np.all(np.abs(gain)<=tv+1e-12)
        # Expected value of the variance diagnostic is an upper bound
        # under independent keys, not assuming independent sources.
        variance = score.var(axis=2,ddof=1).mean(1).sum()/(4*n*n)
        s = dict(center=float(gain.mean()), uncentered=float((-dw*flags).mean()),
                 tv=float(tv.mean()), rms_bound_estimate=float(np.sqrt(variance)),
                 norm_error=float(dw.mean()), max_weight=float(weights[:,b].max()),
                 signs=signs(gain), by_state=gain.tolist())
        if a<5 and b<5:
            direct = (flags[:,a]-flags[:,b]).mean(1)
            s.update(direct=float(direct.mean()), direct_signs=signs(direct),
                     flipped=[int(np.sum(flags[:,a] != np.roll(flags[:,b],-j,axis=1))) for j in range(4)])
        out[targets[a]+"-"+targets[b]]=s
    return out


def summarize():
    manifest = audit.read(ROOT/"end.json")
    assert manifest["counts"] == dict(forward=810,backward=648,steps=1640,updates=24)
    for name,sha in manifest["files"].items():
        assert sha256((ROOT/name).read_bytes()).hexdigest()==sha
    config,d,g = source()
    assert config["sha"] == manifest["sha"]
    result = dict(sha=config["sha"], source=SOURCE, groups=config["groups"], keys=config["test"],
                  initial=group_summary(config,d,g), training=training(config,d,g))
    rows, logs = evaluate(config,d)
    flags = np.array([[[x[a]["f"] for x in d[k]] for a in ARMS] for k in config["test"]])
    result["rotations"] = {a:[int(np.sum(flags[:,0]!=np.roll(flags[:,j],-s,axis=1))) for s in range(4)]
                           for j,a in enumerate(ARMS)}
    result["test"] = {}
    for name,z in audit.subsets(rows):
        index = [config["test"].index(r["key"]) for r in z if not r["i"]]
        assert len(z)==4*len(index)
        stats = result["test"][name] = dict(n=len(z),rates={a:audit.rates(z,a) for a in ARMS},
                  pairs={a:audit.paired(z,a,"fresh") for a in audit.ARMS})
        common = [r for r in z if all(not r[a]["f"] for a in ARMS)]
        stats["common"] = {a:audit.rates(common,a) for a in ARMS} if common else None
        if name in ("same","mixed"):
            continue  # Post-selection by outcome precludes the usual ratio interpretation.
        stats["check"]=contrast(logs[index],flags[index],config["targets"])
        for a in audit.ARMS:
            p=stats["pairs"][a]
            assert p["avoided"]-p["new"]==stats["rates"][a]["stop"]-stats["rates"]["fresh"]["stop"]
            np.testing.assert_allclose(stats["check"][a+"-fresh"]["direct"],
                                       (p["avoided"]-p["new"])/len(z),atol=1e-12)
    return result


def partial():
    """Verify only persisted trials, never infer the missing labels."""
    import torch
    config,d,g = source()
    files = {p.name:sha256(p.read_bytes()).hexdigest() for p in ROOT.iterdir() if p.is_file()}
    assert len(files)==550 and "end.json" not in files
    assert files["batch4.json"]=="6e807ddc257473f9b28e25e460d33ddab0e629ba24dfee42129229855bdb49ef"
    diag = {k:audit.read(ROOT.parent/"diagnosis"/(k+".json"))
            for k in ("original","diagnostic","detail")}
    old = diag["original"]
    for rec in diag.values():
        for k in ("source","key","i","action","error","partial_time"):
            assert rec[k]==old[k]
        assert rec["error"]=="simulation DLL error -2" and rec["source"]==config["sha"]
    assert old["engine"]==config["engine"] and diag["diagnostic"]["message"]=="inflight CPU underflow"
    assert old["key"]==config["train"][24] and old["i"]==0
    def vector(path):
        state = torch.load(path, map_location="cpu", weights_only=True)
        return np.concatenate([v.numpy().ravel() for v in state.values()])
    counts = {}
    for step,n in ((2,216),(3,216),(4,96)):
        tag = "batch"+str(step)
        design = audit.read(ROOT/(tag+".json"))
        assert design["sha"]==config["sha"] and set(design["choices"])==set(config["train"])
        assert len(list(ROOT.glob(tag+"-*.json")))==n
        stops = 0
        for i in range(n):
            key = config["train"][i//4]
            rec = audit.read(ROOT/(tag+"-"+key+f"-{i%4}.json"))
            assert (rec["key"],rec["i"],rec["tag"],rec["sha"])==(key,i%4,tag,config["sha"])
            t = rec["end"]
            q = t["report"]
            assert q["arrived"]-q["completed"]==q["pending"]==t["risk"]["pending"]
            stops += int(t["risk"]["reason"]!=0)
        counts[tag] = dict(complete=n,stop=stops,missing=216-n)
        if step==4:
            x = audit.unpack(design["choices"][old["key"]][0]).astype(np.uint8)
            assert sha256(x.tobytes()).hexdigest()==old["action"]
            continue
        with np.load(ROOT/(tag+".npz")) as grad:
            for group in config["groups"]:
                keys = [k for k in config["train"] if d[k][0]["group"]==group]
                mean = np.stack([grad[k] for k in keys]).mean(0)
                prev = audit.ROOT/(group+"-one.pt") if step==2 else ROOT/(group+"-batch2.pt")
                actual = vector(ROOT/(group+"-"+tag+".pt")) - vector(prev)
                np.testing.assert_allclose(actual,.01*mean*min(1.,1.5/max(np.linalg.norm(mean),1e-16)),
                                           atol=1e-10,rtol=1e-8)
    test = config["test"]
    f = np.array([[[x[a]["f"] for x in d[k]] for a in audit.ARMS] for k in test])
    rot = {a:[int(np.sum(f[:,0]!=np.roll(f[:,j],-s,axis=1))) for s in range(4)]
           for j,a in enumerate(audit.ARMS)}
    return dict(sha=config["sha"],groups=config["groups"],source=SOURCE,complete=False,
                counts=counts,upper_steps=1086,diagnosis=diag,files=files,rotations=rot,
                training=training(config,d,g,3),initial=group_summary(config,d,g))


if __name__=="__main__":
    import sys
    if not __debug__:
        raise ValueError("requires assertions")
    if sys.argv[1:] not in ([],["partial"]):
        raise ValueError("unexpected arguments")
    print(json.dumps(partial() if sys.argv[1:] else summarize(),allow_nan=False,indent=2))
